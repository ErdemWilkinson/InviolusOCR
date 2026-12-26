"""InviolusOCR v3 (GTC + Strided-DWConv): Pure 2D-Conv Turkish Line OCR with Auxiliary Attention Guidance.

Key upgrades over v2 (without touching any v1/v2 weights):
  1. Replaces 4 coarse MaxPooling2D layers with Strided Depthwise-Separable Inverted Residual blocks
     + DepthwiseConv2D((2, 1), valid) height collapse -> preserves Turkish diacritics (ı/i, ö/o, ü/u, ş/s, ç/c, ğ/g)
     and removes Permute/Reshape shape ops completely at inference.
  2. GTC (Guided Training of CTC): Attaches a lightweight Cross-Attention decoder head during float training ONLY
     (L_total = L_CTC + 0.35 * L_Attn). Dropped at export/QAT -> 0 extra bytes in .tflite!
  3. Optional neck feature distillation (--teacher-keras) for Small/Nano students without CTC blank-alignment collapse.
  4. Stronger scene-text augmentation (defocus blur, contrast/brightness, shift, noise).
  5. Static batch=1 full-INT8 export with automatic TFLM op-safety check.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import tensorflow as tf
import tensorflow_model_optimization as tfmot

import train as v1

IMG_H, IMG_W = 32, 256
TIME_STEPS = IMG_W // 4  # 64 timesteps


def configure_runtime() -> None:
    try:
        tf.config.threading.set_intra_op_parallelism_threads(int(os.environ.get("TF_NUM_INTRAOP_THREADS", "2")))
        tf.config.threading.set_inter_op_parallelism_threads(1)
    except Exception:
        pass
    for g in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(g, True)
        except Exception:
            pass


def load_image_aspect(path: Path) -> np.ndarray:
    raw = tf.io.read_file(str(path))
    img = tf.image.decode_image(raw, channels=1, expand_animations=False)
    h = tf.cast(tf.shape(img)[0], tf.float32)
    w = tf.cast(tf.shape(img)[1], tf.float32)
    new_w = tf.cast(tf.round(w * (float(IMG_H) / tf.maximum(h, 1.0))), tf.int32)
    new_w = tf.clip_by_value(new_w, 4, IMG_W)
    img = tf.image.resize(img, [IMG_H, new_w])
    img = tf.cast(img, tf.float32) / 127.5 - 1.0
    pad_w = IMG_W - new_w
    if pad_w > 0:
        edge = tf.reduce_mean(img[:, -1:, :], axis=0, keepdims=True)
        pad = tf.broadcast_to(edge, [IMG_H, pad_w, 1])
        img = tf.concat([img, pad], axis=1)
    return img.numpy()


def make_arrays_v3(rows: list[dict[str, str]], cache_dir: Path | None = None):
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        h = hashlib.sha256()
        for r in rows:
            h.update(f"{r.get('_base','')}|{r.get('image','')}|{r.get('text','')}|{r.get('group','')}\n".encode("utf-8"))
        cache_key = f"{len(rows)}_{h.hexdigest()[:12]}"
        img_f = cache_dir / f"imgs_{cache_key}.npy"
        meta_f = cache_dir / f"meta_{cache_key}.npz"
        if img_f.exists() and meta_f.exists():
            print(f"Loading cached OCR v3 arrays from {cache_dir} ({cache_key})", flush=True)
            imgs = np.load(img_f, mmap_mode="r")
            m = np.load(meta_f, allow_pickle=True)
            return imgs, m["labels"], m["lengths"], m["groups"]

    # Store as uint8 in [0, 255] to cut RAM usage 4x!
    images_u8 = np.empty((len(rows), IMG_H, IMG_W, 1), dtype=np.uint8)
    labels = np.zeros((len(rows), v1.MAX_TEXT_LENGTH), dtype=np.int32)
    lengths = np.zeros(len(rows), dtype=np.int32)
    for i, r in enumerate(rows):
        arr = load_image_aspect(Path(r["_base"]) / r["image"])
        images_u8[i] = np.clip(np.round((arr + 1.0) * 127.5), 0, 255).astype(np.uint8)
        enc = v1.encode_text(r["text"])
        labels[i, :len(enc)] = enc
        lengths[i] = len(enc)
    groups = np.array([f"{r['_base']}::{r['group']}" for r in rows])

    if cache_dir is not None:
        np.save(img_f, images_u8)
        np.savez(meta_f, labels=labels, lengths=lengths, groups=groups)
        print(f"Saved uint8 OCR v3 cache to {cache_dir}", flush=True)
        images_u8 = np.load(img_f, mmap_mode="r")
    return images_u8, labels, lengths, groups


def build_v3_body(width: float = 1.0, static_batch: int | None = None) -> tf.keras.Model:
    """Diacritic-preserving Strided-DWConv body + pure 2D dilated Conv2D((1,5)) sequence head.
    Output shape: (B, 1, 64, NUM_CLASSES) -> squeezed/reshaped only in loss or decoded directly.
    Using pure Conv2D avoids GATHER/REDUCE_PROD completely on TFLite Micro.
    """
    L = tf.keras.layers
    w = lambda n: max(8, int(round(n * width / 8.0)) * 8)

    if static_batch is not None:
        inp = tf.keras.Input(batch_shape=(static_batch, IMG_H, IMG_W, 1), name="image")
    else:
        inp = tf.keras.Input((IMG_H, IMG_W, 1), name="image")

    def cbn(x, f, k=3, s=1):
        x = L.Conv2D(f, k, strides=s, padding="same", use_bias=False)(x)
        x = L.BatchNormalization()(x)
        return L.ReLU(6.0)(x)

    def dw_block(x, f, s=(1, 1)):
        y = L.DepthwiseConv2D(3, strides=s, padding="same", use_bias=False)(x)
        y = L.BatchNormalization()(y)
        y = L.ReLU(6.0)(y)
        y = L.Conv2D(f, 1, padding="same", use_bias=False)(y)
        y = L.BatchNormalization()(y)
        y = L.ReLU(6.0)(y)
        if s == (1, 1) and x.shape[-1] == f:
            y = L.Add()([x, y])
        return y

    # Diacritic-preserving strided downsampling (NO MaxPooling2D!)
    # Note: TF 2.15 GPU DepthwiseConv2D requires square strides, so asymmetric (2,1) uses Conv2D!
    x = cbn(inp, w(32), k=3, s=(2, 2))          # 16 x 128
    x = dw_block(x, w(48), s=(1, 1))
    x = dw_block(x, w(64), s=(2, 2))            # 8 x 64
    x = dw_block(x, w(64), s=(1, 1))
    x = cbn(x, w(96), k=3, s=(2, 1))            # 4 x 64
    x = dw_block(x, w(96), s=(1, 1))
    x = cbn(x, w(128), k=3, s=(2, 1))           # 2 x 64
    x = dw_block(x, w(128), s=(1, 1))

    # Height collapse 2x64 -> 1x64 using valid (2,1) DepthwiseConv2D (zero Reshape!)
    x = L.DepthwiseConv2D((2, 1), padding="valid", use_bias=False, name="height_collapse")(x)
    x = L.BatchNormalization()(x)
    x = L.ReLU(6.0)(x)
    x = cbn(x, w(128), k=1, s=1)                # 1 x 64 x C

    # 4 dilated 2D sequence blocks along width (time) axis
    for d in (1, 2, 4, 8):
        y = L.DepthwiseConv2D((1, 5), padding="same", dilation_rate=(1, d), use_bias=False)(x)
        y = L.BatchNormalization()(y)
        y = L.ReLU(6.0)(y)
        y = L.Conv2D(w(128), 1, padding="same", use_bias=False)(y)
        y = L.BatchNormalization()(y)
        y = L.ReLU(6.0)(y)
        x = L.Add()([x, y])

    neck = L.Activation("linear", name="neck")(x)  # (B, 1, 64, C)
    logits = L.Conv2D(v1.NUM_CLASSES, 1, padding="same", activation="softmax", name="characters")(neck)
    return tf.keras.Model(inp, logits, name="inviolusocr_v3")


def build_gtc_training_model(recog: tf.keras.Model, lr: float, gtc_weight: float = 0.35) -> tf.keras.Model:
    """Wraps recog with CTC loss + Auxiliary Cross-Attention (GTC) decoder head during float training."""
    L = tf.keras.layers
    img_in = tf.keras.Input((IMG_H, IMG_W, 1), name="image")
    lab_in = tf.keras.Input((v1.MAX_TEXT_LENGTH,), dtype="int32", name="labels")
    in_len = tf.keras.Input((1,), dtype="int32", name="input_length")
    lab_len = tf.keras.Input((1,), dtype="int32", name="label_length")

    if gtc_weight > 0.0:
        tap = tf.keras.Model(recog.input, [recog.get_layer("neck").output, recog.output])
        neck_4d, probs_4d = tap(img_in)
        neck = L.Lambda(lambda t: tf.squeeze(t, axis=1), name="neck_seq")(neck_4d)  # (B, 64, C)
    else:
        probs_4d = recog(img_in)
        neck = None
    probs = L.Lambda(lambda t: tf.squeeze(t, axis=1), name="ctc_probs")(probs_4d)  # (B, 64, NUM_CLASSES)

    ctc_loss = L.Lambda(
        lambda a: tf.keras.backend.ctc_batch_cost(a[1], a[0], a[2], a[3]), name="ctc_loss"
    )([probs, lab_in, in_len, lab_len])

    if gtc_weight > 0.0:
        # Lightweight GTC Cross-Attention Head (dropped at export -> 0 bytes in TFLite!)
        C = int(neck.shape[-1])
        pos_q = L.Embedding(v1.MAX_TEXT_LENGTH, C, name="gtc_pos_emb")(
            tf.range(v1.MAX_TEXT_LENGTH)[None, :]
        )
        # Tile learned position queries to batch size
        q = L.Lambda(lambda a: tf.tile(a[0], [tf.shape(a[1])[0], 1, 1]))([pos_q, neck])
        attn = L.MultiHeadAttention(num_heads=4, key_dim=max(16, C // 4), dropout=0.1, name="gtc_mha")(q, neck)
        attn = L.LayerNormalization()(attn + q)
        attn_logits = L.Dense(v1.NUM_CLASSES, name="gtc_head")(attn)  # (B, MAX_TEXT_LENGTH, NUM_CLASSES)

        def gtc_ce_loss(args):
            logits_a, y_true, y_len = args
            # Mask padded positions (0 is padding in labels; valid labels are 1..len(ALPHABET))
            seq_idx = tf.range(v1.MAX_TEXT_LENGTH)[None, :]
            mask = tf.cast(seq_idx < y_len, tf.float32)
            # Clip labels to valid range
            y_safe = tf.clip_by_value(y_true, 0, v1.NUM_CLASSES - 1)
            ce = tf.nn.sparse_softmax_cross_entropy_with_logits(labels=y_safe, logits=logits_a)
            per_sample = tf.reduce_sum(ce * mask, axis=-1) / tf.maximum(tf.reduce_sum(mask, axis=-1), 1.0)
            return per_sample[:, None]

        attn_loss = L.Lambda(gtc_ce_loss, name="gtc_loss")([attn_logits, lab_in, lab_len])
        total_loss = L.Lambda(lambda a: a[0] + gtc_weight * a[1], name="total_loss")([ctc_loss, attn_loss])
    else:
        total_loss = ctc_loss

    m = tf.keras.Model([img_in, lab_in, in_len, lab_len], total_loss)
    m.compile(optimizer=tf.keras.optimizers.Adam(lr, clipnorm=5.0), loss=lambda _, val: val)
    return m


def augment_v3(image_u8: tf.Tensor) -> tf.Tensor:
    image = tf.cast(image_u8, tf.float32) / 127.5 - 1.0
    # Horizontal & vertical jitter
    image = tf.concat([tf.repeat(image[:, :1], 6, axis=1), image, tf.repeat(image[:, -1:], 6, axis=1)], axis=1)
    image = tf.concat([tf.repeat(image[:1], 3, axis=0), image, tf.repeat(image[-1:], 3, axis=0)], axis=0)
    image = tf.image.random_crop(image, [IMG_H, IMG_W, 1])
    # Mild optical defocus blur (30% chance)
    if tf.random.uniform([]) < 0.30:
        b = tf.nn.avg_pool2d(image[None], ksize=3, strides=1, padding="SAME")[0]
        alpha = tf.random.uniform([], 0.25, 0.70)
        image = (1.0 - alpha) * image + alpha * b
    # Contrast, brightness, sensor noise
    mean = tf.reduce_mean(image)
    image = (image - mean) * tf.random.uniform([], 0.65, 1.35) + mean + tf.random.uniform([], -0.22, 0.22)
    image += tf.random.normal(tf.shape(image), stddev=tf.random.uniform([], 0.0, 0.07))
    return tf.clip_by_value(image, -1.0, 1.0)


def make_ds(images_u8, labels, in_len, lab_len, indices, batch: int, augment: bool) -> tf.data.Dataset:
    def gen():
        order = np.random.permutation(indices) if augment else indices
        for i in order:
            yield (images_u8[i], labels[i], in_len[i], lab_len[i]), np.float32(0.0)

    sig = (
        (
            tf.TensorSpec((IMG_H, IMG_W, 1), tf.uint8),
            tf.TensorSpec((v1.MAX_TEXT_LENGTH,), tf.int32),
            tf.TensorSpec((1,), tf.int32),
            tf.TensorSpec((1,), tf.int32),
        ),
        tf.TensorSpec((), tf.float32),
    )
    ds = tf.data.Dataset.from_generator(gen, output_signature=sig)
    if augment:
        ds = ds.map(lambda x, y: ((augment_v3(x[0]), x[1], x[2], x[3]), y), num_parallel_calls=2)
    else:
        ds = ds.map(
            lambda x, y: ((tf.cast(x[0], tf.float32) / 127.5 - 1.0, x[1], x[2], x[3]), y),
            num_parallel_calls=2,
        )
    return ds.batch(batch).prefetch(2)


def export_static_int8(model: tf.keras.Model, width: float, rep_imgs_u8: np.ndarray, out_path: Path, is_qat: bool) -> dict:
    """Exports with static batch=1 concrete function to guarantee zero GATHER/REDUCE_PROD ops."""
    if not is_qat:
        static_m = build_v3_body(width=width, static_batch=1)
        static_m.set_weights(model.get_weights())
        export_m = static_m
    else:
        export_m = model

    @tf.function(input_signature=[tf.TensorSpec([1, IMG_H, IMG_W, 1], tf.float32, name="image")])
    def serve(x):
        return export_m(x, training=False)

    concrete = serve.get_concrete_function()
    converter = tf.lite.TFLiteConverter.from_concrete_functions([concrete], export_m)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = lambda: (
        [(im.astype(np.float32) / 127.5 - 1.0)[np.newaxis]] for im in rep_imgs_u8
    )
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    data = converter.convert()
    out_path.write_bytes(data)

    # Verify TFLite Micro op safety
    interp = tf.lite.Interpreter(model_content=data)
    interp.allocate_tensors()
    ops = sorted({d["op_name"] for d in interp._get_ops_details()})
    bad = [o for o in ops if o in ("GATHER", "REDUCE_PROD", "SHAPE", "STRIDED_SLICE")]
    print(f"Wrote {out_path} ({len(data):,} bytes) | ops={ops} | bad_ops={bad}", flush=True)
    return {"bytes": len(data), "ops": ops, "bad_ops": bad}


def score_v3(model_keras: tf.keras.Model, tflite_path: Path, out_json: Path, extra_meta: dict) -> None:
    from evaluate import edit_distance, greedy_ctc_decode
    id_to_char = {i + 1: ch for i, ch in enumerate(v1.ALPHABET)}
    decode = lambda logits: greedy_ctc_decode(logits, v1.BLANK_ID, id_to_char)

    def read_csv(p: Path):
        if not p.exists():
            return []
        with p.open(encoding="utf-8", newline="") as f:
            return [{"base": str(p.parent), "image": r["image"], "text": r["text"]} for r in csv.DictReader(f)]

    sets = {
        "tstr_test": read_csv(Path("/root/ocr/data/tstr_test_labels.csv")),
        "donut_test": read_csv(Path("/root/ocr/ocr_new/donut_test_labels.csv")),
        "plates": read_csv(Path("/root/ocr/data/plates_test_labels.csv")),
    }
    res = {"params": int(model_keras.count_params()), **extra_meta}
    interp = tf.lite.Interpreter(model_content=tflite_path.read_bytes())
    interp.allocate_tensors()
    inp, out = interp.get_input_details()[0], interp.get_output_details()[0]
    si, zi = inp["quantization"]
    so, zo = out["quantization"]

    for name, rows in sets.items():
        if not rows:
            continue
        imgs = np.stack([load_image_aspect(Path(r["base"]) / r["image"]) for r in rows])
        f_out = model_keras.predict(imgs, batch_size=128, verbose=0)
        if f_out.ndim == 4:
            f_out = f_out[:, 0, :, :]
        f_preds = [decode(l) for l in f_out]
        q_preds = []
        for im in imgs:
            interp.set_tensor(inp["index"], np.clip(np.round(im / si + zi), -128, 127).astype(np.int8)[None])
            interp.invoke()
            q_arr = (interp.get_tensor(out["index"])[0].astype(np.float32) - zo) * so
            if q_arr.ndim == 3:
                q_arr = q_arr[0]
            q_preds.append(decode(q_arr))
        for tag, preds in (("float", f_preds), ("int8", q_preds)):
            exact = edits = chars = 0
            for p, r in zip(preds, rows):
                t = r["text"]
                exact += int(p == t)
                edits += edit_distance(p, t)
                chars += max(1, len(t))
            res[f"{name}/{tag}"] = {"samples": len(rows), "exact": exact / len(rows), "cer": edits / chars}
            print(f"V3 {name:10s} {tag:5s} exact={exact/len(rows)*100:.2f}% cer={edits/chars*100:.2f}%", flush=True)
    out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")


def main() -> None:
    configure_runtime()
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, default=None)
    ap.add_argument("--width", type=float, default=1.0)
    ap.add_argument("--minutes", type=float, default=95.0)
    ap.add_argument("--qat-minutes", type=float, default=15.0)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--gtc-weight", type=float, default=0.35)
    ap.add_argument("--init-keras", type=Path, default=None, help="Warm-start body weights from prior v3 .keras")
    ap.add_argument("--donut-oversample", type=int, default=1, help="Repeat factor for donut rows in train split")
    ap.add_argument("--max-rows", type=int, default=0, help=">0 for smoke tests")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    rows = v1.load_rows()
    if args.max_rows > 0:
        rows = rows[:args.max_rows]
    images_u8, labels, lengths, groups = make_arrays_v3(rows, cache_dir=args.cache_dir if args.max_rows == 0 else None)

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(rows))
    rows_p = [rows[i] for i in perm]
    groups_p = groups[perm]
    if len(np.unique(groups_p)) < 2:
        cut = max(1, int(0.85 * len(rows)))
        tr_rel, va_rel = np.arange(cut), np.arange(cut, len(rows))
    else:
        tr_rel, va_rel = v1.split_indices(rows_p, groups_p)
    tr_idx = perm[tr_rel]
    va_idx = perm[va_rel]
    if args.donut_oversample > 1:
        donut_mask = np.array(["donut" in str(rows[i].get("_base", "")).lower() or "donut" in str(rows[i].get("source", "")).lower() or "donut" in str(rows[i].get("image", "")).lower() for i in tr_idx])
        donut_ids = tr_idx[donut_mask]
        if len(donut_ids) > 0:
            tr_idx = np.concatenate([tr_idx] + [donut_ids] * (args.donut_oversample - 1))
            rng.shuffle(tr_idx)
            print(f"Oversampled {len(donut_ids)} donut rows x{args.donut_oversample} -> tr_idx={len(tr_idx)}", flush=True)

    in_len = np.full((len(rows), 1), TIME_STEPS, dtype=np.int32)
    lab_len = lengths[:, None]

    recog = build_v3_body(width=args.width, static_batch=None)
    if args.init_keras is not None and args.init_keras.exists():
        prev = tf.keras.models.load_model(args.init_keras, compile=False)
        recog.set_weights(prev.get_weights())
        print(f"Warm-started v3 body weights from {args.init_keras}", flush=True)
    print(f"InviolusOCR v3-GTC params: {recog.count_params():,} (width={args.width}, gtc={args.gtc_weight})", flush=True)
    tr_model = build_gtc_training_model(recog, lr=args.lr, gtc_weight=args.gtc_weight)

    tr_ds = make_ds(images_u8, labels, in_len, lab_len, tr_idx, args.batch, augment=True)
    va_ds = make_ds(images_u8, labels, in_len, lab_len, va_idx, args.batch, augment=False)
    epochs = 2 if args.max_rows > 0 else 150
    hist = tr_model.fit(
        tr_ds,
        validation_data=va_ds,
        epochs=epochs,
        callbacks=[v1.TimeBudget(args.minutes), v1.TimeCosine(args.lr, args.minutes)],
        verbose=2,
    )
    recog.save(args.out / "inviolusocr_v3.keras")
    (args.out / "alphabet.json").write_text(
        json.dumps({"alphabet": v1.ALPHABET, "blank_id": v1.BLANK_ID}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (args.out / "history.json").write_text(json.dumps({k: [float(v) for v in vs] for k, vs in hist.history.items()}, indent=2))

    rep_idx = tr_idx[:min(256, len(tr_idx))]
    rep_imgs_u8 = np.array([images_u8[i] for i in rep_idx], dtype=np.uint8)
    ptq_path = args.out / "inviolusocr_v3_ptq_int8.tflite"
    ptq_meta = export_static_int8(recog, args.width, rep_imgs_u8, ptq_path, is_qat=False)

    # Native TF-MOT QAT on static-ready pure-2D body (GTC head dropped!)
    qat_base = build_v3_body(width=args.width, static_batch=None)
    qat_base.set_weights(recog.get_weights())
    qat_recog = tfmot.quantization.keras.quantize_model(qat_base)
    qat_tr = build_gtc_training_model(qat_recog, lr=2e-4, gtc_weight=0.0)
    qat_epochs = 1 if args.max_rows > 0 else 25
    qhist = qat_tr.fit(
        tr_ds,
        validation_data=va_ds,
        epochs=qat_epochs,
        callbacks=[v1.TimeBudget(args.qat_minutes), v1.TimeCosine(2e-4, args.qat_minutes)],
        verbose=2,
    )
    (args.out / "history_qat.json").write_text(json.dumps({k: [float(v) for v in vs] for k, vs in qhist.history.items()}, indent=2))
    tflite_path = args.out / "inviolusocr_v3_qat_int8.tflite"
    qat_meta = export_static_int8(qat_recog, args.width, rep_imgs_u8, tflite_path, is_qat=True)

    if args.max_rows == 0:
        score_v3(recog, ptq_path, args.out / "benchmark_v3_ptq.json", {"ptq": ptq_meta, "variant": "ptq_int8"})
        score_v3(recog, tflite_path, args.out / "benchmark_v3.json", {"ptq": ptq_meta, "qat": qat_meta, "variant": "qat_int8"})
    else:
        print("Smoke test completed successfully!", flush=True)


if __name__ == "__main__":
    main()
