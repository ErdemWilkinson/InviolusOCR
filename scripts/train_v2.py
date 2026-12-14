"""InviolusOCR v2 (Large / Final): 256x32 aspect-ratio-preserving input + QAT-native Conv2D((5,1)).

Solves the two structural bottlenecks of InviolusOCR v1 (Base/Small/Nano):
  1. Aspect-ratio-preserving resize to height=32 + right-padding to width=256 (short signs like
     "DUR" are no longer stretched 5x horizontally; TIME_STEPS=64 gives 2.67 steps/char).
  2. Clean Conv2D(use_bias=False)->BN->ReLU body + 4 dilated Conv2D((5,1)) sequence blocks,
     so TF-MOT quantize_model() folds EVERY Conv2D+BN natively out of the box!

Original Base/Small/Nano models are never touched.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
import tensorflow_model_optimization as tfmot

import train as v1

IMG_H, IMG_W = 32, 256
TIME_STEPS = IMG_W // 4  # 64 timesteps


def load_image_aspect(path: Path) -> np.ndarray:
    """Resize preserving aspect ratio to height=32, pad on right with edge value to width=256."""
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


def make_arrays_v2(rows: list[dict[str, str]]):
    images = np.stack([load_image_aspect(Path(r["_base"]) / r["image"]) for r in rows]).astype(np.float32)
    labels = np.zeros((len(rows), v1.MAX_TEXT_LENGTH), dtype=np.int32)
    lengths = np.zeros(len(rows), dtype=np.int32)
    for i, r in enumerate(rows):
        enc = v1.encode_text(r["text"])
        labels[i, :len(enc)] = enc
        lengths[i] = len(enc)
    groups = np.array([f"{r['_base']}::{r['group']}" for r in rows])
    return images, labels, lengths, groups


def build_v2_body(width: float = 1.25) -> tf.keras.Model:
    """QAT-native Conv2D->BN->ReLU body + 4 residual dilated Conv2D((5,1)) blocks."""
    L = tf.keras.layers
    w = lambda n: int(round(n * width))
    inp = tf.keras.Input((IMG_H, IMG_W, 1), name="image")

    def cbn(x, f, k=3, s=1):
        x = L.Conv2D(f, k, strides=s, padding="same", use_bias=False)(x)
        x = L.BatchNormalization()(x)
        return L.ReLU()(x)

    x = cbn(inp, w(32))
    x = L.MaxPooling2D((2, 2))(x)        # 16 x 128
    x = cbn(x, w(64))
    x = L.MaxPooling2D((2, 2))(x)        # 8 x 64
    x = cbn(x, w(96))
    x = L.MaxPooling2D((2, 1))(x)        # 4 x 64
    x = cbn(x, w(128))
    x = L.MaxPooling2D((2, 1))(x)        # 2 x 64

    x = L.Permute((2, 1, 3))(x)          # 64 x 2 x C
    x = L.Reshape((TIME_STEPS, 2 * w(128)))(x)
    x = L.Dense(w(128), activation="relu")(x)
    x = L.Reshape((TIME_STEPS, 1, w(128)))(x)

    for d in (1, 2, 4, 2):
        y = L.Conv2D(w(128), (5, 1), padding="same", dilation_rate=(d, 1), use_bias=False)(x)
        y = L.BatchNormalization()(y)
        y = L.ReLU()(y)
        x = L.Add()([x, y])

    x = L.Reshape((TIME_STEPS, w(128)))(x)
    logits = L.Dense(v1.NUM_CLASSES, activation="softmax", name="characters")(x)
    return tf.keras.Model(inp, logits, name="inviolusocr_v2")


def wrap_ctc(recog: tf.keras.Model, lr: float) -> tf.keras.Model:
    img_in = tf.keras.Input((IMG_H, IMG_W, 1), name="image")
    lab_in = tf.keras.Input((v1.MAX_TEXT_LENGTH,), dtype="int32", name="labels")
    in_len = tf.keras.Input((1,), dtype="int32", name="input_length")
    lab_len = tf.keras.Input((1,), dtype="int32", name="label_length")
    logits = recog(img_in)
    ctc = tf.keras.layers.Lambda(
        lambda a: tf.keras.backend.ctc_batch_cost(a[1], a[0], a[2], a[3]), name="ctc_loss"
    )([logits, lab_in, in_len, lab_len])
    m = tf.keras.Model([img_in, lab_in, in_len, lab_len], ctc)
    m.compile(optimizer=tf.keras.optimizers.Adam(lr, clipnorm=5.0), loss=lambda _, val: val)
    return m


def augment_v2(image: tf.Tensor) -> tf.Tensor:
    image = tf.concat([tf.repeat(image[:, :1], 6, axis=1), image, tf.repeat(image[:, -1:], 6, axis=1)], axis=1)
    image = tf.concat([tf.repeat(image[:1], 2, axis=0), image, tf.repeat(image[-1:], 2, axis=0)], axis=0)
    image = tf.image.random_crop(image, [IMG_H, IMG_W, 1])
    mean = tf.reduce_mean(image)
    image = (image - mean) * tf.random.uniform([], 0.7, 1.3) + mean + tf.random.uniform([], -0.2, 0.2)
    image += tf.random.normal(tf.shape(image), stddev=tf.random.uniform([], 0.0, 0.06))
    return tf.clip_by_value(image, -1.0, 1.0)


def make_ds(inputs, targets, batch: int) -> tf.data.Dataset:
    images, labels, in_len, lab_len = inputs
    def gen():
        for i in np.random.permutation(len(images)):
            yield (images[i], labels[i], in_len[i], lab_len[i]), targets[i]
    sig = ((tf.TensorSpec(images.shape[1:], images.dtype), tf.TensorSpec(labels.shape[1:], labels.dtype),
            tf.TensorSpec(in_len.shape[1:], in_len.dtype), tf.TensorSpec(lab_len.shape[1:], lab_len.dtype)),
           tf.TensorSpec(targets.shape[1:], targets.dtype))
    ds = tf.data.Dataset.from_generator(gen, output_signature=sig)
    return ds.map(lambda x, y: ((augment_v2(x[0]), x[1], x[2], x[3]), y), num_parallel_calls=tf.data.AUTOTUNE).batch(batch).prefetch(tf.data.AUTOTUNE)


def export_int8(model: tf.keras.Model, rep_imgs: np.ndarray, out_path: Path) -> int:
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = lambda: ([im[np.newaxis].astype(np.float32)] for im in rep_imgs)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    data = converter.convert()
    out_path.write_bytes(data)
    print(f"Wrote {out_path} ({len(data):,} bytes)", flush=True)
    return len(data)


def score_v2(model_keras, tflite_path: Path, out_json: Path) -> None:
    from evaluate import edit_distance, greedy_ctc_decode
    id_to_char = {i + 1: ch for i, ch in enumerate(v1.ALPHABET)}
    decode = lambda logits: greedy_ctc_decode(logits, v1.BLANK_ID, id_to_char)

    def read_csv(p: Path):
        with p.open(encoding="utf-8", newline="") as f:
            return [{"base": str(p.parent), "image": r["image"], "text": r["text"]} for r in csv.DictReader(f)]

    sets = {
        "tstr_test": read_csv(Path("/root/ocr/data/tstr_test_labels.csv")),
        "donut_test": read_csv(Path("/root/ocr/ocr_new/donut_test_labels.csv")),
        "plates": read_csv(Path("/root/ocr/data/plates_test_labels.csv")),
    }
    res = {"params": int(model_keras.count_params()), "tflite_bytes": tflite_path.stat().st_size}
    interp = tf.lite.Interpreter(model_content=tflite_path.read_bytes())
    interp.allocate_tensors()
    inp, out = interp.get_input_details()[0], interp.get_output_details()[0]
    si, zi = inp["quantization"]
    so, zo = out["quantization"]

    for name, rows in sets.items():
        imgs = np.stack([load_image_aspect(Path(r["base"]) / r["image"]) for r in rows])
        f_preds = [decode(l) for l in model_keras.predict(imgs, batch_size=128, verbose=0)]
        q_preds = []
        for im in imgs:
            interp.set_tensor(inp["index"], np.clip(np.round(im / si + zi), -128, 127).astype(np.int8)[None])
            interp.invoke()
            q_preds.append(decode((interp.get_tensor(out["index"])[0].astype(np.float32) - zo) * so))
        for tag, preds in (("float", f_preds), ("int8", q_preds)):
            exact = edits = chars = 0
            for p, r in zip(preds, rows):
                t = r["text"]
                exact += int(p == t)
                edits += edit_distance(p, t)
                chars += max(1, len(t))
            res[f"{name}/{tag}"] = {"samples": len(rows), "exact": exact / len(rows), "cer": edits / chars}
            print(f"V2 {name:10s} {tag:5s} exact={exact/len(rows)*100:.2f}% cer={edits/chars*100:.2f}%", flush=True)
    out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--width", type=float, default=1.25)
    ap.add_argument("--minutes", type=float, default=130.0)
    ap.add_argument("--qat-minutes", type=float, default=20.0)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    rows = v1.load_rows()
    images, labels, lengths, groups = make_arrays_v2(rows)
    rng = np.random.default_rng(42)
    idx = rng.permutation(len(rows))
    images, labels, lengths, groups = images[idx], labels[idx], lengths[idx], groups[idx]
    rows = [rows[i] for i in idx]
    tr_idx, va_idx = v1.split_indices(rows, groups)

    in_len = np.full((len(rows), 1), TIME_STEPS, dtype=np.int32)
    lab_len = lengths[:, None]
    tr_in = [images[tr_idx], labels[tr_idx], in_len[tr_idx], lab_len[tr_idx]]
    va_in = [images[va_idx], labels[va_idx], in_len[va_idx], lab_len[va_idx]]
    tr_y = np.zeros((len(tr_idx), 1), dtype=np.float32)
    va_y = np.zeros((len(va_idx), 1), dtype=np.float32)

    recog = build_v2_body(args.width)
    print(f"InviolusOCR v2 params: {recog.count_params():,} (width={args.width}, 256x32 aspect-ratio)", flush=True)
    tr_model = wrap_ctc(recog, args.lr)
    hist = tr_model.fit(
        make_ds(tr_in, tr_y, args.batch),
        validation_data=(va_in, va_y),
        epochs=150,
        callbacks=[v1.TimeBudget(args.minutes), v1.TimeCosine(args.lr, args.minutes)],
        verbose=2,
    )
    recog.save(args.out / "inviolusocr_v2.keras")
    (args.out / "alphabet.json").write_text(json.dumps({"alphabet": v1.ALPHABET, "blank_id": v1.BLANK_ID}, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.out / "history.json").write_text(json.dumps({k: [float(v) for v in vs] for k, vs in hist.history.items()}, indent=2))

    rep_imgs = images[v1.representative_indices(rows, tr_idx)]
    export_int8(recog, rep_imgs, args.out / "inviolusocr_v2_ptq_int8.tflite")

    # Native TF-MOT QAT (zero custom configs needed because Conv2D->BN->ReLU everywhere!)
    qat_recog = tfmot.quantization.keras.quantize_model(recog)
    qat_tr = wrap_ctc(qat_recog, 2e-4)
    qhist = qat_tr.fit(
        make_ds(tr_in, tr_y, args.batch),
        validation_data=(va_in, va_y),
        epochs=30,
        callbacks=[v1.TimeBudget(args.qat_minutes), v1.TimeCosine(2e-4, args.qat_minutes)],
        verbose=2,
    )
    (args.out / "history_qat.json").write_text(json.dumps({k: [float(v) for v in vs] for k, vs in qhist.history.items()}, indent=2))
    tflite_path = args.out / "inviolusocr_v2_qat_int8.tflite"
    export_int8(qat_recog, rep_imgs, tflite_path)
    score_v2(recog, tflite_path, args.out / "benchmark_v2.json")


if __name__ == "__main__":
    main()
