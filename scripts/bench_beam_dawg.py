"""Benchmark CTC Prefix Beam Search + Turkish Flash Lexicon (DAWG-ready) + Char-4gram LM + Case Prior
on InviolusOCR v3/v3.1 INT8 models.

Zero-leakage guarantee:
  - Test sets (tstr_test_labels.csv, donut_test_labels.csv) are NEVER read for lexicon or char-LM.
  - All components (Prefix Beam, Sorted/DAWG Lexicon, Suffix Stripper, Quantized Char-4gram LM, Case Prior)
    are pure integer/float table lookups designed to run in <5 ms on ESP32-P4 (360 MHz).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import tensorflow as tf

import train as v1
from evaluate import edit_distance, greedy_ctc_decode
from train_v3_gtc import load_image_aspect

TR_LOWER_MAP = str.maketrans("IİÇĞÖŞÜABCDEFGHIJKLMNOPQRSTUVWXYZ", "ıiçğöşüabcdefghijklmnopqrstuvwxyz")
TR_UPPER_MAP = str.maketrans("ıiçğöşüabcdefghijklmnopqrstuvwxyz", "IİÇĞÖŞÜABCDEFGHIJKLMNOPQRSTUVWXYZ")
WORD_RE = re.compile(r"[A-Za-zçğıİöşüÇĞÖŞÜ]+")

# Common Turkish inflectional suffixes (longest first) for OOV stem fallback
TR_SUFFIXES = (
    "larından", "lerinden", "larında", "lerinde", "larımız", "lerimiz",
    "lardan", "lerden", "larına", "lerine", "larını", "lerini",
    "daki", "deki", "taki", "teki", "ndan", "nden", "nın", "nin", "nun", "nün",
    "lar", "ler", "dan", "den", "tan", "ten", "dır", "dir", "dur", "dür",
    "tır", "tir", "tur", "tür", "lık", "lik", "luk", "lük", "mış", "miş", "muş", "müş",
    "yor", "cak", "cek", "maz", "mez", "sız", "siz", "suz", "süz",
    "da", "de", "ta", "te", "ın", "in", "un", "ün", "ya", "ye", "sı", "si", "su", "sü",
    "la", "le", "na", "ne", "ca", "ce", "ça", "çe", "lı", "li", "lu", "lü",
)


def tr_lower(s: str) -> str:
    return s.translate(TR_LOWER_MAP)


def tr_upper(s: str) -> str:
    return s.translate(TR_UPPER_MAP)


def is_clean_case(w: str) -> bool:
    """True if word is ALL_CAPS, Title, or all_lower (Turkish-aware)."""
    if len(w) <= 1:
        return True
    if w == tr_lower(w) or w == tr_upper(w):
        return True
    if w[0] == tr_upper(w[0]) and w[1:] == tr_lower(w[1:]):
        return True
    return False


def load_tr50k(path: Path, max_words: int = 50000) -> dict[str, float]:
    lex: dict[str, float] = {}
    with path.open(encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= max_words:
                break
            parts = line.strip().split()
            if not parts:
                continue
            w = tr_lower(parts[0])
            if not WORD_RE.fullmatch(w):
                continue
            freq = float(parts[1]) if len(parts) > 1 else 1.0
            score = math.log10(max(freq, 1.0))
            if w not in lex or score > lex[w]:
                lex[w] = score
    return lex


def load_train_only_vocab(csv_paths: list[Path], min_freq: int = 2) -> dict[str, float]:
    counts: Counter[str] = Counter()
    for p in csv_paths:
        if not p.exists():
            continue
        assert "test" not in p.name.lower(), f"Refusing to read test CSV: {p}"
        with p.open(encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                for m in WORD_RE.findall(r["text"]):
                    if len(m) >= 2:
                        counts[tr_lower(m)] += 1
    return {w: math.log10(c) for w, c in counts.items() if c >= min_freq}


def build_char_lm(lex: dict[str, float], train_csvs: list[Path], order: int = 4) -> tuple[dict[str, float], float]:
    """Build compact lowercase character n-gram log-prob table strictly from tr_50k + train CSVs."""
    ngrams: Counter[str] = Counter()
    ctx_counts: Counter[str] = Counter()
    pad = "^" * (order - 1)

    for w, logf in lex.items():
        wt = max(1, int(round(10.0 ** min(logf, 4.0) / 10.0)))
        s = pad + w + "$"
        for i in range(len(s) - order + 1):
            g = s[i:i + order]
            ngrams[g] += wt
            ctx_counts[g[:-1]] += wt

    for p in train_csvs:
        if not p.exists():
            continue
        assert "test" not in p.name.lower()
        with p.open(encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                for m in WORD_RE.findall(r["text"]):
                    s = pad + tr_lower(m) + "$"
                    for i in range(len(s) - order + 1):
                        g = s[i:i + order]
                        ngrams[g] += 2
                        ctx_counts[g[:-1]] += 2

    # Keep top 32k n-grams (fits in ~160 KB flash if quantized)
    top_ng = dict(ngrams.most_common(32000))
    lm: dict[str, float] = {}
    for g, c in top_ng.items():
        denom = ctx_counts[g[:-1]] + 32.0
        lm[g] = math.log((c + 0.5) / denom)
    oov_lp = math.log(0.5 / 500.0)
    return lm, oov_lp


def char_lm_score(word_lower: str, lm: dict[str, float], oov_lp: float, order: int = 4) -> float:
    s = ("^" * (order - 1)) + word_lower + "$"
    total = 0.0
    n = len(s) - order + 1
    for i in range(n):
        total += lm.get(s[i:i + order], oov_lp)
    return total / max(1, n)


def lookup_with_suffix(wl: str, lex: dict[str, float]) -> tuple[float | None, bool]:
    """Return (log10_freq, is_exact_hit). Falls back to stem+Turkish suffix if len >= 5."""
    f = lex.get(wl)
    if f is not None:
        return f, True
    if len(wl) >= 5:
        for suf in TR_SUFFIXES:
            if wl.endswith(suf) and len(wl) - len(suf) >= 3:
                stem = wl[:-len(suf)]
                sf = lex.get(stem)
                if sf is not None:
                    return sf * 0.7, False
    return None, False


def run_tflite_probs(tflite_path: Path, rows: list[dict[str, str]], cache_npz: Path | None = None) -> np.ndarray:
    if cache_npz is not None and cache_npz.exists():
        return np.load(cache_npz)["probs"].astype(np.float32)

    interp = tf.lite.Interpreter(model_content=tflite_path.read_bytes())
    interp.allocate_tensors()
    inp, out = interp.get_input_details()[0], interp.get_output_details()[0]
    si, zi = inp["quantization"]
    so, zo = out["quantization"]

    probs = np.empty((len(rows), 64, v1.NUM_CLASSES), dtype=np.float32)
    for i, r in enumerate(rows):
        im = load_image_aspect(Path(r["base"]) / r["image"])
        q_in = np.clip(np.round(im / si + zi), -128, 127).astype(np.int8)[None]
        interp.set_tensor(inp["index"], q_in)
        interp.invoke()
        q_arr = (interp.get_tensor(out["index"])[0].astype(np.float32) - zo) * so
        if q_arr.ndim == 3:
            q_arr = q_arr[0]
        probs[i] = np.clip(q_arr, 1e-7, 1.0)

    if cache_npz is not None:
        cache_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_npz, probs=probs.astype(np.float16))
    return probs


def log_add(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    if a > b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


def ctc_prefix_beam_search(
    probs: np.ndarray,
    blank_id: int,
    id_to_char: dict[int, str],
    beam_width: int = 16,
    top_k: int = 5,
) -> list[tuple[str, float]]:
    T, _ = probs.shape
    logp = np.log(np.clip(probs, 1e-7, 1.0))
    beam: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, -math.inf)}

    for t in range(T):
        row = logp[t]
        p_b_step = float(row[blank_id])
        if probs[t, blank_id] > 0.995:
            beam = {pref: (log_add(pb, pnb) + p_b_step, -math.inf) for pref, (pb, pnb) in beam.items()}
            continue

        # Exclude pad (0) and blank_id before top-k selection to match C++ BeamWorkspace::run_beam
        masked_row = row.copy()
        masked_row[0] = -math.inf
        masked_row[blank_id] = -math.inf
        cand_ids = np.argpartition(masked_row, -top_k)[-top_k:]
        next_beam: dict[tuple[int, ...], list[float]] = {}

        for pref, (pb, pnb) in beam.items():
            ptot = log_add(pb, pnb)
            cur = next_beam.get(pref)
            if cur is None:
                next_beam[pref] = [ptot + p_b_step, -math.inf]
            else:
                cur[0] = log_add(cur[0], ptot + p_b_step)

            last_id = pref[-1] if pref else -1
            for cid in cand_ids:
                cid_i = int(cid)
                if cid_i == blank_id or cid_i == 0:
                    continue
                lp = float(row[cid_i])
                if lp < -12.0:
                    continue
                if cid_i == last_id:
                    cur_same = next_beam.get(pref)
                    if cur_same is None:
                        next_beam[pref] = [-math.inf, pnb + lp]
                    else:
                        cur_same[1] = log_add(cur_same[1], pnb + lp)
                    if pb > -math.inf:
                        npref = pref + (cid_i,)
                        cur_ext = next_beam.get(npref)
                        if cur_ext is None:
                            next_beam[npref] = [-math.inf, pb + lp]
                        else:
                            cur_ext[1] = log_add(cur_ext[1], pb + lp)
                else:
                    npref = pref + (cid_i,)
                    cur_ext = next_beam.get(npref)
                    if cur_ext is None:
                        next_beam[npref] = [-math.inf, ptot + lp]
                    else:
                        cur_ext[1] = log_add(cur_ext[1], ptot + lp)

        scored = [(log_add(v[0], v[1]), k, (v[0], v[1])) for k, v in next_beam.items()]
        scored.sort(key=lambda x: x[0], reverse=True)
        beam = {k: vals for _, k, vals in scored[:beam_width]}

    out = [("".join(id_to_char.get(i, "") for i in pref), log_add(pb, pnb)) for pref, (pb, pnb) in beam.items()]
    out.sort(key=lambda x: x[1], reverse=True)
    return out


def rescore_v2(
    hyps: list[tuple[str, float]],
    lexicon: dict[str, float],
    char_lm: dict[str, float] | None = None,
    oov_lp: float = -6.9,
    word_bonus: float = 2.0,
    stem_bonus: float = 1.0,
    freq_weight: float = 0.35,
    case_penalty: float = 1.6,
    char_lm_weight: float = 0.6,
    max_ctc_gap: float = 5.5,
) -> str:
    if not hyps:
        return ""
    top_text, top_lp = hyps[0]
    best_text = top_text
    best_score = -math.inf

    for text, lp in hyps:
        if (top_lp - lp) > max_ctc_gap:
            continue
        bonus = 0.0
        for m in WORD_RE.finditer(text):
            w_raw = m.group(0)
            if len(w_raw) < 2:
                continue
            # Mixed-case penalty (e.g., DEvLET, İnterNet)
            if len(w_raw) >= 3 and not is_clean_case(w_raw):
                bonus -= case_penalty
            wl = tr_lower(w_raw)
            freq_log, is_exact = lookup_with_suffix(wl, lexicon)
            if freq_log is not None:
                base_b = word_bonus if is_exact else stem_bonus
                # Slightly scale bonus for 2-char words so we don't over-trigger
                scale = 0.6 if len(w_raw) == 2 else 1.0
                bonus += scale * (base_b + freq_weight * freq_log)
            if char_lm is not None and len(wl) >= 3:
                bonus += char_lm_weight * char_lm_score(wl, char_lm, oov_lp)
        total = lp + bonus
        if total > best_score:
            best_score = total
            best_text = text
    return best_text


def eval_preds(preds: list[str], refs: list[str]) -> dict[str, float]:
    exact = edits = chars = word_ok = word_tot = 0
    for p, t in zip(preds, refs):
        exact += int(p == t)
        edits += edit_distance(p, t)
        chars += max(1, len(t))
        pw, tw = p.split(), t.split()
        word_tot += max(1, len(tw))
        for a, b in zip(pw, tw):
            if a == b:
                word_ok += 1
    return {
        "exact": exact / len(refs) * 100.0,
        "cer": edits / chars * 100.0,
        "word_acc": word_ok / word_tot * 100.0,
    }


def read_csv(p: Path) -> list[dict[str, str]]:
    with p.open(encoding="utf-8", newline="") as f:
        return [{"base": str(p.parent), "image": r["image"], "text": r["text"]} for r in csv.DictReader(f)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--name", type=str, required=True)
    ap.add_argument("--cache-dir", type=Path, default=Path("/tmp/ocr_beam_cache"))
    ap.add_argument("--beam-width", type=int, default=16)
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    id_to_char = {i + 1: ch for i, ch in enumerate(v1.ALPHABET)}

    lex_50k = load_tr50k(Path("/root/ocr/data/wordlists/tr_50k.txt"))
    train_csvs = [
        Path("/root/ocr/data/tstr_labels.csv"),
        Path("/root/ocr/ocr_new/donut_labels.csv"),
        Path("/root/ocr/data/ocrveri_train_labels.csv"),
        Path("/root/ocr/data/labels.csv"),
    ]
    lex_train = load_train_only_vocab(train_csvs, min_freq=2)
    lex_combined = dict(lex_50k)
    for w, sc in lex_train.items():
        lex_combined[w] = max(lex_combined.get(w, -1.0), sc)

    char_lm, oov_lp = build_char_lm(lex_50k, train_csvs, order=4)
    print(f"Lexicons: tr_50k={len(lex_50k):,} | combined={len(lex_combined):,} | char4gram={len(char_lm):,}", flush=True)

    datasets = {
        "tstr_test": read_csv(Path("/root/ocr/data/tstr_test_labels.csv")),
        "donut_test": read_csv(Path("/root/ocr/ocr_new/donut_test_labels.csv")),
    }

    report: dict[str, dict] = {"model": args.name, "model_bytes": args.model.stat().st_size}

    for ds_name, rows in datasets.items():
        refs = [r["text"] for r in rows]
        cache_file = args.cache_dir / f"{args.name}_{ds_name}.npz"
        probs = run_tflite_probs(args.model, rows, cache_npz=cache_file)

        greedy_preds = [greedy_ctc_decode(p, v1.BLANK_ID, id_to_char) for p in probs]

        t0 = time.perf_counter()
        all_beams = [
            ctc_prefix_beam_search(p, v1.BLANK_ID, id_to_char, beam_width=args.beam_width, top_k=args.top_k)
            for p in probs
        ]
        t_beam = (time.perf_counter() - t0) * 1000.0 / len(rows)

        beam_oracle = [
            r if any(t == r for t, _ in h) else (h[0][0] if h else "")
            for h, r in zip(all_beams, refs)
        ]

        configs = {
            "greedy": greedy_preds,
            f"beam{args.beam_width}_plain": [h[0][0] if h else "" for h in all_beams],
            f"beam{args.beam_width}_tr50k_v2": [rescore_v2(h, lex_50k, char_lm=None) for h in all_beams],
            f"beam{args.beam_width}_tr50k_lm": [rescore_v2(h, lex_50k, char_lm=char_lm, oov_lp=oov_lp) for h in all_beams],
            f"beam{args.beam_width}_comb_v2": [rescore_v2(h, lex_combined, char_lm=None) for h in all_beams],
            f"beam{args.beam_width}_comb_lm": [rescore_v2(h, lex_combined, char_lm=char_lm, oov_lp=oov_lp) for h in all_beams],
            f"beam{args.beam_width}_comb_lm_hi": [rescore_v2(h, lex_combined, char_lm=char_lm, oov_lp=oov_lp, word_bonus=2.6, stem_bonus=1.3, freq_weight=0.45, case_penalty=2.0, char_lm_weight=0.9, max_ctc_gap=6.5) for h in all_beams],
            f"beam{args.beam_width}_ORACLE": beam_oracle,
        }

        print(f"\n=== {args.name} on {ds_name} (N={len(rows)}) | beam{args.beam_width}={t_beam:.2f}ms/line (Py) ===", flush=True)
        ds_res = {"beam_ms_py": round(t_beam, 2), "modes": {}}
        base_exact = None
        for cname, preds in configs.items():
            m = eval_preds(preds, refs)
            if base_exact is None:
                base_exact = m["exact"]
            delta = m["exact"] - base_exact
            ds_res["modes"][cname] = {k: round(v, 3) for k, v in m.items()}
            print(f"  {cname:22s} | exact={m['exact']:6.2f}% ({delta:+5.2f}p) | word={m['word_acc']:6.2f}% | cer={m['cer']:5.2f}%", flush=True)
        report[ds_name] = ds_res

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved report -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
