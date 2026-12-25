"""Export compact Flash-mappable binary lexicon + quantized Char-4gram LM (`tr_flash_lex.bin`)
for ESP32-P4 / ESP32-S3 (`InviolusOCR v3/v3.1`).

Binary format `ILX1` (little-endian, zero dynamic RAM allocation on MCU):
  Header (16 bytes):
    magic[4]   = b"ILX1"
    n_words    = uint32   (sorted UTF-8 lowercase words)
    n_ngrams   = uint32   (sorted FNV1a-32 hashed char 4-grams)
    pool_bytes = uint32   (size of packed word string pool)
  Word Index (n_words * 4 bytes):
    uint32 entry = (byte_offset << 8) | freq_q8   (freq_q8 = round(log10(freq) * 32), clamped 0..255)
  Word Pool (pool_bytes bytes):
    length-prefixed UTF-8 strings: [uint8 len][utf8 bytes...]
  Char-4gram Table (n_ngrams * 5 bytes, sorted by uint32 hash):
    uint32 fnv1a_32_hash, int8 logp_q4  (logp = logp_q4 / 16.0)

Zero-leakage: Built strictly from tr_50k.txt + train-only CSVs (never test splits).
"""
from __future__ import annotations

import argparse
import bisect
import struct
from pathlib import Path

from bench_beam_dawg import build_char_lm, load_tr50k, load_train_only_vocab


def fnv1a_32(data: bytes) -> int:
    h = 0x811C9DC5
    for b in data:
        h ^= b
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h


def export_ilx1(
    lex: dict[str, float],
    char_lm: dict[str, float],
    out_path: Path,
) -> dict[str, int]:
    # 1. Sort words by UTF-8 bytes so MCU can binary-search directly with memcmp
    items = sorted(((w.encode("utf-8"), sc) for w, sc in lex.items()), key=lambda x: x[0])
    index_buf = bytearray()
    pool_buf = bytearray()

    for wb, sc in items:
        if len(wb) > 255:
            continue
        off = len(pool_buf)
        assert off < (1 << 24), "Word pool exceeded 16 MiB 24-bit offset limit"
        fq = max(0, min(255, int(round(sc * 32.0))))
        index_buf += struct.pack("<I", (off << 8) | fq)
        pool_buf.append(len(wb))
        pool_buf += wb

    # 2. Quantize & sort char-4gram hashes (resolve rare 32-bit collisions by keeping higher prob)
    ng_map: dict[int, int] = {}
    for g, lp in char_lm.items():
        h = fnv1a_32(g.encode("utf-8"))
        q = max(-128, min(127, int(round(lp * 16.0))))
        if h not in ng_map or q > ng_map[h]:
            ng_map[h] = q
    ng_items = sorted(ng_map.items(), key=lambda x: x[0])
    ng_buf = bytearray()
    for h, q in ng_items:
        ng_buf += struct.pack("<Ib", h, q)

    header = struct.pack("<4sIII", b"ILX1", len(index_buf) // 4, len(ng_items), len(pool_buf))
    blob = bytes(header) + bytes(index_buf) + bytes(pool_buf) + bytes(ng_buf)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(blob)

    return {
        "total_bytes": len(blob),
        "n_words": len(index_buf) // 4,
        "word_index_bytes": len(index_buf),
        "word_pool_bytes": len(pool_buf),
        "n_ngrams": len(ng_items),
        "ngram_table_bytes": len(ng_buf),
    }


def verify_ilx1(path: Path, sample_words: list[str]) -> None:
    data = path.read_bytes()
    magic, n_words, n_ngrams, pool_bytes = struct.unpack_from("<4sIII", data, 0)
    assert magic == b"ILX1"
    idx_off = 16
    pool_off = idx_off + n_words * 4
    ng_off = pool_off + pool_bytes
    assert ng_off + n_ngrams * 5 == len(data)

    def lookup_word(w: str) -> float | None:
        target = w.encode("utf-8")
        lo, hi = 0, n_words - 1
        while lo <= hi:
            mid = (lo + hi) >> 1
            entry = struct.unpack_from("<I", data, idx_off + mid * 4)[0]
            off = entry >> 8
            fq = entry & 0xFF
            wlen = data[pool_off + off]
            cur = data[pool_off + off + 1 : pool_off + off + 1 + wlen]
            if cur == target:
                return fq / 32.0
            if cur < target:
                lo = mid + 1
            else:
                hi = mid - 1
        return None

    for w in sample_words:
        sc = lookup_word(w)
        print(f"  verify lookup('{w}') -> log10_freq={sc}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tr50k-only", action="store_true")
    args = ap.parse_args()

    lex = load_tr50k(Path("/root/ocr/data/wordlists/tr_50k.txt"))
    train_csvs = [
        Path("/root/ocr/data/tstr_labels.csv"),
        Path("/root/ocr/ocr_new/donut_labels.csv"),
        Path("/root/ocr/data/ocrveri_train_labels.csv"),
        Path("/root/ocr/data/labels.csv"),
    ]
    if not args.tr50k_only:
        lex_train = load_train_only_vocab(train_csvs, min_freq=2)
        for w, sc in lex_train.items():
            lex[w] = max(lex.get(w, -1.0), sc)

    char_lm, _ = build_char_lm(lex, train_csvs, order=4)
    meta = export_ilx1(lex, char_lm, args.out)
    print(f"Exported {args.out}: {meta}", flush=True)
    verify_ilx1(args.out, ["bir", "devlet", "türkiye", "sipariş", "işlem", "xyznonexistent"])


if __name__ == "__main__":
    main()
