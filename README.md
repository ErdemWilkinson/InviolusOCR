# InviolusOCR

Compact, full-int8 CNN-CTC recognizer for a single horizontal line of printed Turkish text (`32x256` grayscale), built for ESP32-P4 and ESP32-S3 microcontrollers.

[Live Demo (HF Space)](https://huggingface.co/spaces/inviolus/inviolusocr-demo) · GitHub: [ErdemWilkinson/InviolusOCR](https://github.com/ErdemWilkinson/InviolusOCR) · Hugging Face: [inviolus/InviolusOCR](https://huggingface.co/inviolus/InviolusOCR)

## Status

- **ILX1 Flash Lexicon + CTC Prefix Beam-16 (2026-12-25, 0 GPU hours):** Zero-allocation C++17 decoder ([firmware/ilx1_decoder.h](firmware/ilx1_decoder.h)) over an `875 KB` XIP-Flash binary (`tr_flash_lex.bin`: `53,334` leak-free Turkish words + `32,000` quantized Char-4gram hashes, `0 B` heap). Adds only **`2.25 ms`** (`3.68 µs/lookup`) on physical `ESP32-P4` (`360 MHz`), lifting INT8 accuracy by **`+6.4` to `+9.0` pts** on `TS-TR` and **`+3.8` to `+5.0` pts** on `Donut`. `v3.1-Base + ILX1` reaches **`66.22%` TS-TR / `48.73%` Donut**, surpassing `v1-Base` (`56.2% / 46.5%`) on every benchmark.
- **v3.1-GTC Donut Recovery (2026-12-25):** Warm-started from `v3-GTC` with `2×` Donut oversampling (`--init-keras`, `--donut-oversample 2`). `v3.1-Small` (`236 KB`) sets a new greedy best on both `TS-TR` (`54.86%`) and `Donut` (`36.21%`); with `ILX1`, it reaches **`61.26%` TS-TR / `40.54%` Donut** at **`6.11 FPS`** (`163.7 ms` total) on `ESP32-P4`.
- **v3-GTC (2026-12-24):** Replaces `MaxPool2D` with strided depthwise-separable convolutions to preserve Turkish diacritics (`ç, ğ, ı, İ, ö, ş, ü`), adds a training-only GTC cross-attention auxiliary head, applies TF-MOT QAT, and exports with **static `batch=1`** (`bad_ops=[]`: `ADD, CONV_2D, DEPTHWISE_CONV_2D, SOFTMAX`).
- **Not yet integrated into camera firmware:** Still requires a lightweight on-device line cropper (e.g., ROI viewfinder + horizontal Sobel energy cropper).

## Model Zoo (Full-INT8 QAT)

| Model | Params | INT8 Size | `TS-TR` Greedy → **`+ILX1`** | `Donut` Greedy → **`+ILX1`** | ESP32-P4 (`360 MHz`, CNN + `2.25 ms` ILX1) |
| :--- | ---: | ---: | :---: | :---: | :---: |
| **InviolusOCR v3.1-Base** | 309,354 | **377 KB** | 59.10% → **`66.22%`** (`+7.12p`) | 44.79% → **`48.73%`** (`+3.94p`) | **239.5 ms** (`4.18 FPS`) |
| **InviolusOCR v3.1-Small** | 178,786 | **236 KB** | 54.86% → **`61.26%`** (`+6.40p`) | 36.21% → **`40.54%`** (`+4.33p`) | **163.7 ms** (`6.11 FPS`) |
| **InviolusOCR v3.0-Nano** | 84,194 | **131 KB** | 40.33% → **`49.28%`** (`+8.95p`) | 19.39% → **`24.35%`** (`+4.96p`) | **106.3 ms** (`9.41 FPS`) |
| InviolusOCR v3.0-Base | 309,354 | 377 KB | 59.38% | 41.51% | 237.3 ms (`4.21 FPS`, greedy) |
| InviolusOCR v1-Base | 560,954 | 598 KB | 56.2% *(S3 GATHER fail)* | 46.5% | 1,404 ms (`0.71 FPS`) |
| InviolusOCR v1-Small | 274,450 | 298 KB | 46.0% *(S3 GATHER fail)* | 33.2% | 760 ms (`1.32 FPS`) |

*All `v3/v3.1` exports are static `batch=1` (`bad_ops=[]`) verified on physical `ESP32-P4 rev v1.3` (`360 MHz`, `ESP-IDF v5.3.5`, `-O3`, PSRAM arena `247.8 / 206.7 / 185.1 KB`). `ILX1` (`tr_flash_lex.bin`, `875 KB` Flash, `0 B` heap) is built strictly from `tr_50k.txt` + train splits (zero test leakage); using external `tr_50k.txt` alone already achieves `65.69%` TS-TR / `48.50%` Donut on `v3.1-Base`.*

## Training & Export (`v3-GTC`)

```bash
python scripts/train_v3_gtc.py \
  --out out/ocr_v3_base \
  --cache-dir out/ocr_v3_cache \
  --width 1.0 --minutes 95 --qat-minutes 18 --batch 128 --lr 2e-3 --gtc-weight 0.35
```

- **Input:** `[1, 32, 256, 1]` INT8 grayscale (`(pixel / 127.5) - 1.0`).
- **Output:** `[1, 1, 64, 90]` INT8 softmax probabilities over the 88-char Turkish alphabet + pad + CTC blank (`id=89`). Decoded via greedy CTC or `ILX1` Beam-16 (`scripts/bench_beam_dawg.py`, `firmware/ilx1_decoder.h`).

## Known Limitations

- **Unseen license plates:** Zero-shot plate accuracy is `< 1%` (plates are not in the training distribution).
- **Dataset license:** Training mixes include `CC BY-NC-SA 4.0` datasets (`TS-TR` / `Donut`), so published weights carry `CC BY-NC-SA 4.0`. A commercial-clean (`Apache-2.0`) retrain excluding NC-SA sources is planned.
- **No text detector:** Assumes a pre-cropped single horizontal text line.

## License

Code: [Apache License 2.0](LICENSE) (see [NOTICE](NOTICE)). Weights: `CC BY-NC-SA 4.0` (inherited from non-commercial training splits; see [MODEL_LICENSE.md](MODEL_LICENSE.md)).
