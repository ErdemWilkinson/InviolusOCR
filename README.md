# InviolusOCR

Compact, full-int8 CNN-CTC recognizer for a single horizontal line of printed Turkish text (`32x256` grayscale), built for ESP32-P4 and ESP32-S3 microcontrollers.

GitHub: [ErdemWilkinson/InviolusOCR](https://github.com/ErdemWilkinson/InviolusOCR) · Hugging Face: [inviolus/InviolusOCR](https://huggingface.co/inviolus/InviolusOCR)

## Status

- **v3.1-GTC Donut Recovery (2026-12-25):** Warm-started from `v3-GTC` with `2×` Donut oversampling (`--init-keras`, `--donut-oversample 2`). `v3.1-Small` (`236 KB`) sets a new best on **both** `TS-TR` (`54.86%`, `+1.64` pts vs v3.0 Small) and `Donut` (`36.21%`, `+5.11` pts vs v3.0 Small, surpassing v1-Small's `33.2%`). `v3.1-Base` (`377 KB`) lifts `Donut` by `+3.28` pts (`41.51% → 44.79%`) with `-0.28` pts on `TS-TR` (`59.10%`).
- **v3-GTC (2026-12-24):** Replaces `MaxPool2D` with strided depthwise-separable convolutions to preserve Turkish diacritics (`ç, ğ, ı, İ, ö, ş, ü`), adds a training-only GTC cross-attention auxiliary head, applies TF-MOT QAT, and exports with **static `batch=1`** (`bad_ops=[]`: `ADD, CONV_2D, DEPTHWISE_CONV_2D, SOFTMAX`). Fixes the `GATHER`/`REDUCE_PROD` crash that prevented v1/v2 dynamic-batch exports from allocating on `esp-tflite-micro` (ESP32-S3).
- **Verified on physical `ESP32-P4` silicon (2026-12-25):** `v3/v3.1` INT8 exports run `4.0×–5.9×` faster than `v1` on real `ESP32-P4 rev v1.3` (`360 MHz`, `ESP-IDF v5.3.5`, `-O3`, `0` errors): `104.1 ms` Nano, `163.4 ms` Small, `237.3 ms` Base.
- **Not yet integrated into device firmware:** Still requires a lightweight on-device line cropper (e.g., ROI viewfinder + horizontal Sobel energy cropper) and optional Flash DAWG post-correction.

## Model Zoo (Full-INT8 QAT)

| Model | Params | INT8 Size | Static `batch=1` (`bad_ops=[]`) | `TS-TR` Exact / CER | `Donut` Exact / CER | ESP32-P4 (`360 MHz`) |
| :--- | ---: | ---: | :---: | :---: | :---: | :---: |
| **InviolusOCR v3.1-Base** | 309,354 | **377 KB** | Yes | 59.10% / 19.24% | **44.79%** / 13.80% | **237.3 ms** (`4.21 FPS`) |
| **InviolusOCR v3.0-Base** | 309,354 | **377 KB** | Yes | **59.38%** / 18.76% | 41.51% / 15.18% | **237.3 ms** (`4.21 FPS`) |
| **InviolusOCR v3.1-Small** | 178,786 | **236 KB** | Yes | **54.86%** / 21.87% | **36.21%** / 17.40% | **163.4 ms** (`6.12 FPS`) |
| InviolusOCR v3.0-Small | 178,786 | 236 KB | Yes | 53.22% / 22.17% | 31.10% / 19.61% | 163.4 ms (`6.12 FPS`) |
| **InviolusOCR v3.0-Nano** | 84,194 | **131 KB** | Yes | **40.33%** / 29.28% | 19.39% / 27.84% | **104.1 ms** (`9.61 FPS`) |
| InviolusOCR v1-Base | 560,954 | 598 KB | No *(S3 GATHER fail)* | 56.2% / 18.8% | **46.5%** / 12.6% | 1,404 ms (`0.71 FPS`) |
| InviolusOCR v1-Small | 274,450 | 298 KB | No *(S3 GATHER fail)* | 46.0% / 23.9% | 33.2% / 18.1% | 760 ms (`1.32 FPS`) |
| InviolusOCR v1-Nano | 144,330 | 171 KB | No *(S3 GATHER fail)* | 34.6% / 31.4% | 21.9% / 24.7% | ~420 ms (`2.38 FPS`) |

*Scores are full-line exact match and character error rate (CER) of the exported INT8 `.tflite` files. `v3.1` shares the exact static INT8 graph and PSRAM tensor arena (`247.8 KB` Base, `206.7 KB` Small, `185.1 KB` Nano) measured on physical `ESP32-P4 rev v1.3` (`360 MHz`, `ESP-IDF v5.3.5`, `-O3`).*

## Training & Export (`v3-GTC`)

```bash
python scripts/train_v3_gtc.py \
  --out out/ocr_v3_base \
  --cache-dir out/ocr_v3_cache \
  --width 1.0 --minutes 95 --qat-minutes 18 --batch 128 --lr 2e-3 --gtc-weight 0.35
```

- **Input:** `[1, 32, 256, 1]` INT8 grayscale (`(pixel / 127.5) - 1.0`).
- **Output:** `[1, 1, 64, 73]` INT8 softmax probabilities over the Turkish alphabet + CTC blank (`alphabet.json`). Greedy CTC collapse decodes the text line.

## Known Limitations

- **Unseen license plates:** Zero-shot plate accuracy is `< 1%` (plates are not in the training distribution).
- **Dataset license:** Training mixes include `CC BY-NC-SA 4.0` datasets (`TS-TR` / `Donut`), so published weights carry `CC BY-NC-SA 4.0`. A commercial-clean (`Apache-2.0`) retrain excluding NC-SA sources is planned.
- **No text detector:** Assumes a pre-cropped single horizontal text line.

## License

Code: [Apache License 2.0](LICENSE) (see [NOTICE](NOTICE)). Weights: `CC BY-NC-SA 4.0` (inherited from non-commercial training splits; see [MODEL_LICENSE.md](MODEL_LICENSE.md)).
