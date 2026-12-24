# InviolusOCR

Compact, full-int8 CNN-CTC recognizer for a single horizontal line of printed Turkish text (`32x256` grayscale), built for ESP32-P4 and ESP32-S3 microcontrollers.

GitHub: [ErdemWilkinson/InviolusOCR](https://github.com/ErdemWilkinson/InviolusOCR) · Hugging Face: [inviolus/InviolusOCR](https://huggingface.co/inviolus/InviolusOCR)

## Status

- **v3-GTC (2026-12-24):** Replaces `MaxPool2D` with strided depthwise-separable convolutions to preserve Turkish diacritics (`ç, ğ, ı, İ, ö, ş, ü`), adds a training-only GTC cross-attention auxiliary head, applies TF-MOT QAT, and exports with **static `batch=1`** (`bad_ops=[]`: `ADD, CONV_2D, DEPTHWISE_CONV_2D, SOFTMAX`). Fixes the `GATHER`/`REDUCE_PROD` crash that prevented v1/v2 dynamic-batch exports from allocating on `esp-tflite-micro` (ESP32-S3).
- **Real scene text (`TS-TR`, 2,078 real photos):** All three v3 tiers beat the published v1 models by `+3.2` to `+7.2` exact-line points while shrinking flash size by `21%–37%`.
- **Clean scanned documents (`Donut`, 2,563 lines):** Published v1 models remain `2–5` points ahead due to longer multi-stage pruning runs.
- **Not yet integrated into device firmware:** Still requires a lightweight on-device line cropper (e.g., ROI viewfinder + horizontal Sobel energy cropper) and optional Flash DAWG post-correction.

## Model Zoo (Full-INT8 QAT)

| Model | Params | INT8 Size | Static `batch=1` (`bad_ops=[]`) | `TS-TR` Exact / CER | `Donut` Exact / CER | Notes |
| :--- | ---: | ---: | :---: | :---: | :---: | :--- |
| **InviolusOCR v3-Base** | 309,354 | **377 KB** | Yes | **59.38%** / 18.76% | 41.51% / 15.18% | +3.18 pts TS-TR, −37% size vs v1 Base |
| **InviolusOCR v3-Small** | 178,786 | **236 KB** | Yes | **53.22%** / 22.17% | 31.10% / 19.61% | +7.22 pts TS-TR, −21% size vs v1 Small |
| **InviolusOCR v3-Nano** | 84,194 | **131 KB** | Yes | **40.33%** / 29.28% | 19.39% / 27.84% | +5.73 pts TS-TR, −23% size vs v1 Nano |
| InviolusOCR v1-Base | 560,954 | 598 KB | No *(S3 GATHER fail)* | 56.2% / 18.8% | **46.5%** / 12.6% | ESP32-P4: 1,404 ms/line |
| InviolusOCR v1-Small | 274,450 | 298 KB | No *(S3 GATHER fail)* | 46.0% / 23.9% | 33.2% / 18.1% | ESP32-P4: 760 ms/line |
| InviolusOCR v1-Nano | 144,330 | 171 KB | No *(S3 GATHER fail)* | 34.6% / 31.4% | 21.9% / 24.7% | ESP32-P4: ~420 ms/line |

*Scores are full-line exact match and character error rate (CER) of the exported INT8 `.tflite` files. QAT drop vs float on `TS-TR` is `< 0.82` pts across all v3 tiers (`0.09` pts on v3-Nano).*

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
