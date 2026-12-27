# Third-Party Open-Source, Font & Pretraining Provenance Ledger (TwinPaw Studio)

> Compliance policy: Per PetFinder.my – AI Fur Good Competition Rules & Host FAQ, **100% of external runtime code, libraries, fonts, and published model weights carry commercial-compatible OSI / open-font licenses (`MIT`, `Apache-2.0`, `BSD-3-Clause`, `ISC`, `SIL OFL 1.1`)**.  
> Strictly excluded: `CC BY-NC` (e.g., `briaai/RMBG-*`), `AGPL` (e.g., `@imgly/background-removal`), and `GPL` (e.g., `aetilius/pHash`).  
> Full verbatim license notices are bundled in [THIRD_PARTY_NOTICES.txt](../THIRD_PARTY_NOTICES.txt) and deployed at `/THIRD_PARTY_NOTICES.txt`.

| Component | Source / Upstream | License | Commercial Use | Role in TwinPaw Studio |
| :--- | :--- | :--- | :---: | :--- |
| **TwinPaw Studio Code** | This repository | MIT | Yes | Application, V2 training pipeline, browser worker inference |
| **TwinPaw Studio Docs / Writeup** | This repository | CC BY 4.0 | Yes | Documentation & Kaggle Writeup |
| **PetFinder.my Starter Datasets** | Kaggle `petfinder-ai-fur-good` (Adoption Prediction + Pawpularity) | Competition Rules (Non-redistribution) | Competition / PetFinder.my deployment | Offline training & validation only; strictly `.gitignore`d; zero raw photos hosted or downloadable |
| **ONNX Runtime Web (`1.31.1`)** | `microsoft/onnxruntime` | MIT | Yes | Dedicated Web Worker WASM SIMD inference (`public/ort/`) |
| **U²-Netp (`u2netp.onnx`)** | `xuebinqin/U-2-Net` (ONNX via `danielgatis/rembg`, MIT) | Apache-2.0 | Yes | Optional lazy-loaded 4.36 MiB foreground pet matting for chat stickers |
| **timm (`mobilenetv3_small_100`)** | `huggingface/pytorch-image-models` | Apache-2.0 | Yes | Shared vision backbone (`forward_features` 576-ch + frozen ImageNet-1k OOD head) |
| **smartcrop.js** | `jwagner/smartcrop.js` | MIT | Yes | Non-destructive content-aware framing |
| **LightGBM** | `microsoft/LightGBM` | MIT | Yes | Group-OOF calibrated 120-tree browser wait-risk engine |
| **scikit-learn / SciPy / NumPy** | PyData Ecosystem | BSD-3-Clause | Yes | StratifiedGroupKFold, Nested Group-OOF TF-IDF Ridge, calibration |
| **Self-Hosted Fonts (`@fontsource`)** | `fraunces`, `plus-jakarta-sans`, `jetbrains-mono` (unmodified latin CSS) | SIL OFL 1.1 | Yes (bundled, not resold standalone) | Zero-external-CDN typography compatible with `COEP: require-corp` |
| **React / Vite / Tailwind / Lucide** | Open-source web ecosystem | MIT / ISC | Yes | Static SPA frontend & XSS-safe `< 3 KB` embeddable widget |
| **Built-in Demo Sample Photos** | `web/public/samples/sample_{cat,dog,kennel}.jpg` (synthetic demo renders) & `sample_ood_receipt.png` (generated via `ml/make_ood_sample.py`) | Project MIT / original synthetic demo assets | Yes (zero PetFinder starter photos) | Instant offline demo testing without touching competition photos |
| **Cloudflare Pages / Workers / D1** | Cloudflare | Free / Commercial SaaS | Yes | Static asset hosting (`< 25 MiB`/file), optional hardened D1 ledger |

## Upstream Pretraining Provenance & Enterprise Clean-Room Swap Path

In the interest of full legal transparency, while both `u2netp.onnx` and `timm`'s `mobilenetv3_small_100` weights are published by their authors under **Apache-2.0**, their original upstream pretraining used academic-sourced datasets (**DUTS-TR** for `u2netp` and **ImageNet-1k** for `MobileNetV3-Small`). This project **never downloads, redistributes, or trains on DUTS-TR or ImageNet**. For enterprises requiring strict clean-room pretraining provenance, `TwinPawDeployNetV2` and `vision.worker.ts` accept any drop-in ONNX backbone pretrained exclusively on CC-BY/OpenImages data without changing frontend code.
