# TwinPaw Studio — Zero-Cost Browser Worker AI Pet Keepsakes & Fair Rescue Twin Funding (V3)

**Kaggle Hackathon Entry:** [PetFinder.my – AI Fur Good](https://www.kaggle.com/competitions/petfinder-ai-fur-good)  
**Live Interactive Demo (Cloudflare Pages):** [https://twinpaw-studio-demo.pages.dev/](https://twinpaw-studio-demo.pages.dev/)  
**Demo Video (2m49s, Public YouTube):** [https://youtu.be/UHyct68BPDE](https://youtu.be/UHyct68BPDE)  
**Public Kaggle Notebook (v8 Complete):** [teklubroderick/twinpaw-studio-end-to-end-ml-browser-onnx](https://www.kaggle.com/code/teklubroderick/twinpaw-studio-end-to-end-ml-browser-onnx)  
**Target Tracks:** Main Track · Budget Deployment Award · Premium Feature Award  
**License:** MIT (source code) · CC BY 4.0 (documentation) · Verbatim third-party notices in [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt).

---

## Core Architecture (V3 First-Principles Edition)

1. **Progressive Off-Main-Thread Browser Worker AI (`$0.00` AI Server Cost):**
   - All ONNX sessions run inside a dedicated Vite ES Module Worker ([vision.worker.ts](web/src/engine/vision.worker.ts)) with pinned `onnxruntime-web@1.31.1`, static `/ort/` WASM SIMD (`proxy = false`, silent idle warmup), and a build plugin that strips Vite's duplicate `14.85 MB` WASM blob (`dist/` total `28.97 MB`, 33 files all `< 25 MiB`).
   - **Two-Stage Progressive Studio & WhatsApp Die-Cut Sticker:** Instant `~50–90 ms` preview + Rescue Twin match, followed seamlessly by background Worker Apache-2.0 `u2netp.onnx` neural bokeh cutout (`0 ms` UI freeze, auto-fallback on dark fur) and a `512×512` white vinyl die-cut sticker (pure-JS morphological `Float32Array` mask dilation, Safari/iOS-safe with zero `ctx.filter`).
   - **Zero-CAC Viral QR Loop & B-End Shelter Flyers:** Pure-TS zero-dependency ISO 18004 QR encoder ([qrCanvas.ts](web/src/engine/qrCanvas.ts), verified via OpenCV `QRCodeDetector`) powers free 9:16 Viral Twin Story Cards (`#/?twin=<petId>`) and 1-click printable B-end Shelter Adoption Flyers in [RescuerWorkbench.tsx](web/src/pages/RescuerWorkbench.tsx).
2. **PCA-128 + Symmetric InfoNCE Metric Retrieval (`59.8%` Blind Recall@5):**
   - Single Apache-2.0 `MobileNetV3-Small` backbone (`twinpaw_vision.onnx`, `7.47 MB`, `min_emb_cos = 0.99973` vs PyTorch across 200 real photos) initialized with train-fold **PCA-128** and trained with **Symmetric In-Batch InfoNCE** on `6,536` strict train-fold real same-pet pairs (`PetID-1 ↔ PetID-2`).
   - On `600` blind `fold_0` pairs: **`43.33%` Recall@1 / `59.83%` Recall@5 / `0.5181` MRR**, beating uncompressed 576-d raw ImageNet (`55.17%`) in `4.5×` fewer dimensions, while lifting stolen-photo near-duplicate Recall@1%FPR to **`100.0%` (AUROC `1.0000`)** and B-end `k=4` cover ranking regret reduction to **`-39.41%` (`63.05%` pairwise acc)**.
3. **Modality-Dropout Unified Multimodal Browser Adoption Engine (`0.7639` GroupKFold AUC):**
   - Strict 5-fold `StratifiedGroupKFold(RescuerID)` (0 overlap vs `4,698` naive overlap; `Permutation Null AUC = 0.4903`) with nested Group-OOF `600`-term bilingual `(1,2)`-gram TF-IDF Ridge (binary + ordinal `AdoptionSpeed/4`), deconfounded `is_unsterilized_adult`, `12-d` Vision SVD + Pawpularity (`15%` modality dropout), and Group-OOF Temperature Calibration (`T = 0.95`) in one `220 KB` pure-JS bundle.
   - End-to-end **raw-input Python↔JS parity** across 20 fixtures (10 no-vision incl. astral emojis + 10 multimodal): **`max_cal_prob_diff = 4.442e-9`** (`tests/test_parity_py_vs_js.mjs` & `/judges`).
4. **3-Tier Real Natural-Photo OOD Blocking & Interactive 3-Mode Fair Routing:**
   - Disjoint-calibrated 2-parameter Logistic OOD fusion (`logit(ImageNet pet prob) + DisMax z`) achieves **AUROC `0.9964` (`FPR@95%TPR = 1.25%`) on 240 real 320px natural non-pet photographs (`imagenette2-320`, 9 non-pet classes)**, **`0.9900`** on synthetic UI/receipts, and only `7.58%` FPR on hard human/cage rescue photos.
   - Interactive live routing toggle (`Fair Deficit` / `Greedy Sim` / `Static Risk`) on `StudioHome`; 60-second edge sync cuts Gini from `0.9721` static collapse to **`0.6195`** (`64.7%` unique pets funded, `44.4%` long-stay share).
5. **Malaysian DuitNow QR Economics, XSS-Safe Widget & Zero-404 Static Hosting:**
   - Shared `computeFundSplit()` defaults to **DuitNow QR (`0.5%` MDR)** preserving `RM 8.46` (`84.6%`) to KYC-verified shelter pools per `RM 10` pledge (`$0.12` amortized hosting / `1,000` MAU -> `+$21.14` net even at 1% stress vs `-$45.12` cloud LLM loss).
   - XSS-safe `2.77 KB` (`1.35 KB` gzip) Shadow DOM widget ([twinpaw-widget.ts](web/widget/twinpaw-widget.ts)); `/api/ledger` gated by `VITE_ENABLE_EDGE_LEDGER` for 0 console 404s on static Cloudflare Pages.

---

## Quick Start & Verification Gates

```powershell
# 1. Build web app + XSS-safe widget + automated Cloudflare <25 MiB & dedupe gates
cd web; npm run build

# 2. Preview production bundle locally (with COOP/COEP headers)
cd web; npm run preview

# 3. Verify 20-case raw-input (10 tabular + 10 multimodal) Python <-> JS parity (< 1e-5)
node tests/test_parity_py_vs_js.mjs
```

---

## Compliance & Data Isolation

- **Zero Live Scraping:** No code queries or crawls `petfinder.my`.
- **Zero Raw Data Redistribution (Rule 4b):** Official Kaggle starter datasets are `.gitignore`d; **zero** PetFinder.my photos are stored in Git or deployed to Cloudflare Pages.
- **Simulated Payments:** All checkout flows are explicitly labeled sandbox/simulated (`DuitNow QR / TNG / FPX / 4242 4242 4242 4242`).
- **License Ledger & Notices:** See [docs/THIRD_PARTY_LICENSES.md](docs/THIRD_PARTY_LICENSES.md) and [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt).
