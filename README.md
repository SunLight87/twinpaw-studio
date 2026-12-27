# TwinPaw Studio — Zero-Cost Browser Worker AI Pet Keepsakes & Fair Rescue Twin Funding

**Kaggle Hackathon Entry:** [PetFinder.my – AI Fur Good](https://www.kaggle.com/competitions/petfinder-ai-fur-good)  
**Public Kaggle Notebook:** [teklubroderick/twinpaw-studio-end-to-end-ml-browser-onnx](https://www.kaggle.com/code/teklubroderick/twinpaw-studio-end-to-end-ml-browser-onnx)  
**Target Tracks:** Main Track · Budget Deployment Award · Premium Feature Award  
**License:** MIT (source code) · CC BY 4.0 (documentation) · Verbatim third-party notices in [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt).

---

## Core Architecture (Hardened V2)

1. **Off-Main-Thread Browser Worker AI (`$0.00` AI Server Cost):**
   - All ONNX sessions run inside a dedicated Vite ES Module Worker ([vision.worker.ts](web/src/engine/vision.worker.ts)) using pinned `onnxruntime-web@1.31.1` and static `/ort/ort-wasm-simd-threaded.{mjs,wasm}` (`proxy = false`, single serialized Promise queue, `0 ms` UI freeze).
   - **Self-Hosted Zero-CDN Cold Load:** Unmodified SIL OFL 1.1 `@fontsource` latin fonts replace external Google Fonts, paired with route & engine lazy splitting (`dist/` entry JS ~61 KB gzip) and `COOP/COEP` isolation (`/widget/*` explicitly detached with `!` and `CORP: cross-origin`).
   - **Safari/iOS & Mobile OOM Safety:** Zero `CanvasRenderingContext2D.filter` calls (hardware bilinear blur pyramid + `Float32Array` 3×3 mask blur), immediate `1280px` `createImageBitmap` downscaling for 48 MP smartphone uploads, content-keyed `mask320` LRU cache (`< 20 ms` preset switch), and on-demand lazy loading of Apache-2.0 `u2netp.onnx`.
2. **Leak-Free Adoption Wait-Risk & Raw-Input Parity:**
   - Strict 5-fold `StratifiedGroupKFold(group=RescuerID)` (0 rescuer overlap) on PetFinder.my Adoption Prediction (`14,993` profiles) with **Nested Group-OOF Ridge & Target Encoding** in both CV and the final deployed `120`-tree pure-JS browser model (`~22 KB` gzip, raw well-calibrated probabilities), verified by a **Permutation Null Check (`AUC ~ 0.50`)** and **20 end-to-end raw-input Python↔JS parity fixtures** (`tests/test_parity_py_vs_js.mjs`, `< 1e-5` max error).
3. **Decoupled Anti-Collapse Twin Retrieval, Single-Pass OOD & Truthful Multi-Photo Cover Ranking:**
   - Single `MobileNetV3-Small` backbone (`forward_features` 576-ch + unbiased `ReduceMean` GAP + ONNX-safe `AvgPool2d(4,3)` + FP32 depthwise convs) decouples:
     - **128-d Rescue Twin Branch:** Frozen ImageNet residual + order-invariant 7-bit multi-label color (`Color1 < Color2 < Color3` is ascending ID-sorted) + `FurLength` + `MaturitySize`, evaluated on non-circular **Cross-Photo Same-Pet Retrieval (`PetID-2 → PetID-1` Recall@1/@5)**.
     - **Single-Pass OOD Gate:** Frozen ImageNet-1K Dog/Cat probability + dedicated DisMax head on strictly disjoint calibration/test splits.
     - **Truthful B-End Multi-Photo Cover Ranker:** Benchmarked on held-out labeled Pawpularity `k=4` candidate sets (Top-1 Regret & Pairwise Accuracy) without fake synthetic backdrops.
4. **Realistic 3-Mode Fairness Routing & Malaysian DuitNow QR Unit Economics:**
   - Compares Greedy, Static Risk, Isolated Browser (`localStorage` Plackett-Luce), 60-second Edge Batch Sync, and Ideal Global Dynamic Deficit.
   - Uses a single shared `computeFundSplit()` across checkout, receipts, and optional server validation modeling real Malaysian rails: **DuitNow QR (`0.5%` MDR — recommended for RM 10)**, TNG eWallet (`1.5%`), FPX (`RM 1.00` flat), and Card (`3% + RM 1.00`), routing payouts to KYC-verified partner shelters and direct vet vouchers.
5. **XSS-Safe `< 3 KB` Embeddable Widget & Pure-Static Demo Uptime:**
   - [twinpaw-widget.ts](web/widget/twinpaw-widget.ts) builds DOM strictly via `createElement` + `.textContent` (zero `innerHTML`) and forwards `#/?twin=<petId>`.
   - Live competition demo runs pure static (`localStorage`) for guaranteed uptime through `2027-04-30`; optional [functions/api/ledger.ts](web/functions/api/ledger.ts) includes 2 KB cap, same-origin check, server-generated UUID/timestamp, `caches.default`, and optional Turnstile `siteverify`.

---

## Quick Start & Verification Gates

```powershell
# 1. Build web app + XSS-safe widget + automated Cloudflare <25 MiB & security gates
cd web; npm run build

# 2. Preview production bundle locally (with COOP/COEP headers)
cd web; npm run preview

# 3. Verify 20-case raw-input Python <-> JS parity (< 1e-5) after syncing Kaggle outputs
node tests/test_parity_py_vs_js.mjs
```

---

## Compliance & Data Isolation

- **Zero Live Scraping:** No code queries or crawls `petfinder.my`.
- **Zero Raw Data Redistribution (Rule 4b):** Official Kaggle starter datasets are `.gitignore`d; **zero** PetFinder.my photos are stored in Git or deployed to Cloudflare Pages.
- **Simulated Payments:** All checkout flows are explicitly labeled sandbox/simulated (`DuitNow QR / TNG / FPX / 4242 4242 4242 4242`).
- **License Ledger & Notices:** See [docs/THIRD_PARTY_LICENSES.md](docs/THIRD_PARTY_LICENSES.md) and [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt).
