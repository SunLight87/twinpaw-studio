# AGENTS.md — TwinPaw Studio Working Contract

## What This Project Is
TwinPaw Studio is a zero-server-cost browser AI pet keepsake & fair rescue-twin micro-fundraising prototype for **Kaggle PetFinder.my – AI Fur Good** (MIT code / CC BY 4.0 docs). All neural inference runs locally in a dedicated Web Worker (`$0.00` AI server cost).

## How to Run & Verify
- **Web dev / build (Windows PowerShell 5.1 — use `;`, never `&&`):**
  - `cd web; npm run dev` (auto-syncs ORT worker files to `public/ort/`)
  - `cd web; npm run build` (runs `prepare:ort` → `build:widget` → `tsc -b` → `vite build` → `verify-build.mjs`)
  - `cd web; npm run preview` (serves production `dist/` on `http://127.0.0.1:4173/` with COOP/COEP headers)
- **ML Notebook & Parity:**
  - `python ml/build_kaggle_notebook.py` → pushes via `kaggle kernels push -p notebooks/kaggle_kernel`
  - `node tests/test_parity_py_vs_js.mjs` (raw-input Python↔JS parity `< 1e-5` once `adoption_compact_model.json` is synced)
- **Design lint:** `node C:\Users\45508\.gemini\config\skills\hallmark\scripts\sloplint.mjs --genre editorial --scope app d:\bisai\petfinder\web\src`

## Tech Stack & Hard Boundaries
- **Frontend:** Vite 6, React 18, TypeScript, Tailwind 4, `onnxruntime-web@1.31.1` (exact pin), `smartcrop`, self-hosted `@fontsource` latin fonts (`0` external CDN calls).
- **Worker Rule:** ALL ONNX sessions run in `web/src/engine/vision.worker.ts` (`proxy = false`, `wasmPaths = origin + "/ort/"`). Never run ORT on the UI thread or set `proxy = true` in Vite.
- **Safari Rule:** Never use `CanvasRenderingContext2D.filter` in `studioRenderer.ts` (unsupported on Safari/iOS); use bilinear blur pyramid + `Float32Array` mask blur.
- **Edge & Security Rules:** Every `dist/` file must stay `< 25 MiB` (Cloudflare Pages cap). `public/_headers` MUST detach `COOP/COEP/CORP` with `!` on `/widget/*` and set `CORP: cross-origin`. `twinpaw-widget.ts` must never use `innerHTML`. Live Kaggle demo stays pure static `localStorage` (no unauthenticated public D1 writes).
- **Compliance Rules (Rule 4b & Commercial OSI):** Zero live scraping of `petfinder.my`; zero PetFinder raw photos or starter CSVs in Git or `web/public/`; keep `THIRD_PARTY_NOTICES.txt` synced; never use `CC BY-NC`, `GPL`, or `AGPL` dependencies.

## Key Directories
- `ml/build_kaggle_notebook.py` & `notebooks/kaggle_kernel/` — authoritative V2 ML training/export pipeline
- `web/src/engine/` — `vision.worker.ts`, `visionEngine.ts`, `studioRenderer.ts`, `adoptionEngine.ts`, `fairRouter.ts`
- `web/widget/twinpaw-widget.ts` — XSS-safe `< 3 KB` standalone embeddable widget
- `web/functions/api/ledger.ts` — optional hardened Cloudflare D1 Pages Function
- `web/public/models/` — deployed ONNX & JSON artifacts (`u2netp.onnx` present; V2 Kaggle artifacts sync here after `Run All`)

## Current State & Next Step
- **Code, ML v8 (V3 First-Principles) & Verification:** Full V3 architecture implemented and verified:
  - Public Kaggle Notebook **v8** (`twinpaw-studio-end-to-end-ml-browser-onnx`, `COMPLETE`, Public): PCA-128 + InfoNCE metric retrieval (`59.83%` blind Recall@5 beating raw 576-d `55.17%`), `100.0%` near-duplicate Recall@1%FPR, 3-tier Real Natural-Photo OOD (`0.9964` AUROC, `1.25%` FPR@95%TPR on Imagenette 9 non-pet classes), Unified Multimodal Browser Adoption (`0.7639` GroupKFold AUC, `0.4903` Perm Null, `4.442e-9` 20-case raw parity across 10 tabular + 10 multimodal cases).
  - Hardened V3 Web App: progressive 2-stage Worker `u2netp` bokeh, `512×512` pure-JS morphological die-cut WhatsApp sticker, OpenCV-verified zero-dep QR encoder (`qrCanvas.ts`) for free 9:16 Viral Story & B-end Shelter Adoption Flyer, interactive Fairness Policy toggle, duplicate `14.85 MB` WASM stripped (`dist/` = `28.97 MB`, 33 files `< 25 MiB`), Hallmark `sloplint` = `0 FAIL / 0 WARN`, and 13/13 live Chromium E2E PASS (`0` errors, `0` 404s, `0` external CDNs).
- **Live Deployment & Published Assets:**
  - Public MIT GitHub Repo: `https://github.com/SunLight87/twinpaw-studio`
  - Live Cloudflare Pages Demo: `https://twinpaw-studio-demo.pages.dev/` (verified COOP/COEP/CORP edge headers & live Worker ONNX inference)
  - Public YouTube Demo Video (`2:49`): `https://youtu.be/UHyct68BPDE`
  - Public Kaggle Notebook (v8): `https://www.kaggle.com/code/teklubroderick/twinpaw-studio-end-to-end-ml-browser-onnx`
- **Next Step:** Fill, review, and submit Kaggle Writeup before `2027-02-28 23:59 UTC`.
