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
- **Code, ML v6 & Verification:** Hardened V2 web app, Worker ONNX engine, Safari renderer, DuitNow QR split, XSS-safe Shadow DOM widget, Kaggle Notebook v6 (`twinpaw-studio-end-to-end-ml-browser-onnx`, `COMPLETE` in `541 s`), raw-input Python↔JS parity (`max_cal_prob_diff = 4.838e-9`), production build (`34` files verified `< 25 MiB`), live Chromium E2E suite (all 4 samples, `51–94 ms` worker, `0 ms` UI freeze, lazy `u2netp` sticker, widget XSS & `#/?twin=` binding, `/judges` 20-case parity), and final competition docs (`writeup_draft_1500w.md`, `explainer_cheat_sheet_zh.md`, `video_storyboard_3min.md`) are ALL complete and verified.
- **Pending (Account-Level Submission Actions):** Push to public GitHub, deploy `web/dist/` to Cloudflare Pages (`wrangler pages deploy`), flip Kaggle Notebook v6 to Public, record <= 2:45 YouTube walkthrough, and submit Kaggle Writeup before `2027-02-28 23:59 UTC`.
