# TwinPaw Studio: Zero-Server-Cost Browser AI Pet Keepsakes and Fair Rescue-Twin Micro-Fundraising

**Links:** [Live Demo](https://twinpaw-studio-demo.pages.dev/) · [Demo Video (2m49s)](https://youtu.be/UHyct68BPDE) · [GitHub Repo (MIT)](https://github.com/SunLight87/twinpaw-studio) · [Kaggle Notebook (v8)](https://www.kaggle.com/code/teklubroderick/twinpaw-studio-end-to-end-ml-browser-onnx) · License: MIT / CC BY 4.0

---

## 1. Problem, Product Loop & Zero-CAC Sustainable Viability

Small animal shelters and independent rescuers on PetFinder.my face three structural bottlenecks: **donor fatigue** (passive “Donate Now” buttons convert poorly), **unit-economics collapse** (cloud Vision/LLM APIs cost more than micro-gifts raise, while physical merch creates inventory/shipping loss), and **customer acquisition cost (CAC)**. Yet everyday pet owners photograph their cats and dogs daily and gladly pay small amounts for high-craft digital keepsakes.

**TwinPaw Studio** turns that impulse into a **100% digital, zero-AI-server-cost fundraising flywheel**:
1. **Progressive Browser Keepsake Studio (C-End):** Uploading any cat or dog photo triggers a two-stage pipeline inside a dedicated Web Worker (`$0.00` cloud compute; photos never leave the device): instant `~50–90 ms` quality scoring, framing, and **Rescue Twin** matching, followed seamlessly by background Apache-2.0 `u2netp.onnx` neural bokeh cutout (`0 ms` UI freeze, auto-fallback on dark fur).
2. **Low-Friction Micro-Funding & RM 0 CAC Viral Loop:** Free users can export a watermarked **9:16 Viral Twin Story Card** embedded with a pure-JS scannable QR code deep-linking to `#/?twin=<petId>`, driving organic peer-to-peer acquisition at **RM 0 CAC**. Paid users unlock a watermark-free 3-pack (Editorial Keepsake Cover, `512x512` white vinyl die-cut WhatsApp Sticker PNG, and QR Rescue Twin Impact Card) via a clearly labeled **simulated RM 10 (~$2.50) sandbox pledge**, routed exclusively to **KYC-verified partner shelter pools and direct clinic vet vouchers**.
3. **Free Rescuer Workbench & 1-Line Widget (B-End):** PetFinder.my’s 28,000+ rescuers rank natural multi-photo covers locally, compute live **multimodal wait risk**, export **printable QR Shelter Adoption Flyers**, and triage risky asks. Any listing embeds our **2.77 KB (`1.35 KB` gzip) XSS-safe Shadow DOM widget** in one `<script>` tag (`#/?twin=<petId>`) with zero live scraping.

---

## 2. Primary-Source Data Forensics & Unified Multimodal Browser Modeling

All training uses only the two official Kaggle starter datasets—**Adoption Prediction** (`14,993` profiles, `5,595` rescuers, `27.99%` long-stay `AdoptionSpeed == 4`) and **Pawpularity** (`9,912` photos, 12 flags)—with **zero paid Google Vision/NL JSON features**, so every feature runs free on arbitrary unseen user inputs.

Primary-source forensics uncovered four dataset realities driving our V3 design:
* **Rescuer clustering dominates:** `67.82%` of outcome variance lies between rescuers; naive random 5-fold CV overlaps `4,698` rescuers, inflating AUC by **`+0.0318`**.
* **Hidden schema & confounding traps:** `Color1 < Color2 < Color3` is `100%` ascending ID-sorted (encoded as an order-invariant 7-bit set), `1,510` purebred listings duplicate `Breed1 == Breed2`, and raw `sterilized_no` confounds young puppies (`<4m`, medically unsterilizable) with adult pets—fixed via explicit `is_unsterilized_adult` (`age >= 6m`), `age_x_is_cat`, and Malaysian bilingual cues (`kucing`, `anjing`, `tolong`, `whatsapp`).
* **Multi-photo & aspect-ratio structure:** `77.22%` of Adoption pets have `>= 2` photos (supplying real same-pet metric pairs and B-end cover ranking), while `86.0%` of Pawpularity photos are non-square (aspect ratio `> 1.2`), motivating **Letterbox + 4-D geometry features**.

We enforce strict **5-fold `StratifiedGroupKFold(RescuerID)`** (0 rescuer overlap) with **Nested Group-OOF** `600`-term bilingual `(1,2)`-gram TF-IDF Ridge for BOTH binary long-stay and continuous ordinal wait (`AdoptionSpeed/4`), plus `12-d` Vision SVD and predicted Pawpularity trained with **`15%` modality dropout** and 1-parameter Group-OOF Temperature Calibration (`T = 0.95`). One **`220 KB` pure-JS model** serves both 0-photo and uploaded-photo listings seamlessly, verified by a **Permutation Null Check (`AUC = 0.4903`)**:

| Model Stage (5-Fold RescuerID GroupKFold) | GroupKFold AUC | LogLoss | Brier | ECE |
| :--- | :---: | :---: | :---: | :---: |
| `M0_DummyPrior` | 0.4695 | 0.5936 | 0.2018 | 0.0006 |
| `M1_LogisticLinear` | 0.7429 | 0.5155 | 0.1708 | 0.0102 |
| `M2_LightGBM_Tabular` | 0.7491 | 0.5115 | 0.1693 | 0.0068 |
| `M3_CompactBrowser_Bigram_Ordinal_V3` (Naive leaked: `0.7837`) | 0.7519 | 0.5094 | 0.1685 | 0.0078 |
| **`M4_Unified_Multimodal_Browser_V3` (Deployed Pure JS)** | **0.7639** | **0.5008** | **0.1654** | **0.0100** |

Subgroup calibration holds tightly across Dogs (`0.7691` AUC, `ECE 0.0086`), Cats (`0.7556`, `ECE 0.0113`), Puppies/Kittens (`0.7302`, `ECE 0.0023`), Seniors (`0.7625`), and Zero-Photo listings (`62.46%` actual long-stay). End-to-end **raw-input Python-to-JavaScript parity** across 20 golden fixtures (10 no-vision incl. astral emojis + 10 multimodal with live 128-d vision embeddings) passes at **`max_cal_prob_diff = 4.442e-9`** (`tests/test_parity_py_vs_js.mjs` and `/judges`).

---

## 3. Metric-Learned 128-d Retrieval & Truthful Cover Ranking

A single Apache-2.0 **`mobilenetv3_small_100`** (`forward_features` 576-ch + unbiased `ReduceMean` GAP + ONNX-safe `AvgPool2d(4,3)`) exports with **FP32 depthwise convs + MatMul-only INT8 (`7.47 MB`)**. Across 200 real holdout photos, PyTorch-to-ONNX parity holds at **`min_emb_cos = 0.99973`** (`max_paw_diff = 0.381` pts), achieving Pawpularity RMSE `18.56` (`SRCC 0.3415`), 12-flag Mean AUC **`0.8412`**, and Species accuracy **`94.50%`**.

* **PCA-128 + InfoNCE Same-Pet Retrieval (Blind Holdout):** Naive 2-class training collapses visual embeddings (`16.17%` Recall@5), and random-init multi-attribute projection still loses ground against raw 576-d ImageNet (`55.17%`). Initializing our 128-d projection with train-fold **PCA-128** (`54.67%` zero-shot) and training with **Symmetric In-Batch InfoNCE contrastive loss** over **`6,536` strict train-fold real same-pet pairs (`PetID-1 <-> PetID-2`)**—checkpointed on `fold_1` and blindly evaluated on **`600` unseen `fold_0` pairs**—achieves **`43.33%` Recall@1 (`4.73x` over 2-class baseline)**, **`59.83%` Recall@5 (`+4.66 pp` above uncompressed 576-d ImageNet in 4.5x fewer dims)**, and **`0.5181` MRR**.
* **Truthful Multi-Photo Cover Ranking:** Rejecting circular synthetic-filter self-scoring, on **`5,000` held-out labeled Pawpularity `k=4` sets**, TwinPaw cuts Top-1 Regret from `22.51` (random) to **`13.64` (`-39.41%`)** with **`63.05%`** pairwise accuracy.

---

## 4. 3-Tier Real Natural-Photo Anti-Abuse & Interactive Fair Routing

1. **Layer 1 — 3-Tier Real-Photo OOD Blocking:** To eliminate synthetic-only OOD bias, we benchmark on strictly disjoint calibration/test splits across **real 320px natural non-pet photographs** (`imagenette2-320`, 9 non-pet classes, dog excluded; offline eval only), synthetic UI/receipts, and hard rescue photos with humans/cages/text (`n=66`). A **disjoint-calibrated 2-parameter Logistic fusion** (`logit(ImageNet pet prob) + DisMax z`) outperforms every single head:
   * **Real Natural Non-Pet Photos (`240` test):** **AUROC `0.9964` (`FPR@95%TPR = 1.25%`, `TPR@3%FPR = 98.75%`)** vs MSP `0.8053` and DisMax `0.8197`.
   * **Synthetic UI / Receipts (`240` test):** **AUROC `0.9900`** (`100.0%` caught at Cal operating point; live browser blocks receipt with `0 ms` UI freeze).
   * **Hard-ID Shelter Stress Test (`Human/Occlusion/Info == 1`):** Only **`7.58%` FPR** (`92.4%` real cluttered rescue photos accepted).
2. **Layer 2 — Stolen-Photo Near-Duplicate Detection:** Across `120` real crop (`15%`), JPEG (`Q=35`), flip, and brightness attacks, V3’s InfoNCE 128-d cosine + 64-bit dHash achieves **`100.0%` Recall@1%FPR (AUROC `1.0000`)** vs `75.0%` dHash alone.
3. **Layer 3 — Auditable Triage & Interactive 3-Mode Fair Routing:** Deterministic rules route asks `> 2.8x` clinical voucher tier, missing photos, or duplicates to human review. Across `2,000` unlocks over `600` holdout pets, static risk argmax collapses (`Gini = 0.9721`, `8.3%` unique pets funded), pure-static isolated `localStorage` yields `Gini = 0.8709` (`30.5%` funded), and **`dynamic_deficit_60s_edge_sync` cuts Gini to `0.6195` (`64.7%` unique pets funded, `44.4%` long-stay share vs `25.5%` greedy, beauty-bias Spearman `-0.254`)**—matching ideal instant global sync (`0.6252`). StudioHome includes a live toggle so judges experience all 3 routing policies on their own photo.

---

## 5. Production Engineering, DuitNow QR Economics & Compliance

* **Zero-Freeze Worker UX & Lean Static Footprint:** All ONNX sessions run in a Vite ES Module Worker (`onnxruntime-web@1.31.1`, static `/ort/` WASM SIMD, idle background warmup, `COOP/COEP` with `!` detachment and `CORP: cross-origin` on `/widget/*`). A build plugin deduplicates Vite’s unused `14.85 MB` WASM asset (shrinking `dist/` to `28.97 MB`, 33 files all `< 25 MiB`). Live Chromium E2E confirms **13/13 checks PASS**, **0 page errors, 0 HTTP 404s, 0 external CDN calls** (self-hosted SIL OFL 1.1 `@fontsource`), Safari/iOS-safe bilinear blur pyramid + `Float32Array` morphological die-cut sticker dilation (`0` `ctx.filter` calls), and `1280px` mobile OOM cap.
* **Malaysian DuitNow QR Unit Economics:** A shared `computeFundSplit()` aligns UI, receipts, and optional D1 validation. Defaulting to **DuitNow QR (`0.5%` MDR)** preserves **`RM 8.46` (`84.6%`) for verified shelter pools** and `RM 1.49` for PetFinder.my per `RM 10` pledge (`RM 0.05` gateway, `RM 0.00` AI). Per **1,000 MAU**, amortized static hosting is **`$0.12`** (`$0.00` AI):
  * **1% Stress Conversion:** `$25.00` gross -> **`$21.14` net to animals** (`0.48%` infra overhead; Cloud Vision LLM loses **`-$45.12`**).
  * **4.5% Base Conversion:** `$112.50` gross -> **`$95.15` net to animals** (`0.107%` infra overhead; `+$16.67` platform upkeep).
* **Compliance & Honest Limitations:** Code is **MIT**, docs **CC BY 4.0**, all dependencies carry commercial OSI/open-font licenses (no `CC BY-NC`/`GPL`/`AGPL`; notices in `THIRD_PARTY_NOTICES.txt`), zero raw PetFinder photos or CSVs exist in Git or `dist/` (Rule 4b), and zero live scraping occurs. Upstream `u2netp` and `MobileNetV3-Small` weights were author-pretrained on academic datasets (DUTS-TR / ImageNet-1k); `vision.worker.ts` accepts drop-in clean-room ONNX weights without code edits. The live demo runs pure static (`localStorage`) for uptime through April 2027, alongside optional hardened Cloudflare D1 (`functions/api/ledger.ts`, gated by `VITE_ENABLE_EDGE_LEDGER`).
