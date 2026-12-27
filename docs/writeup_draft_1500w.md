# TwinPaw Studio: Zero-Server-Cost Browser AI Pet Keepsakes and Fair Rescue-Twin Micro-Fundraising

**Links:** Live Demo (`https://twinpaw-studio.pages.dev/`) · [GitHub Repo (MIT)](https://github.com/SunLight87/twinpaw-studio) · [Public Kaggle Notebook](https://www.kaggle.com/code/teklubroderick/twinpaw-studio-end-to-end-ml-browser-onnx) · License: MIT (Code), CC BY 4.0 (Docs)

---

## 1. Problem, Product Loop & Sustainable Viability

Small shelters and independent rescuers on PetFinder.my face two compounding bottlenecks: **donor fatigue** (passive “Donate Now” buttons convert poorly) and **unit-economics collapse** (cloud Vision/LLM APIs cost more than small gifts raise, while physical merchandise creates inventory and shipping risk). Yet pet owners photograph their own cats and dogs daily and gladly pay small amounts for polished digital keepsakes.

**TwinPaw Studio** converts that consumer habit into a **100% digital, zero-AI-server-cost fundraising flywheel**:
1. **Browser Keepsake Studio (C-End):** Any cat or dog owner uploads a photo. Inside a dedicated browser Web Worker (`$0.00` cloud compute; photos never leave the device), TwinPaw scores photo quality, frames an editorial keepsake cover, and pairs the pet with an overlooked, visually similar **Rescue Twin** waiting in Malaysia.
2. **Low-Friction Micro-Funding:** Users unlock a watermark-free 3-pack (Editorial Keepsake Cover, on-demand transparent PNG Chat Sticker, and Rescue Twin Impact Card) via a clearly labeled **simulated RM 10 (~$2.50) sandbox pledge**. Funds map to concrete care milestones (3 days of meals or a spay/neuter voucher share) routed solely to **KYC-verified partner shelter pools and direct clinic vet vouchers**.
3. **Free Rescuer Workbench & 1-Line Widget (B-End):** The same browser models help PetFinder.my’s 28,000+ rescuers rank multi-photo candidate covers locally, review calibrated wait-risk diagnostics, and triage risky fundraising asks. Any listing can embed our **2.76 KB (`1.34 KB` gzip) XSS-safe Shadow DOM widget** in one `<script>` tag (`#/?twin=<petId>`) without live scraping.

---

## 2. Primary-Source Data Forensics & Leak-Free Adoption Modeling

All modeling uses only the two official Kaggle starter datasets—**Adoption Prediction** (`14,993` profiles, `5,595` rescuers, `27.99%` long-stay `AdoptionSpeed == 4`) and **Pawpularity** (`9,912` photos, 12 composition flags)—with **zero paid Google Vision/NL JSON features**, so every feature computes free on arbitrary fresh user inputs.

Primary-source auditing exposed four dataset realities that shaped our pipeline:
* **Rescuer clustering dominates:** `67.82%` of outcome variance lies between rescuers; naive random 5-fold CV overlaps `4,698` rescuers across folds, inflating AUC by **`+0.0273`**.
* **Hidden schema traps:** `Color1 < Color2 < Color3` is `100%` ascending ID-sorted (a set, not dominant-to-tertiary coat order), and `1,510` purebred listings duplicate `Breed1 == Breed2`. We encode coat as an **order-invariant 7-bit multi-label vector** and fix purebred/mixed flags.
* **Multi-photo & aspect-ratio reality:** `77.22%` of Adoption listings have `>= 2` photos (making multi-photo cover ranking high-leverage), while `86.0%` of Pawpularity photos are non-square (aspect ratio `> 1.2`), motivating aspect-preserving **Letterbox + 4-D geometry features**.

We enforce strict **5-fold `StratifiedGroupKFold(RescuerID)`** (0 rescuer overlap) with **Nested Group-OOF** TF-IDF Ridge text scores and smoothed target encodings in both CV and the final exported browser model, verified by a **Permutation Null Check (`AUC = 0.4883`)**:

| Model Stage (5-Fold RescuerID GroupKFold) | GroupKFold AUC | Brier | ECE | Naive Random AUC |
| :--- | :---: | :---: | :---: | :---: |
| `M0_DummyPrior` | 0.4695 | 0.2018 | 0.0006 | 0.4998 |
| `M1_LogisticLinear` | 0.7427 | 0.1710 | 0.0079 | 0.7522 |
| `M2_LightGBM_Tabular` | 0.7524 | 0.1685 | 0.0074 | 0.7796 |
| **`M3_CompactBrowser_120Trees_GroupOOF` (Deployed JS)** | **0.7543** | **0.1680** | **0.0131** | 0.7816 |
| **`M4_Multimodal_Tab_Text_Vision` (+Open Vision)** | **0.7619** | **0.1656** | **0.0114** | — |

The pure-JS `M3` model is **`125.2 KB` raw (`29.7 KB` transfer)** and natively calibrated (`ECE = 0.0131`; Dogs `0.7583` AUC, Cats `0.7472`, Seniors `0.7627`, Zero-Photo `62.46%` long-stay). Top gains are `age_months` (`19.88%`), `breed_te` (`15.76%`), leak-free `text_ridge_score` (`8.47%`), `photo_amt` (`7.54%`), and `sterilized_no` (`7.22%`). End-to-end **raw-input Python-to-JavaScript parity** across 20 golden fixtures (including astral Unicode emojis) passes at **`max_cal_prob_diff = 4.838e-9`** (`tests/test_parity_py_vs_js.mjs` and `/judges`).

---

## 3. Single-Backbone Browser Vision, Non-Circular Retrieval & Cover Ranking

We train one Apache-2.0 **`mobilenetv3_small_100`** (`forward_features` 576-ch + unbiased `ReduceMean` GAP + ONNX-safe `AvgPool2d(4,3)`) exported with **FP32 depthwise convs + MatMul-only INT8 (`7.48 MB`)**. Across 200 real holdout photos, PyTorch-to-ONNX parity holds at **`min_emb_cos = 0.99986`** and `max_paw_diff = 0.388` pts.

* **Multi-Task Diagnostics:** Pawpularity RMSE `18.63` (ONNX `18.68`, SRCC `0.3289`), 12-flag Mean AUC **`0.8380`**, Species accuracy **`94.43%`**.
* **Anti-Collapse 128-d Rescue Twin Retrieval:** Naive 2-class species training collapses embeddings. Decoupling a frozen ImageNet residual projection supervised by order-invariant color, fur length, and maturity size—evaluated on **non-circular cross-photo same-pet retrieval (`600` holdout `PetID-2 -> PetID-1` pairs)**—lifts **Recall@1 from `8.83%` to `16.17%` (`1.83x`)** and **Recall@5 from `14.33%` to `30.33%` (`2.12x`, MRR `0.2463`)**. *Honest ceiling:* raw 576-d ImageNet features reach `55.17%` Recall@5, giving a clear upgrade path when catalog budgets exceed `170.6 KB`.
* **Truthful Multi-Photo Cover Ranking:** Rejecting circular synthetic-filter self-scoring, we evaluate B-end cover selection on **`5,000` held-out labeled Pawpularity `k=4` sets**: TwinPaw cuts Top-1 Regret from `22.51` (random) to **`13.75` (`-38.91%`)** with **`62.47%`** pairwise accuracy.

---

## 4. Quantitative Anti-Abuse & 3-Mode Fair Rescue-Twin Routing

1. **Layer 1 — Local Non-Pet OOD Gate:** On strictly disjoint calibration/test splits (`240` held-out pets vs `240` OOD images), a frozen **ImageNet-1K Dog/Cat probability head** paired with DisMax lifts OOD AUROC from MSP `0.7055` and DisMax `0.8631` to **`0.9886` (`FPR@95%TPR = 2.92%`, `TPR@3%FPR = 97.08%`)** (fused `0.9722`). In live Chromium, an uploaded receipt is blocked locally in **`51 ms`** (`2.0% < 10%`) with zero server traffic.
2. **Layer 2 — Near-Duplicate Photo Reuse:** Across `120` crop (`15%`), JPEG (`Q=40`), flip, and brightness attacks, combining pure-JS 64-bit dHash (`75.8%`) with 128-d cosine (`98.3%`, AUROC `0.9994`) achieves **`97.5%` Recall@1%FPR (AUROC `0.9985`)**, persisted across uploads and catalog hashes.
3. **Layer 3 — Campaign & Checkout Guardrails:** Auditable triage rules route asks `> 2.8x` voucher tier, missing photos, or duplicate hashes to human review; checkout enforces `1.2 s` timing/honeypot checks locally and server-verified Cloudflare Turnstile in optional D1 deployments.

**Breaking the Matthew Effect:** Across `2,000` simulated unlocks over `600` holdout pets, greedy similarity underfunds long-stay pets (`25.9%`), while static risk-argmax collapses (`Gini = 0.9861`, `4.3%` pets funded). We report both pure-static and edge-synced modes honestly:

| Routing Policy (`2,000` Unlocks × `600` Pets) | Gini (↓) | Top-10% Share | Unique Funded | Long-Stay Share | Visual Sim |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `greedy_similarity` | 0.4546 | 29.1% | 87.3% | 25.9% | 96.5% |
| `static_risk_argmax` (collapse) | 0.9861 | 100.0% | 4.3% | 39.5% | 85.5% |
| `isolated_browser_plackett_luce` (`localStorage`) | 0.8472 | 71.7% | 36.2% | **54.4%** | 92.3% |
| **`dynamic_deficit_60s_edge_sync` (Recommended)** | **0.5729** | **33.0%** | **67.2%** | **41.3%** | **92.4%** |
| `dynamic_deficit_instant_global` (ideal bound) | 0.5683 | 32.6% | 69.0% | 40.4% | 92.4% |

A 60-second edge-cached exposure count tracks ideal global sync within `0.0046` Gini while boosting long-stay funding by **`+15.4 pp`** over greedy matching.

---

## 5. Production Engineering, Unit Economics & Open-Source Compliance

* **Zero-Freeze Worker UX & Safari/Mobile Safety:** All ONNX sessions run in a Vite ES Module Worker (`onnxruntime-web@1.31.1`, static `/ort/` WASM SIMD, `COOP/COEP` with `!` detachment and `CORP: cross-origin` on `/widget/*`). Live Chromium verification confirms **`97.4 ms` `domContentLoaded`**, **zero external CDN requests** (self-hosted SIL OFL 1.1 `@fontsource`), **`51–94 ms` worker inference (`0 ms` UI freeze)**, Safari/iOS-safe bilinear blur pyramid (`0` `ctx.filter` calls), `1280px` mobile OOM cap, and on-demand lazy Apache-2.0 `u2netp.onnx` (`4.36 MiB`, `1.14 s` sticker cut). Every `dist/` file stays far below Cloudflare Pages’ `25 MiB` cap.
* **Malaysian DuitNow QR Unit Economics:** A shared `computeFundSplit()` aligns UI, receipts, and server validation. Defaulting to **DuitNow QR (`0.5%` MDR)** preserves **`RM 8.46` (`84.6%`) for shelter pools** and `RM 1.49` for PetFinder.my per `RM 10` pledge (`RM 0.05` gateway, `RM 0.00` AI)—versus `10.0%` loss on RM 1 flat FPX. Per **1,000 MAU**, amortized static hosting is **`$0.12`** (`$0.00` AI):
  * **1% Stress Conversion:** `$25.00` gross -> **`$21.14` net to animals** (`0.48%` infra overhead; Cloud LLM loses **`-$45.12`**).
  * **4.5% Base Conversion:** `$112.50` gross -> **`$95.15` net to animals** (`0.107%` infra overhead; `+$16.67` platform upkeep).
* **Compliance & Limitations:** Code is **MIT**, docs **CC BY 4.0**, using strictly commercial OSI/open-font licenses (no `CC BY-NC`, `GPL`, `AGPL`; full notices in `THIRD_PARTY_NOTICES.txt`). Zero raw PetFinder photos or CSVs exist in Git or `dist/` (Rule 4b), and zero live scraping occurs. Upstream `u2netp` and `MobileNetV3-Small` weights were author-pretrained on DUTS-TR / ImageNet-1k, so `vision.worker.ts` allows drop-in clean-room ONNX swaps without code edits. The live demo runs pure static (`localStorage`) for uptime through April 2027, alongside an optional hardened Cloudflare D1 function (`functions/api/ledger.ts`).
