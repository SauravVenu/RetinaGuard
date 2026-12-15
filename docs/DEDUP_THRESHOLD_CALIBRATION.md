# Near-Duplicate Threshold Calibration & Clustering Rationale

This document records the empirical evaluation behind the default two-stage near-duplicate detection thresholds in `configs/splits.yaml` and `ml/preprocessing/dedup.py`.

> **Validation Scope Notice:** The benchmark measurements below were executed locally on **synthetic retinal fundus perturbations** (`425` pairs) and remain strictly separated from real-dataset metrics. The recovered real APTOS 2019 (3,662 labelled images) Stage-2 threshold sensitivity table (`0.85/0.75` through `0.95/0.85`) and duplicate-group diagnostics (`133` multi-image groups / `274` images, max size `4`, `0` blocked chains, `37` label-conflict groups) are recorded in [`docs/PHASE1_RECOVERED_EVIDENCE_REPORT.md`](PHASE1_RECOVERED_EVIDENCE_REPORT.md); the 3 visual-inspection PNGs and ID-only manifest files remain listed there as outstanding runtime deliverables.

---

## 1. Why Naive Raw-Image dHash + Union-Find Fails on Retinal Fundus Images

1. **Black Camera Borders Dominate 9×8 dHash:** Resizing an uncropped circular fundus disc on a black background to `9×8` grayscale reduces the image mainly to the circular border-to-disc brightness gradient. Distinct patients photographed on the same fundus camera collide within Hamming distance `0–4`.
2. **Unbounded Single-Linkage Transitive Chaining:** Merging pairs via raw Union-Find (`A~B`, `B~C`, `C~D`, …) chains loosely similar images across intermediate hops into false-positive mega-clusters spanning unrelated eyes and all five DR grades, producing artificial label-conflict groups and distorting split stratification.

---

## 2. Two-Stage Pipeline & Bounded-Diameter Clustering

- **Exact duplicates:** Raw-byte **SHA-256** matches are always grouped into immutable core clusters.
- **Border cropping:** `crop_black_borders()` removes outer black camera margins before creating a `64×64` CLAHE-normalized cropped interior thumbnail and eroded fundus mask.
- **Stage 1 (Candidate Recall):** 64-bit 2D DCT **pHash** AND 64-bit **dHash** computed on the masked, border-cropped interior (`max_phash_distance = 12`, `max_dhash_distance = 12`).
- **Stage 2 (Visual Verification):** Masked **Pearson NCC** and masked **SSIM** (`7×7` Gaussian window, Wang et al. 2004) over the joint retinal interior mask (`min_ncc = 0.88`, `min_ssim = 0.80`).
- **Bounded-Diameter Complete-Linkage Clustering:** Verified edges are merged in descending visual similarity order only if **every cross-pair** between the two clusters satisfies `pHash_dist <= 14`, `dHash_dist <= 14`, `NCC >= 0.85`, `SSIM >= 0.75`, and `combined_size <= 20`. Rejected bridge edges are logged in `blocked_chaining_edge_count`.

---

## 3. Synthetic Calibration Benchmark Results

Evaluated locally via `ml/preprocessing/dedup.py` on **125 positive near-duplicate pairs** (25 distinct synthetic fundus eyes × 5 realistic perturbations: JPEG q=45, +18% brightness/contrast shift, Gaussian blur `5×5`, 35px off-center black-border shift + resize to `320×220`, and darkened JPEG q=70) vs **300 negative pairs** (all pairs among the 25 distinct eyes photographed on the **exact same circular camera geometry and FOV**):

### Score Distributions

| Feature / Metric | Positive Pairs (True Near-Duplicates, n=125) | Negative Pairs (Distinct Eyes, Same FOV, n=300) |
| --- | --- | --- |
| Cropped 64-bit pHash distance | 95th pct: `10.0` (max `12`) | min: `6`, 5th pct: `12.0` |
| Cropped 64-bit dHash distance | 95th pct: `7.8` (max `13`) | min: `5`, 5th pct: `9.0` |
| Masked Pearson NCC | min: `0.778`, 5th pct: `0.910`, median: `0.982` | max: `0.407`, 95th pct: `0.246` |
| Masked SSIM | min: `0.846`, 5th pct: `0.914`, median: `0.979` | max: `0.636`, 95th pct: `0.583` |

### Selected Grid Evaluation (`max_phash_distance = 12`, `max_dhash_distance = 12`)

| `min_ncc` | `min_ssim` | TP | FP | TN | FN | Precision | Recall | F1 | FPR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `0.80` | `0.80` | 123 | 0 | 300 | 2 | `1.0000` | `0.9840` | `0.9919` | `0.0000` |
| `0.85` | `0.80` | 120 | 0 | 300 | 5 | `1.0000` | `0.9600` | `0.9796` | `0.0000` |
| **`0.88`** | **`0.80`** *(selected default)* | **119** | **0** | **300** | **6** | **`1.0000`** | **`0.9520`** | **`0.9754`** | **`0.0000`** |
| `0.90` | `0.80` | 118 | 0 | 300 | 7 | `1.0000` | `0.9440` | `0.9712` | `0.0000` |
| `0.92` | `0.80` | 109 | 0 | 300 | 16 | `1.0000` | `0.8720` | `0.9316` | `0.0000` |

### Selection Rationale

- Even after border cropping, Stage-1 hashes alone overlap on hard same-FOV negatives (`NEG pHash min = 6`, `NEG dHash min = 5`), confirming Stage-2 visual verification is essential.
- Widening Stage-1 recall to `max_phash_distance = 12, max_dhash_distance = 12` and setting Stage-2 to `min_ncc = 0.88, min_ssim = 0.80` achieves `95.2%` recall and `0` false positives (`F1 = 0.9754`) before recall drops sharply at `min_ncc = 0.92` (`87.2%`), while retaining a wide safety margin above negative pairs (`max NCC = 0.407`, `max SSIM = 0.636`) to guard against higher baseline smoothness in real normal fundus photos.
- In Google Colab, `notebooks/02_aptos_splits_and_preprocessing.ipynb` runs an automatic sensitivity table across `(0.85, 0.75)` through `(0.95, 0.85)` on real APTOS candidates and plots the largest and label-conflicting groups for direct visual verification before finalizing splits.
