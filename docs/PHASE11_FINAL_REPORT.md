# RetinaGuard — Phase 11 Final Report: Model Improvement, Diagnostic External Validation & Candidate Freeze

**Completion Date:** 2026-12-22  
**Branch:** `phase-11/experiment-e3`  
**Regulatory / Clinical Disclaimer:** RetinaGuard is an **educational screening prototype** and is **NOT a clinically validated diagnostic system**. No clinical approval, regulatory clearance, or autonomous diagnostic claim is made anywhere in this project.

---

## 1. Objective & Methodology

Phase 11 evaluated whether controlled, leakage-free training improvements to RetinaGuard's `EfficientNet-B0` five-class ICDR Diabetic Retinopathy (DR) classifier could improve internal validation performance and domain-shift resilience without violating strict scientific boundaries:

- **Strict Data Isolation:** All training and checkpoint selection used **only** the frozen Phase 1 APTOS manifests (`manifests/splits/train_ids.csv`, `n = 2,618`; `manifests/splits/val_ids.csv`, `n = 518`; `leakage_verified = true`, `3,136` total images).
- **Protected Splits:** The APTOS held-out test split (`manifests/splits/test_ids.csv`, `n = 526`) was **never** accessed during Phase 11 training, tuning, or candidate selection. Neither IDRiD nor Messidor-2 was used for training, threshold tuning, or hyperparameter selection.
- **Pre-Established Selection Criterion:** Validation **Macro-F1** on APTOS `val_ids.csv` (`n = 518`), with Grade 0 (No DR) recall `≥ 0.90` as a safety gate.
- **Baseline Preservation:** The original production Baseline V1 checkpoint (`artifacts/selected_model/final_efficientnet_b0.pt`) remains untouched and archived as the permanent historical reference.

---

## 2. Experiment Designs

| Experiment | Controlled Change | Resolution | Loss / Class Weighting | Augmentation (Train-Only) |
|---|---|---|---|---|
| **Baseline V1** | Original Phase 3 reference | `224×224` | Linear inverse CE (`9.39×` ratio), `label_smoothing=0.0` | Flips, `±15°` rotation, brightness/contrast `0.10` |
| **E1** | Colour/illumination robustness + tempered weights + label smoothing | `224×224` | `inverse_sqrt` CE (`3.06×` ratio), `label_smoothing=0.05` | E1 ColorJitter (`0.20/0.20/0.15/0.03`), gamma `[0.80, 1.25]`, white-balance `[0.90, 1.10]` |
| **E2** | Ordinal-aware hybrid loss only (`λ = 1.0`) on top of E1 | `224×224` | E1 CE + `1.0 × w_y Σ_k p_k ((k - y)/4)^2` | Identical to E1 |
| **E3** | Higher input resolution only (`224 → 300`) on top of E1 | **`300×300`** | Identical to E1 (`ordinal_loss_weight = 0.0`) | Identical to E1 |

All experiments used `EfficientNet-B0`, `dropout = 0.30`, `ben_graham_clahe` preprocessing, `seed = 42`, `batch_size = 64` (E1–E3), AdamW (`lr = 3e-4`, `weight_decay = 1e-4`), cosine schedule (`min_lr = 1e-6`), AMP on NVIDIA Tesla T4 (`14.56 GB`), and `early_stopping_patience = 4` on validation `macro_f1`. Validation remained 100% deterministic and unaugmented.

---

## 3. Complete APTOS Validation Comparison (`val_ids.csv`, `n = 518`)

| Metric | Baseline V1 (Ep 9) | E1 (Ep 11) | E2 (Ep 12) | E3 (Ep 6) |
|---|---:|---:|---:|---:|
| **Macro-F1 (Selection Metric)** | 0.6984 | 0.7296 | 0.7169 | **0.7304** |
| Accuracy | 0.8282 | **0.8552** | 0.8456 | 0.8494 |
| Balanced Accuracy | 0.7299 | 0.7300 | 0.7131 | **0.7526** |
| Weighted-F1 | 0.8354 | **0.8554** | 0.8456 | 0.8514 |
| Quadratic Weighted Kappa (QWK) | 0.8755 | 0.8801 | 0.8825 | **0.8939** |
| Validation CE Loss | 0.8360 | 0.8235 | 0.8512 | **0.7395** |
| Mean Confidence | *(not logged)* | 0.8373 | 0.8464 | 0.7933 |
| ECE (10-bin) | *(not logged)* | 0.0452 | **0.0318** | 0.0720 |
| PDR `≥2-grade` under-calls (`n=45`) | *(not logged)* | **17** | **17** | 18 |
| All `≥2-grade` errors (`n=518`) | *(not logged)* | 31 | 33 | **28** |
| DR cases missed as No DR (`n=259`) | *(not logged)* | 3 | 4 | **0** |

### APTOS Validation Per-Class F1 (and Recall)
| Grade (Support) | Baseline V1 | E1 (`224`) | E2 (`224`+Ord) | E3 (`300`) |
|---|---|---|---|---|
| **0: No DR (259)** | 0.9805 (0.9691) | 0.9845 (0.9807) | 0.9865 (0.9884) | **0.9903** (0.9807) |
| **1: Mild (47)** | 0.6606 (0.7660) | **0.6729** (0.7660) | 0.6346 (0.7021) | **0.6729** (0.7660) |
| **2: Moderate (140)** | 0.7826 (0.7071) | **0.8201** (0.8143) | 0.7899 (0.7786) | 0.7897 (0.7643) |
| **3: Severe (27)** | 0.5484 (0.6296) | 0.6122 (0.5556) | 0.5957 (0.5185) | **0.6452** (**0.7407**) |
| **4: PDR (45)** | 0.5200 (0.5778) | 0.5581 (0.5333) | **0.5778** (**0.5778**) | 0.5542 (0.5111) |

---

## 4. Frozen Diagnostic External Validation: IDRiD Clean Test (`n = 102`)

Evaluated strictly frozen (zero training/threshold/preprocessing tuning) on the audited clean IDRiD Testing Set (`idrid_testing_clean_102.csv`, `n = 102`; class supports `{0: 34, 1: 5, 2: 32, 3: 18, 4: 13}`, excluding the 1 verified cross-split conflicting duplicate `IDRiD_064`).

> **Important Methodological Framing:** Because earlier IDRiD error patterns motivated the E1 augmentation/weighting hypothesis, this evaluation is **diagnostic external validation**, **NOT blind independent confirmation**.

| Metric (IDRiD Clean Test, `n = 102`) | Baseline V1 (`224`) | E1 (`224`) | E3 (`300`) |
|---|---:|---:|---:|
| Accuracy | 0.3824 | 0.4314 | **0.4706** |
| Balanced Accuracy | 0.4238 | 0.4280 | **0.5118** |
| Macro-F1 | 0.3566 | 0.3743 | **0.4454** |
| Weighted-F1 | 0.3777 | 0.4275 | **0.4965** |
| QWK | 0.6027 | 0.6459 | **0.6821** |
| Mean Confidence | 0.7717 | 0.7259 | 0.6791 |
| ECE (10-bin) | 0.3894 | 0.2945 | **0.2135** |
| Severe DR Recall / F1 (`n = 18`) | 0.5000 / 0.5294 | 0.1111 / 0.1818 | **0.6111 / 0.6111** |
| PDR Recall / F1 (`n = 13`) | 0.3077 / 0.3636 | **0.3846 / 0.5000** | 0.2308 / 0.3750 |
| PDR `≥2-grade` under-calls (`n = 13`) | **5** | 6 | 7 |
| All `≥2-grade` errors (`n = 102`) | 20 | **15** | **15** |

**Key External Failure Cases:** Even with E3's substantial gains over Baseline V1 (`+0.0888` Macro-F1, `-0.1759` ECE), a large domain-shift gap remains: `23/34` healthy IDRiD retinas are still over-called as Mild/Moderate (`No DR` recall `0.3235`), and `7/13` Proliferative DR cases are under-called as Moderate (`PDR` recall `0.2308`).

---

## 5. Final Candidate Decision & Rationale

- **Primary Experimental Candidate:** **E3 (`300×300`, Epoch 6)**
- **Backup Candidate:** **E1 (`224×224`, Epoch 11)**
- **Not Selected (Artifacts Preserved):** **E2 (`224×224` + Ordinal Loss, Epoch 12)**
- **Permanent Historical Reference:** **Baseline V1 (`224×224`, Epoch 9)**

**Rationale:**
1. Under the pre-established APTOS validation **Macro-F1** criterion, **E3 (`0.7304`)** ranks first, ahead of **E1 (`0.7296`)**, **E2 (`0.7169`)**, and **Baseline V1 (`0.6984`)**.
2. **Honest caveat on margin:** E3's Macro-F1 advantage over E1 on APTOS validation is **very small (`+0.0008`)** and is **not claimed to be statistically significant** on `n = 518`.
3. Supporting APTOS validation evidence favors E3 on Balanced Accuracy (`0.7526` vs. `0.7300`), QWK (`0.8939` vs. `0.8801`), Severe DR recall (`0.7407` vs. `0.5556`), zero missed DR cases (`0/259`), and fewest `≥2-grade` errors (`28` vs. `31`), while E1 remains the stronger backup on calibration (`ECE = 0.0452` vs. `0.0720`), Accuracy (`0.8552` vs. `0.8494`), and proven 512 MiB Render container memory margin.
4. Diagnostic IDRiD results (`n = 102`) are consistent with this ranking (E3 led on every aggregate metric and recovered external Severe DR recall from E1's `0.1111` to `0.6111`), without being used for hyperparameter tuning.

---

## 6. Frozen Checkpoint Hashes & Reproducibility

| Role | Checkpoint | Verified SHA-256 |
|---|---|---|
| **Permanent Reference** | `Baseline V1` (`artifacts/selected_model/final_efficientnet_b0.pt`) | `38C747096AE1155287989DFD99795823E4B2EE5691CAC3C75058EA253C5FFAE6` |
| **Backup Candidate** | `E1` (`MyDrive/RetinaGuard/Phase11/E1/best_checkpoint.pt`) | `CAC69180C04740BCCEFAC3DD2735ADAA5A34D58D6943137458CB873EA1E4C5B9` |
| **Primary Candidate** | `E3` (`MyDrive/RetinaGuard/Phase11/E3/best_checkpoint.pt`) | `2A4CE9DF8A5F9092F5AB77BA1082207654EB434D084A14C1CD0593727DBF1E62` |

All checkpoints remain stored outside Git (local/Google Drive/private storage only).

---

## 7. Known Limitations, Unresolved Risks & Messidor-2 Status

1. **Messidor-2 Independent External Validation — Pending:** Official Messidor-2 image access and licensing (`adcis.net` + adjudicated labels) have not been completed. No Messidor-2 results are claimed or invented; true blind external validation remains pending until official access is obtained.
2. **Proliferative DR Under-Calling:** Across APTOS validation (`18/45` `≥2-grade` under-calls for E3) and IDRiD (`7/13`), Proliferative DR recall remains the primary clinical-risk bottleneck.
3. **Cross-Camera Domain Shift:** Kowa-camera fundus images (IDRiD) still exhibit substantial `No DR → Mild/Moderate` over-calling (`No DR` recall `0.3235` for E3).
4. **E3 Calibration & Render 512 MiB Budget:** E3's APTOS validation ECE (`0.0720`, under-confident at Epoch 6) is higher than E1's (`0.0452`), and E3 (`300×300`) has not yet been benchmarked in the strict 512 MiB Render Linux Docker container.
5. **No Production Promotion:** Baseline V1 remains the deployed production model; **no model has been promoted or deployed** as part of Phase 11 closure.
