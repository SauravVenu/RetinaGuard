# RetinaGuard — Research & Technical Documentation

> **Clinical Safety Notice:** RetinaGuard is an educational and research screening prototype. It is **not** a clinically validated diagnostic system and must not be used for clinical diagnosis, triage, or patient management.

---

## 1. Project Overview & Problem Statement

Diabetic Retinopathy (DR) is a leading cause of preventable visual impairment globally. Automated five-class severity grading on retinal fundus photographs (ICDR grades `0–4`: No DR, Mild, Moderate, Severe, Proliferative DR) frequently suffers from three real-world research failures:
1. **Data leakage** caused by near-duplicate fundus images crossing train/validation/test splits.
2. **Misleading headline accuracy** on imbalanced datasets where Grade 0 dominates while sight-threatening Grades 3–4 are underrepresented.
3. **Unverified domain generalization** when models trained on one clinic cohort fail on unseen cameras and patient populations.

## 2. Research Objectives

- Build a reproducible, leakage-resistant five-class DR screening prototype using **EfficientNet-B0** within a 10-day timeline on free Google Colab GPU resources.
- Prioritize honest per-class evaluation (`macro_f1`, `balanced_accuracy`, `QWK`, per-class precision/recall/F1, confusion matrices) and independent external validation over inflated internal accuracy. *(An internal accuracy of 98%+ is treated strictly as an aspirational stretch goal, never a target to game via data manipulation.)*
- Pair predictions with non-blocking OpenCV quality warnings, confidence/entropy uncertainty alerts, and Grad-CAM visual explanations inside a clean FastAPI + Next.js web application.

## 3. Dataset Descriptions & Compatibility

| Dataset | Role | Scale & Label Mapping | Known Characteristics & Caveats |
| --- | --- | --- | --- |
| **APTOS 2019 Blindness Detection** | Primary development (train, val, internal test) | Labelled `train.csv` (ICDR `0–4`); competition `test.csv` has **no public labels** and is excluded from supervised evaluation | Multi-camera Aravind clinic images with heterogeneous resolutions and class imbalance. **No patient identifiers exist** — splits are duplicate-group-aware, not patient-level. |
| **IDRiD** | Independent external validation | `Retinopathy grade` (`0–4`) maps 1:1 to ICDR `0–4` (macular edema grades ignored) | Uniform Kowa VX-10 alpha `4288×2848` fundus photographs; distinct camera optics and color profile relative to APTOS. |
| **Messidor-2** | Independent external validation | Adjudicated ICDR grades (`0–4`) map 1:1; rows marked `adjudicated_gradable == 0` are excluded and logged | Topcon TRC NW6 45° non-mydriatic French cohort; distinct demographics, FOV framing, and grading adjudication protocol. |

External datasets (`IDRiD`, `Messidor-2`) are enforced independent of APTOS training, threshold tuning, and checkpoint selection (`ml/evaluation/external.py`), with automatic ID/SHA-256 overlap checking against internal manifests.

## 4. Dataset Preparation, Preprocessing & Duplicate-Aware Splitting

- **Colab Dataset Recovery (`ml/preprocessing/colab_data.py`):** Checks for an existing valid APTOS archive/folder first; downloads via Colab Secret `KAGGLE_API_TOKEN` only when missing, without printing secrets or requiring Google Drive mounting (`MOUNT_GOOGLE_DRIVE = False`).
- **Shared Deterministic Preprocessing (`ml/preprocessing/fundus.py`, `configs/preprocessing.yaml`):**
  1. Validates RGB array and safety pixel cap (`max_input_pixels = 40,000,000`).
  2. Crops outer black camera borders (`crop_black_borders`) and pads to a centered square to preserve circular retinal geometry.
  3. Resizes to `224×224` (`cv2.INTER_AREA` / `INTER_LINEAR`).
  4. Applies LAB L-channel CLAHE + Ben Graham local Gaussian contrast normalization (`4I - 4G(I) + 128`) masked cleanly to the retinal interior.
- **Non-Blocking Image Quality Heuristics (`ml/preprocessing/quality.py`):** Evaluates Laplacian blur variance inside the retinal mask, mean brightness, dark/bright pixel clipping ratios, and circular fundus FOV coverage/circularity. Emits structured warnings while always keeping `allow_grading = True`.
- **Two-Stage Verified Deduplication & Bounded Clustering (`ml/preprocessing/dedup.py`, `ml/preprocessing/splits.py`):**
  - Preserves exact byte duplicates via **SHA-256**.
  - Crops black camera borders before computing **64-bit 2D DCT pHash** and **64-bit dHash** (`max_phash_distance = 12`, `max_dhash_distance = 12`).
  - Verifies Stage-1 candidates in Stage 2 using **masked Pearson NCC** (`>= 0.88`) and **masked SSIM** (`>= 0.80`) on `64×64` CLAHE-normalized cropped interiors (calibrated in `docs/DEDUP_THRESHOLD_CALIBRATION.md`).
  - Uses **bounded-diameter complete-linkage clustering** (`max_cluster_phash_diameter = 14`, `max_cluster_dhash_diameter = 14`, `min_cluster_ncc = 0.85`, `min_cluster_ssim = 0.75`, `max_cluster_size = 20`) to block unbounded single-linkage transitive mega-chains.
  - Enforces hard row accounting reconciliation (`reconcile_dataset_accounting`) and zero cross-split leakage (`assert_no_split_leakage`).
  - Computes balanced inverse-frequency class weights and RGB channel statistics strictly on the `train` split only.

## 5. Model Architecture & Training Configuration

- **Architecture (`ml/training/model.py`):** Pretrained `torchvision.models.efficientnet_b0` (`IMAGENET1K_V1`) with classifier head replaced by `Dropout(0.30) -> Linear(1280, 5)` mapping outputs `0..4` to ICDR grades.
- **Transforms (`ml/training/transforms.py`):** Training applies shared OpenCV preprocessing plus conservative label-preserving augmentations (horizontal/vertical flips `p=0.5`, `±15°` rotation, mild brightness/contrast jitter `0.10`) and normalization; validation/test/inference are strictly deterministic.
- **Training & Optimization (`ml/training/trainer.py`, `configs/model_training.yaml`):**
  - Optimizer: `AdamW` (`lr = 3e-4`, `weight_decay = 1e-4`), CosineAnnealingLR (`min_lr = 1e-6`), gradient clipping (`1.0`).
  - Imbalance strategy: train-only balanced inverse-frequency weights in `CrossEntropyLoss` (single clean strategy, avoiding stacked aggressive balancing).
  - Acceleration & resilience: CUDA mixed precision (`AMP`), early stopping (`patience = 4`), best checkpoint selection strictly on validation `macro_f1` (never accuracy alone), and epoch-level resumable `last_checkpoint.pt` for Colab disconnect recovery.

## 6. Evaluation Methodology & Current Experimental Status

- **Metrics (`ml/evaluation/metrics.py`):** Accuracy, balanced accuracy, macro F1, weighted F1, Quadratic Weighted Kappa (QWK), per-class precision/recall/F1, annotated `5×5` confusion matrices, and top high-confidence failure-case exports.
- **Actual Measured Status (Honest Reporting):**
  - **Implemented & locally verified on synthetic datasets/archives:** Phase 1 audit/dedup/splits/preprocessing/quality, Phase 2 EfficientNet-B0 forward pass & ZIP DataLoaders, Phase 3 training & checkpoint resume, Phase 4 internal & external (IDRiD/Messidor-2) evaluation adapters, Phase 5 Grad-CAM overlay synthesis, Phase 6 model selection & freezing, Phase 7–8 FastAPI integration & Next.js frontend build.
  - **Pending Google Colab GPU execution (real clinical dataset results not yet measured):**
    - Real 3,662-image APTOS 2019 split generation (`notebooks/02_aptos_splits_and_preprocessing.ipynb`).
    - Real APTOS GPU training, validation, internal held-out test metrics, and Grad-CAM visual galleries (`notebooks/03_train_evaluate_gradcam.ipynb`).
    - Independent external evaluation on IDRiD and Messidor-2 (subject to dataset file availability in Colab).
  - *No real APTOS, IDRiD, or Messidor-2 accuracy/F1/QWK figures are fabricated or reported prior to actual Colab execution.*

## 7. Explainable AI (Grad-CAM) & Uncertainty Flagging

- **Target Layer (`ml/explainability/gradcam.py`):** `backbone.features[-1]` of `EfficientNet-B0` (final `1280 × 7 × 7` spatial feature map prior to global average pooling).
- **Method:** Global-average-pooled class-logit gradients weight activations, passed through ReLU, normalized to `[0, 1]`, upsampled to `224×224`, and blended onto the preprocessed fundus image via `cv2.COLORMAP_JET`. Hooks detach cleanly on every call via context management.
- **Uncertainty Flagging (`ml/inference/predictor.py`):** Flags predictions as uncertain when top-class confidence `< 0.60` or predictive Shannon entropy `> 1.05` (out of `ln(5) ≈ 1.61`).
- **What Grad-CAM Can and Cannot Show:** Grad-CAM visualizes coarse image regions that strongly increased the predicted class logit, aiding model error analysis (e.g., spotting border/glare shortcuts). It does **not** prove clinical lesion segmentation, causal pathology, or diagnostic safety.

## 8. Application Architecture, Workflow & Local Demo Setup

- **Backend (`backend/main.py`, `backend/schemas.py`):** FastAPI service loading the frozen EfficientNet-B0 checkpoint once during lifespan startup, exposing `GET /health` and `POST /predict` (strict MIME/size/decode validation, shared preprocessing, quality warnings, 5-class probabilities, uncertainty flags, base64 Grad-CAM overlay, and educational disclaimer).
- **Frontend (`frontend/src/app/page.tsx`):** Next.js + TypeScript single-image screening interface with live API status pill, prominent disclaimer banner, image upload/preview, view switcher (`Original | Preprocessed 224x224 | Grad-CAM Overlay`), predicted grade badge, uncertainty & non-blocking quality warnings, and five-class probability bars.
- **Reproducible Local Demo Startup:**
  1. Place the Colab-exported checkpoint at `artifacts/selected_model/final_efficientnet_b0.pt` (or set `RETINAGUARD_ALLOW_DEMO_FALLBACK=true` in `.env` strictly for untrained UI smoke testing).
  2. Start FastAPI: `.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000`
  3. Start Next.js: `cd frontend && npm.cmd run dev` and open `http://localhost:3000`.

## 9. Limitations & Future Improvements

- **No patient IDs in APTOS 2019:** Duplicate-group-aware splits prevent exact and visually verified near-duplicate leakage, but cannot guarantee that left/right eyes or longitudinal visits of the same patient are separated.
- **Class imbalance on severe grades:** Grades 3 (Severe) and 4 (Proliferative DR) have limited support in APTOS, yielding higher evaluation variance.
- **External dataset access & domain shift:** Real IDRiD and Messidor-2 generalization remains to be measured in Colab once datasets are attached; camera/cohort shifts are expected to reduce external metrics relative to internal APTOS test performance.
- **Future improvements:** Temperature scaling for probability calibration, optional EfficientNet-B2 / ordinal regression ablations after baseline evaluation, and persistent cloud artifact storage if moving beyond local demo.

## 10. References

1. Tan, M., & Le, Q. V. (2019). *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks.* ICML 2019.
2. Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.* ICCV 2017.
3. Wang, Z., Bovik, A. C., Sheikh, H. R., & Simoncelli, E. P. (2004). *Image Quality Assessment: From Error Visibility to Structural Similarity.* IEEE Transactions on Image Processing, 13(4), 600–612.
4. Asia Pacific Tele-Ophthalmology Society (APTOS) 2019 Blindness Detection Dataset (Kaggle).
5. Porwal, P., et al. (2018). *Indian Diabetic Retinopathy Image Dataset (IDRiD).* IEEE DataPort.
6. Decencière, E., et al. (2014). *Feedback on a Publicly Distributed Image Database: The Messidor Database.* Image Analysis & Stereology, 33(3), 231–234.
