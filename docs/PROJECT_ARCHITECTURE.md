# RetinaGuard — Project Architecture & Colab-to-Local Workflow

## 1. Purpose & Scope

**RetinaGuard** is an explainable diabetic retinopathy (DR) severity-grading prototype. Given a retinal fundus image, the system outputs:
1. Predicted DR severity grade on the 5-class ICDR / APTOS 2019 scale (`0: No DR`, `1: Mild`, `2: Moderate`, `3: Severe`, `4: Proliferative DR`).
2. Per-class probabilities / confidence score.
3. Visual explainability overlay (Grad-CAM / Grad-CAM++) highlighting retinal regions that drove the prediction.

> **Disclaimer:** Research and educational prototype only; not intended for clinical diagnosis.

---

## 2. High-Level System Architecture

```mermaid
flowchart LR
    subgraph Colab["Google Colab (GPU Training)"]
        APTOS["Existing APTOS Dataset\n(Colab / Drive — Never in Git)"]
        NB["notebooks/\nColab Runners"]
        Train["ml/preprocessing\nml/training\nml/evaluation"]
        APTOS --> NB --> Train
    end

    subgraph GitHub["Private GitHub Repo (RetinaGuard)"]
        Repo["Source Code, Configs,\nTests & Docs Only"]
    end

    subgraph Local["Local Workspace (Inference & Prototype UI)"]
        Art["artifacts/ (Gitignored)\nExported Weights + Metrics"]
        Infer["ml/inference +\nml/explainability"]
        API["backend/ (FastAPI)"]
        UI["frontend/ (Next.js)"]
        Art --> Infer --> API --> UI
    end

    Repo <-->|git pull / push code only| Colab
    Repo <-->|git pull / push code only| Local
    Train -->|Manual download of weights\n& metrics JSON only| Art
```

---

## 3. Directory & Module Responsibilities

| Path | Responsibility |
| --- | --- |
| `ml/preprocessing/` | Fundus border cropping, Ben Graham / CLAHE lighting normalization, resizing, deterministic inference transforms, and training augmentations (OpenCV + Torchvision). |
| `ml/training/` | PyTorch dataset/dataloader abstractions, backbone factory (e.g., EfficientNet / ResNet), loss functions (cross-entropy / ordinal / focal), training loop, and checkpoint serialization. |
| `ml/evaluation/` | Quadratic Weighted Kappa (QWK — primary APTOS metric), macro-F1, per-class recall, confusion matrix, and threshold/calibration utilities. |
| `ml/explainability/` | Grad-CAM / Grad-CAM++ hooks over target convolutional layers and OpenCV heatmap overlay synthesis. |
| `ml/inference/` | Single-image inference pipeline shared by CLI tests and FastAPI: loads config + weights from `artifacts/`, runs preprocessing, returns grade, probabilities, and overlay. |
| `backend/` | FastAPI service exposing health check (`GET /health`) and prediction (`POST /predict`) endpoints with strict image validation and clean Pydantic response schemas. |
| `frontend/` | Minimal Next.js (TypeScript) client for image upload, severity badge, probability breakdown, side-by-side / toggled Grad-CAM overlay, and prototype disclaimer. |
| `notebooks/` | Thin Colab notebooks that clone/pull `RetinaGuard`, mount Drive/Colab APTOS paths, and invoke modular `ml/` Python code. |
| `configs/` | Reproducible YAML configuration files for preprocessing, model architecture, hyperparameters, and inference paths. |
| `tests/` | Unit tests for preprocessing, model forward pass, Grad-CAM shapes, and FastAPI endpoint contracts using synthetic dummy images (no APTOS dependency). |
| `artifacts/` | Local-only storage for trained checkpoints (`.pt`/`.pth`/`.onnx`) and exported evaluation reports. Ignored by Git except `.gitkeep`. |
| `docs/` | Architecture documentation and agent handoff notes. |

---

## 4. Colab-to-Local Workflow

APTOS 2019 stays strictly inside the Google Colab runtime (outside the Git repo). Never download APTOS into the local repository and never commit dataset images, labels, credentials, or archives to GitHub.

### Step-by-Step Lifecycle

1. **Author Code Locally (Source of Truth)**
   - Implement modular logic inside `ml/`, `configs/`, `backend/`, `frontend/`, and `tests/`.
   - Keep Colab notebooks in `notebooks/` thin: they import and run `ml/` modules rather than duplicating pipeline code.
   - Commit and push only code, configs, tests, and docs to the `RetinaGuard` GitHub repository.

2. **One-Click Sync & Dataset Recovery in Colab (`Run all`)**
   - Open `notebooks/01_aptos_dataset_audit.ipynb` or `notebooks/02_aptos_splits_and_preprocessing.ipynb` in Colab and click **Run all**.
   - Google Drive mounting is optional and **disabled by default** (`MOUNT_GOOGLE_DRIVE = False`).
   - Notebooks clone/pull `RetinaGuard` into `/content/RetinaGuard` and install only missing Python packages via `ml.preprocessing.colab_data.ensure_packages_installed`.
   - `ml.preprocessing.colab_data.resolve_or_download_aptos` first checks for an existing APTOS ZIP archive or extracted folder (reusing it immediately without re-downloading). If the Colab runtime has reset and the archive is missing, it downloads `aptos2019-blindness-detection.zip` into `/content/data/aptos2019/` (outside Git) using the Colab Secret `KAGGLE_API_TOKEN` without ever printing or exposing the token.
   - Audit and split notebooks stream directly from the ZIP archive (`EXTRACT_ARCHIVE_IF_NEEDED = False`) and extract only when explicitly needed.

3. **Generate Leakage-Resistant Splits from Labelled `train.csv`**
   - Competition `test.csv` has no ground-truth labels; internal `train`/`val`/`test` manifests are built strictly from labelled `train.csv` with exact (SHA-256) and perceptual near-duplicate (64-bit dHash) grouping.

4. **Train, Evaluate & Export Artifacts in Colab**
   - Train primary EfficientNet-B0 five-class models in Colab GPU using train-only class weights and normalization stats.
   - Export only lightweight, versioned artifacts (downloaded or optionally persisted to Drive):
     - Model checkpoint: `best_model.pth` (or `.pt` / `.onnx`)
     - Exact config used: `model_config.yaml`
     - Evaluation summary: `metrics.json` (accuracy, macro-F1, QWK, per-class metrics, confusion matrix)
   - Never commit `.pth`, `.pt`, `.ckpt`, or dataset files to Git.

5. **Run Local Inference & Explainability**
   - Place the downloaded weights and metadata inside local `artifacts/<run_id>/` (automatically ignored by `.gitignore`).
   - Point `backend/` to `artifacts/<run_id>/best_model.pth` via local `.env` (gitignored).
   - Launch FastAPI (`uvicorn`) and Next.js (`npm.cmd run dev`) locally to test end-to-end grading and Grad-CAM overlays.

---

## 5. Data, Security & Git Hygiene Rules

- **No datasets in Git:** `data/`, `datasets/`, `aptos*/`, `train_images/`, `test_images/`, archives, and medical image formats are excluded in `.gitignore`.
- **No large model binaries in Git:** `artifacts/*` (except `.gitkeep`) and `*.pt`, `*.pth`, `*.ckpt`, `*.onnx`, `*.safetensors`, `*.h5`, etc. are excluded.
- **No secrets or credentials in Git:** `.env`, `.env.*`, `kaggle.json`, `*credentials*.json`, `*secret*.json`, `*.pem`, `*.key`, and tokens are excluded. Never commit tokens inside notebooks.
- **Reproducible tests without APTOS:** All local automated tests in `tests/` must run using small synthetic NumPy/OpenCV tensors so CI and local checks never depend on APTOS files.
