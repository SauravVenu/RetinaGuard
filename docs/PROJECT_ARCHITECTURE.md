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

APTOS 2019 is **already downloaded in Google Colab**. Never re-download APTOS locally and never commit dataset images, labels, or archives to GitHub.

### Step-by-Step Lifecycle

1. **Author Code Locally (Source of Truth)**
   - Implement modular logic inside `ml/`, `configs/`, `backend/`, `frontend/`, and `tests/`.
   - Keep Colab notebooks in `notebooks/` thin: they should import and run `ml/` modules rather than duplicating training code.
   - Commit and push only code, configs, tests, and docs to the private `RetinaGuard` GitHub repository.

2. **Sync Code Into Colab**
   - In Google Colab, authenticate via a fine-grained GitHub PAT (stored in Colab Secrets — never hardcoded in notebooks) or SSH deploy key.
   - Clone or `git pull` the `RetinaGuard` private repo into `/content/RetinaGuard`.
   - Install any extra packages if missing (`pip install -r requirements.txt`, keeping Colab's preinstalled CUDA-enabled `torch`/`torchvision` when compatible).

3. **Point Training Config to Existing Colab APTOS Path**
   - Pass the existing APTOS directory path via an environment variable or CLI override (e.g., `APTOS_DATA_DIR=/content/drive/MyDrive/aptos2019` or `/content/aptos2019`).
   - Do **not** trigger Kaggle downloads or copy dataset files into the Git repository folder.

4. **Train, Evaluate & Export Artifacts in Colab**
   - Run training and validation splits (stratified by DR grade, fixed random seed).
   - Export only lightweight, versioned artifacts to Google Drive or download them directly:
     - Model checkpoint: `best_model.pth` (or `.pt` / `.onnx`)
     - Exact config used: `model_config.yaml`
     - Evaluation summary: `metrics.json` (QWK, macro-F1, confusion matrix, class thresholds)
   - Never commit `.pth`, `.pt`, `.ckpt`, or dataset files to Git.

5. **Run Local Inference & Explainability**
   - Place the downloaded weights and metadata inside local `artifacts/<run_id>/` (automatically ignored by `.gitignore`).
   - Point `backend/` to `artifacts/<run_id>/best_model.pth` via local `.env` (gitignored).
   - Launch FastAPI (`uvicorn`) and Next.js (`npm run dev`) locally to test end-to-end grading and Grad-CAM overlays on sample test images.

---

## 5. Data, Security & Git Hygiene Rules

- **No datasets in Git:** `data/`, `datasets/`, `aptos*/`, `train_images/`, `test_images/`, archives, and medical image formats are excluded in `.gitignore`.
- **No large model binaries in Git:** `artifacts/*` (except `.gitkeep`) and `*.pt`, `*.pth`, `*.ckpt`, `*.onnx`, `*.safetensors`, `*.h5`, etc. are excluded.
- **No secrets or credentials in Git:** `.env`, `.env.*`, `kaggle.json`, `*credentials*.json`, `*secret*.json`, `*.pem`, `*.key`, and tokens are excluded. Never commit tokens inside notebooks.
- **Reproducible tests without APTOS:** All local automated tests in `tests/` must run using small synthetic NumPy/OpenCV tensors so CI and local checks never depend on APTOS files.
