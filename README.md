# RetinaGuard

**RetinaGuard** is an explainable diabetic retinopathy (DR) severity-grading prototype combining a PyTorch/OpenCV ML pipeline, a FastAPI inference backend, and a Next.js web interface.

> **Research Prototype Notice:** RetinaGuard is strictly for educational and research prototyping. It is not a certified medical device and must not be used for clinical diagnosis or patient care.

## Project Structure

```text
RETINA GUARD/
├── backend/                # FastAPI inference service and API schemas
├── frontend/               # Next.js web application for upload & Grad-CAM display
├── ml/
│   ├── preprocessing/      # Fundus cropping, normalization, augmentation
│   ├── training/           # PyTorch dataset loaders and training routines
│   ├── evaluation/         # QWK, confusion matrix, macro-F1, calibration metrics
│   ├── explainability/     # Grad-CAM / visual attribution overlays
│   └── inference/          # Model loading and single-image prediction wrapper
├── notebooks/              # Google Colab training & exploratory notebooks
├── configs/                # YAML experiment and inference configuration files
├── tests/                  # Unit and API integration tests
├── docs/
│   ├── PROJECT_ARCHITECTURE.md
│   └── AGENT_HANDOFF.md
├── artifacts/              # Local-only model weights & outputs (ignored by Git)
├── requirements.txt        # Minimal Python dependencies (PyTorch, OpenCV, FastAPI)
├── PROJECT_STATUS.md       # Current progress, blockers, and next task
└── .gitignore              # Excludes datasets, secrets, caches, and model weights
```

## Severity Grading Scale (ICDR / APTOS 2019)

| Grade | Label |
| --- | --- |
| 0 | No DR |
| 1 | Mild |
| 2 | Moderate |
| 3 | Severe |
| 4 | Proliferative DR |

## Colab-to-Local Workflow (Summary)

1. **Dataset stays in Google Colab / Drive:** The APTOS 2019 dataset is already downloaded in Colab. **Do not** download APTOS to this local repository or push it to GitHub.
2. **Code lives in GitHub (private repo `RetinaGuard`):** Author and version preprocessing, training, evaluation, and config files locally (or sync via Git) and pull the repo inside Colab.
3. **Train in Colab GPU:** Run training and evaluation notebooks in Colab pointing to the existing Colab/Drive APTOS directory.
4. **Export lightweight artifacts to local:** Download only the exported model weights (e.g., `.pt`/`.pth`/`.onnx`), metric JSONs, and exact config snapshot into local `artifacts/` (gitignored).
5. **Serve & inspect locally:** Run FastAPI (`backend/`) and Next.js (`frontend/`) locally against the exported model weights for end-to-end grading + explainability testing.

See [docs/PROJECT_ARCHITECTURE.md](docs/PROJECT_ARCHITECTURE.md) for the full architecture and Colab-to-local workflow, and [docs/AGENT_HANDOFF.md](docs/AGENT_HANDOFF.md) for development handoff guidelines.

## Minimal Dependencies

- **Python (`requirements.txt`)**: PyTorch, Torchvision, OpenCV (`opencv-python-headless`), NumPy, Pillow, scikit-learn, Matplotlib, FastAPI, Uvicorn, Pydantic, PyYAML, Pytest, HTTPX.
- **Frontend (`frontend/package.json`)**: Next.js, React, React DOM, TypeScript.

## Quick Setup (Once Local Tooling Is Installed)

```powershell
# 1. Python environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Frontend dependencies
cd frontend
npm install
```
