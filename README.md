# RetinaGuard

**RetinaGuard** is an explainable five-class Diabetic Retinopathy (DR) severity-grading research prototype combining a leakage-resistant PyTorch/OpenCV ML pipeline, Grad-CAM explainability, a FastAPI inference backend, and a Next.js web interface.

> **Research Prototype Notice:** RetinaGuard is strictly for educational and research prototyping. It is **not** a clinically validated diagnostic system and must not be used for medical diagnosis or patient care.

## Project Structure

```text
RETINA GUARD/
├── backend/                # FastAPI screening API (GET /health, POST /predict)
├── frontend/               # Next.js + TypeScript single-image screening UI
├── ml/
│   ├── preprocessing/      # Audit, Colab Kaggle recovery, border crop, quality, verified dedup, splits
│   ├── training/           # EfficientNet-B0 model, transforms, ZIP/dir DataLoaders, AMP trainer
│   ├── evaluation/         # Pure-NumPy metrics (QWK/macro-F1), internal test, IDRiD/Messidor-2, selection
│   ├── explainability/     # Grad-CAM on EfficientNet-B0 features[-1] + overlay visualisations
│   └── inference/          # Singleton predictor with quality checks, uncertainty flags & Grad-CAM
├── notebooks/
│   ├── 01_aptos_dataset_audit.ipynb
│   ├── 02_aptos_splits_and_preprocessing.ipynb
│   └── 03_train_evaluate_gradcam.ipynb
├── configs/                # splits.yaml, preprocessing.yaml, model_training.yaml
├── manifests/splits/       # Version-controlled ID-only split manifests & metadata (NO images)
├── tests/                  # Automated local synthetic-data & FastAPI integration tests
├── docs/                   # Architecture, dedup calibration, handoff & research report
├── artifacts/              # Local-only checkpoints, reports & charts (gitignored)
└── .env.example            # Environment variable template (never commit .env)
```

## Five-Class ICDR Grading Scale

| Grade | Label |
| --- | --- |
| 0 | No DR |
| 1 | Mild |
| 2 | Moderate |
| 3 | Severe |
| 4 | Proliferative DR |

## End-to-End Colab-to-Local Workflow

1. **Phase 1 (Colab Audit & Leakage-Resistant Splits):** Open `notebooks/01_aptos_dataset_audit.ipynb` or `notebooks/02_aptos_splits_and_preprocessing.ipynb` in Google Colab (with Colab Secret `KAGGLE_API_TOKEN` enabled; Google Drive disabled by default) and click **Run all**. Reuses existing APTOS archives automatically and exports ID-only manifests (`train_ids.csv`, `val_ids.csv`, `test_ids.csv`) without image data.
2. **Phases 2–6 (Colab GPU Training, Evaluation, Grad-CAM & Selection):** Open `notebooks/03_train_evaluate_gradcam.ipynb` in Google Colab with a GPU runtime and click **Run all**. Trains pretrained EfficientNet-B0 on `train` with train-only class weights, selects best checkpoint by validation `macro_f1`, evaluates once on untouched APTOS internal test + independent IDRiD/Messidor-2 (when attached), generates Grad-CAM overlays, and exports `artifacts/selected_model/final_efficientnet_b0.pt`.
3. **Phases 7–8 (Local FastAPI + Next.js Screening App):** Download `final_efficientnet_b0.pt` from Colab into local gitignored `artifacts/selected_model/final_efficientnet_b0.pt`, then launch backend and frontend locally.

## Local Setup & Demo Startup (Windows PowerShell)

```powershell
# 1. Python environment
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Run local automated test suite (no APTOS download required)
.\.venv\Scripts\python.exe -m pytest tests/ -v

# 3. Start FastAPI backend (port 8000)
# Place trained checkpoint at artifacts/selected_model/final_efficientnet_b0.pt
# (For untrained UI smoke testing only: $env:RETINAGUARD_ALLOW_DEMO_FALLBACK="true")
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

# 4. Start Next.js frontend (port 3000) in a second terminal
cd frontend
npm.cmd install
npm.cmd run dev
```

## Documentation

- [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) — Production configuration, Supabase setup, checkpoint provisioning, and backup/recovery runbook
- [docs/DEPLOYMENT_RENDER_DOCKER.md](docs/DEPLOYMENT_RENDER_DOCKER.md) — CPU-only Docker build, Render blueprint, and 512 MB benchmark results
- [docs/DEPLOYMENT_VERCEL_FRONTEND.md](docs/DEPLOYMENT_VERCEL_FRONTEND.md) — Vercel Next.js deployment, `/api/backend` same-origin proxy, and security headers
- [docs/SUPABASE_INTEGRATION.md](docs/SUPABASE_INTEGRATION.md) — Supabase PostgreSQL, RLS, and private Storage developer guide
- [docs/RESEARCH_AND_EVALUATION_REPORT.md](docs/RESEARCH_AND_EVALUATION_REPORT.md) — full technical & research report
- [docs/DEDUP_THRESHOLD_CALIBRATION.md](docs/DEDUP_THRESHOLD_CALIBRATION.md) — empirical near-duplicate calibration
- [docs/PROJECT_ARCHITECTURE.md](docs/PROJECT_ARCHITECTURE.md) — system & Colab-to-local architecture
- [PROJECT_STATUS.md](PROJECT_STATUS.md) — live implementation, test, and deployment readiness status
