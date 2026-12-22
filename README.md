# RetinaGuard

**Explainable diabetic retinopathy screening: five-class severity grading with Grad-CAM, served through a hospital-style web app.**

[Live demo](https://retina-guard-rho.vercel.app) · [API health](https://retinaguard-api-va5c.onrender.com/health) · [Research report](docs/RESEARCH_AND_EVALUATION_REPORT.md)

> **Research prototype.** RetinaGuard is not clinically validated or approved. Do not use it for diagnosis, treatment, triage or patient care.

The backend runs on a free tier, so the first request after an idle period may be slow.

## Features

- **Grading:** EfficientNet-B0 predicts ICDR grades 0–4 (No DR, Mild, Moderate, Severe, Proliferative).
- **Explainability:** Grad-CAM overlays, class probabilities, image-quality warnings and uncertainty flags.
- **Workflow:** doctor approval, patient lookup, screening history, clinician review and PDF reports.
- **Security:** Argon2id, JWT in HttpOnly cookies, CSRF protection, rate limiting, hospital-level isolation, Row-Level Security and private storage.

## Screenshots

| Sign in | Dashboard |
|---|---|
| ![Login](docs/screenshots/1-login.png) | ![Dashboard](docs/screenshots/2-dashboard.png) |

| Upload | Results and Grad-CAM |
|---|---|
| ![Upload](docs/screenshots/3-upload.png) | ![Results](docs/screenshots/4-results.png) |

| Clinician review | PDF report |
|---|---|
| ![Review](docs/screenshots/5-review.png) | ![Report](docs/screenshots/6-report.png) |

## Architecture

```mermaid
flowchart LR
    A[Next.js on Vercel] --> B[FastAPI on Render]
    B --> C[OpenCV preprocessing]
    C --> D[EfficientNet-B0 + Grad-CAM]
    B --> E[(Supabase PostgreSQL)]
    B --> F[(Private storage)]
```

**Stack:** Python, PyTorch, OpenCV, FastAPI, SQLAlchemy, Alembic, Next.js 14, TypeScript, Supabase, Docker, GitHub Actions.

## Data and preprocessing

APTOS 2019 (3,662 images) is split into 2,618 training, 518 validation and 526 internal test images.

- Exact and near-duplicates are grouped using SHA-256, pHash, dHash, masked correlation and SSIM.
- APTOS has no patient IDs, so the split is duplicate-aware, not patient-level.
- Images are cropped, padded, resized and normalised with CLAHE and Ben Graham processing.

## Model development and selection

RetinaGuard uses an EfficientNet-B0 architecture for five-class classification. Three experimental variants (E1, E2 and E3) were compared with Baseline V1.

- **E3 (300 × 300)** is the leading experimental candidate, with the highest APTOS validation Macro-F1 (0.7304), balanced accuracy (75.26%) and QWK (0.8939). Its Macro-F1 lead over E1 is marginal (0.0008).
- **E1 (224 × 224)** has the highest validation accuracy (85.52%) and better calibration than E3 (E1 ECE: 0.0452).
- **Baseline V1** remains the current production model because its integration and deployment configuration are already verified.

Experimental performance alone does not establish production readiness. External validation, resource compatibility and deployment reliability are considered before promoting a model.

## Results

**APTOS validation (518 images)**

| Metric | Baseline V1 | E1 | E2 | E3 |
|---|---:|---:|---:|---:|
| Macro-F1 | 0.698 | 0.730 | 0.717 | **0.730** |
| Accuracy | 0.828 | **0.855** | 0.846 | 0.849 |
| Balanced accuracy | 0.730 | 0.730 | 0.713 | **0.753** |
| QWK | 0.876 | 0.880 | 0.883 | **0.894** |

**IDRiD diagnostic evaluation (102 images)**

| Metric | Baseline V1 | E1 | E3 |
|---|---:|---:|---:|
| Accuracy | 0.382 | 0.431 | **0.471** |
| Macro-F1 | 0.357 | 0.374 | **0.445** |
| QWK | 0.603 | 0.646 | **0.682** |

E3 still needs memory benchmarking for the 512 MiB deployment limit. IDRiD was not used for training or model selection, but earlier IDRiD errors influenced the E1 hypotheses, so it is not a blind test.

## Run locally

Requires Python 3.10+, Node.js and Git. Commands are for Windows PowerShell.

```powershell
git clone https://github.com/SauravVenu/RetinaGuard.git
cd RetinaGuard
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Configure your environment using `.env.example`, and place the checkpoint at `artifacts/selected_model/final_efficientnet_b0.pt` (not included in Git).

```powershell
# Backend (http://127.0.0.1:8000)
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

# Frontend, in a second terminal (http://localhost:3000)
cd frontend
npm.cmd install
npm.cmd run dev
```

Run tests from the project root:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -v
```

## API

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health`, `/health/ready` | Service and database status |
| POST | `/predict` | Grade a retinal image |
| POST | `/auth/login`, `/auth/logout` | Doctor session |
| GET | `/auth/me` | Current doctor |
| GET | `/patients/lookup` | Find a patient by Hospital ID |
| GET | `/screenings/mine`, `/screenings` | Screening history |

## Limitations

- No clinical validation.
- Performance drops substantially on external data.
- Severe and proliferative cases remain difficult.
- Grad-CAM shows coarse model attention, not detected lesions.
- Messidor-2 validation is pending.

## Documentation

- [Architecture](docs/PROJECT_ARCHITECTURE.md)
- [Deployment](docs/DEPLOYMENT.md)
- [Supabase integration](docs/SUPABASE_INTEGRATION.md)
- [Duplicate calibration](docs/DEDUP_THRESHOLD_CALIBRATION.md)

## Author

[Saurav Venu](https://github.com/SauravVenu)
