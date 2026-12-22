# RetinaGuard

### Explainable AI-Powered Diabetic Retinopathy Screening Platform

A full-stack medical AI application that classifies diabetic retinopathy into five severity levels using EfficientNet-B0, provides Grad-CAM visual explanations, and supports a hospital-style screening and clinician review workflow.

\<p align="center">

**[Live Demo](https://retina-guard-rho.vercel.app) · [Backend API](https://retinaguard-api-va5c.onrender.com/health) · [GitHub Repository](https://github.com/SauravVenu/RetinaGuard)**

\</p>

> **Research prototype:** Not clinically validated or approved for medical diagnosis or patient care.

---

## Project Highlights

- **Deep Learning:** Five-class diabetic retinopathy classification using EfficientNet-B0 and PyTorch.
- **Explainable AI:** Grad-CAM visualizations, class probabilities, image-quality warnings and uncertainty indicators.
- **Full-Stack Development:** Next.js, TypeScript and FastAPI integration.
- **Secure Hospital Workflow:** Doctor authentication, hospital-scoped patient records, screening history and clinician review.
- **Database Engineering:** Supabase PostgreSQL, SQLAlchemy, Alembic migrations and Row-Level Security.
- **Production Deployment:** Frontend deployed on Vercel and backend deployed on Render.
- **Model Evaluation:** Controlled experiments, duplicate-aware dataset splitting, class-wise evaluation and external dataset assessment.

## Application Screenshots

| Sign In | Dashboard |
|---|---|
| ![Login](docs/screenshots/1-login.png) | ![Dashboard](docs/screenshots/2-dashboard.png) |

| Image Upload | Prediction and Grad-CAM |
|---|---|
| ![Upload](docs/screenshots/3-upload.png) | ![Results](docs/screenshots/4-results.png) |

| Clinician Review | PDF Report |
|---|---|
| ![Review](docs/screenshots/5-review.png) | ![Report](docs/screenshots/6-report.png) |

## Key Features

### 1. AI-Based Retinal Image Classification

- EfficientNet-B0-based five-class classification.
- Predicts ICDR severity grades:
  - Grade 0 – No DR
  - Grade 1 – Mild
  - Grade 2 – Moderate
  - Grade 3 – Severe
  - Grade 4 – Proliferative DR
- Image preprocessing using OpenCV.
- Class probabilities and prediction confidence information.

### 2. Explainable AI

- Grad-CAM heatmap generation.
- Original image and heatmap visualization.
- Visual explanation of model attention.
- Image-quality warnings and uncertainty indicators.

### 3. Hospital-Style Application Workflow

- Doctor authentication and session management.
- Patient registration and Hospital ID lookup.
- Retinal image upload and screening.
- Hospital-scoped patient screening history.
- Clinician review and reviewer identity tracking.
- PDF screening report generation.

### 4. Security and Data Management

- Argon2id password hashing.
- JWT authentication using HttpOnly cookies.
- CSRF protection and rate limiting.
- Hospital-level access isolation.
- Supabase Row-Level Security.
- Private image storage.

## System Architecture

```mermaid
flowchart TD
    A[Next.js Frontend] --> B[FastAPI Backend]
    B --> C[Authentication and Authorization]
    B --> D[OpenCV Preprocessing]
    D --> E[EfficientNet-B0]
    E --> F[Five-Class Prediction]
    E --> G[Grad-CAM Explainability]
    B --> H[(Supabase PostgreSQL)]
    B --> I[Private Image Storage]
    F --> J[Results and PDF Reports]
    G --> J
```

## Technology Stack

| Area               | Technologies                            |
| ------------------ | --------------------------------------- |
| Programming        | Python, TypeScript, SQL                 |
| Machine Learning   | PyTorch, Torchvision, EfficientNet-B0   |
| Computer Vision    | OpenCV, Grad-CAM                        |
| Backend            | FastAPI, SQLAlchemy, Alembic            |
| Frontend           | Next.js 14, React, TypeScript           |
| Database           | Supabase PostgreSQL                     |
| Security           | JWT, Argon2id, CSRF, Row-Level Security |
| Deployment         | Vercel, Render                          |
| DevOps and Testing | Docker, GitHub Actions, Pytest          |

## Dataset and Preprocessing

**Primary dataset:** APTOS 2019 Blindness Detection

- 3,662 retinal fundus images.
- 2,618 training images.
- 518 validation images.
- 526 internal test images.

### Data Quality and Preprocessing

- SHA-256 hashing for exact duplicate detection.
- pHash and dHash for perceptual duplicate identification.
- Masked correlation and SSIM for near-duplicate analysis.
- Duplicate-aware dataset splitting to reduce data leakage.
- Retinal image cropping, padding and resizing.
- CLAHE and Ben Graham preprocessing techniques.

## Model Development and Evaluation

RetinaGuard uses an EfficientNet-B0 architecture. Baseline V1 was followed by three controlled experimental variants: E1, E2 and E3.

### Model Selection

| Model       | Role                           | Input Resolution |
| ----------- | ------------------------------ | ---------------- |
| Baseline V1 | Current production model       | 224 × 224        |
| E1          | Backup experimental candidate  | 224 × 224        |
| E2          | Ordinal-loss experiment        | 224 × 224        |
| E3          | Leading experimental candidate | 300 × 300        |

Baseline V1 remains deployed because its application integration and deployment configuration are verified. E3 leads several validation metrics, while E1 demonstrates stronger accuracy and calibration. Experimental candidates are evaluated separately before any production promotion.

### APTOS Validation Results

| Metric            | Baseline V1 |         E1 |     E2 |         E3 |
| ----------------- | ----------: | ---------: | -----: | ---------: |
| Accuracy          |      82.82% | **85.52%** | 84.56% |     84.94% |
| Macro-F1          |      0.6984 |     0.7296 | 0.7170 | **0.7304** |
| Balanced Accuracy |      72.99% |     73.00% | 71.30% | **75.26%** |
| QWK               |      0.8755 |     0.8801 | 0.8830 | **0.8939** |
| ECE               |           — | **0.0452** |      — |     0.0720 |

**Key findings:**

- E3 achieved the highest Macro-F1, balanced accuracy and QWK.
- E1 achieved the highest classification accuracy and better calibration than E3.
- E3 and E1 have a very small Macro-F1 difference, so the results should not be interpreted as a decisive performance gap.

### External Dataset Evaluation

IDRiD diagnostic evaluation (102 images):

| Metric   | Baseline V1 |    E1 |        E3 |
| -------- | ----------: | ----: | --------: |
| Accuracy |       0.382 | 0.431 | **0.471** |
| Macro-F1 |       0.357 | 0.374 | **0.445** |
| QWK      |       0.603 | 0.646 | **0.682** |

This evaluation provides an additional view of model behaviour beyond the primary APTOS dataset. Messidor-2 evaluation remains planned.

## Engineering and Deployment

### Frontend

- Next.js application deployed on Vercel.
- TypeScript-based frontend.
- Patient information and screening workflow.
- Prediction visualization and PDF reporting.

### Backend

- FastAPI REST API deployed on Render.
- Non-blocking inference integration.
- OpenCV-based image preprocessing.
- Authentication and hospital-level authorization.
- Database-backed patient and screening management.

### Database

- Supabase PostgreSQL.
- SQLAlchemy ORM.
- Alembic database migrations.
- Hospital-scoped data access and private storage.

### Testing and Reliability

- Pytest-based backend and ML testing.
- API integration and regression testing.
- Frontend TypeScript checks and production builds.
- GitHub Actions CI workflow.

## API Endpoints

| Method | Endpoint           | Description                  |
| ------ | ------------------ | ---------------------------- |
| GET    | `/health`          | API health                   |
| GET    | `/health/ready`    | Readiness check              |
| POST   | `/predict`         | Retinal image prediction     |
| POST   | `/auth/login`      | Doctor authentication        |
| POST   | `/auth/logout`     | End session                  |
| GET    | `/auth/me`         | Current doctor               |
| GET    | `/patients/lookup` | Patient lookup               |
| GET    | `/screenings/mine` | Doctor's screening history   |
| GET    | `/screenings`      | Authorized screening records |

## Run Locally

### Prerequisites

- Python 3.10+
- Node.js
- Git

### 1. Clone the repository

```powershell
git clone https://github.com/SauravVenu/RetinaGuard.git
cd RetinaGuard
```

### 2. Set up the Python environment

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3. Configure environment variables

Use `.env.example` as the configuration reference. Set up the required database and application credentials.

Place the model checkpoint at:

```text
artifacts/selected_model/final_efficientnet_b0.pt
```

The checkpoint and datasets are not included in Git.

### 4. Start the backend

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

### 5. Start the frontend

In a second terminal:

```powershell
cd frontend
npm.cmd install
npm.cmd run dev
```

Frontend: `http://localhost:3000`

Backend: `http://127.0.0.1:8000`

### 6. Run tests

From the project root:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -v
```

## Project Scope

RetinaGuard demonstrates an end-to-end application of deep learning, explainable AI, full-stack development, database integration, authentication, deployment and software testing.

It is a research prototype rather than a clinically validated medical device. External generalization, resource optimization and further validation remain ongoing areas of development.

## Limitations

- **Clinical Validation:** RetinaGuard has not yet undergone clinical validation or regulatory approval.
- **External Generalization:** Model performance may vary across datasets due to differences in imaging conditions and patient populations.
- **Class Imbalance:** Limited representation of severe cases can affect classification performance for minority classes.
- **Deployment Constraints:** Experimental models require further memory and inference-speed testing before production deployment.

### Future Development

- Benchmark model inference time and memory consumption across deployment environments.
- Improve class balancing and minority-class classification performance.
- Evaluate model generalization using additional independent retinal datasets.
- Improve prediction calibration and uncertainty estimation.
- Strengthen automated testing, monitoring and deployment reliability.

## Documentation

- [Project Architecture](docs/PROJECT_ARCHITECTURE.md)
- [Deployment Guide](docs/DEPLOYMENT.md)
- [Research and Evaluation Report](docs/RESEARCH_AND_EVALUATION_REPORT.md)
- [Supabase Integration](docs/SUPABASE_INTEGRATION.md)
- [Phase 11 Final Report](docs/PHASE11_FINAL_REPORT.md)

## Author

**Saurav Venu**

[GitHub](https://github.com/SauravVenu)
