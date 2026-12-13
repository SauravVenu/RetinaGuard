# RetinaGuard — Agent Handoff Guide

This document gives the next developer or agent the exact context, rules, and state needed to continue work safely without duplicating effort.

## 1. Project Identity

- **Name:** RetinaGuard
- **Goal:** Explainable diabetic retinopathy (DR) 5-class severity-grading prototype (ICDR / APTOS 2019 grades 0–4) with PyTorch/OpenCV ML pipeline, Grad-CAM explainability, FastAPI backend, and Next.js frontend.
- **Repository Target:** Private GitHub repository named `RetinaGuard`.

## 2. Hard Rules & Guardrails

1. **Do NOT download APTOS again:** APTOS is already downloaded in Google Colab. Never download it locally and never store or commit it in this repo.
2. **Do NOT commit sensitive or large files:** Datasets, credentials, `.env` files, `kaggle.json`, caches, and model weights (`*.pt`, `*.pth`, `*.ckpt`, `*.onnx`, `artifacts/*`) must remain excluded by `.gitignore`.
3. **Never expose credentials:** Do not print, echo, or hardcode GitHub tokens, API keys, or secrets in notebooks, configs, or logs.
4. **Preserve existing work:** Always inspect existing files before editing; avoid duplicate modules or redundant dependency files.
5. **Do not start model training unless explicitly requested.**
6. **Verify every claim:** Never report Git pushes, dependency installs, or test passes unless actually executed and observed.

## 3. Environment & Tooling Baseline (Verified During Setup)

Checked on this Windows workstation:
- **Python:** Not installed (`python.exe` points only to the inactive WindowsApps Store alias).
- **Node.js / npm:** Not installed.
- **Git:** Not installed.
- **GitHub CLI (`gh`):** Not installed.
- **OpenSSH:** Available (`OpenSSH_for_Windows_9.5p2`), no local GitHub auth/keys configured yet.
- **Windows Package Manager (`winget`):** Available in `WindowsApps`.

Because `git` and `gh` are not yet installed, local Git initialization (`git init`) and private GitHub repository creation (`RetinaGuard`) are currently blocked until those tools are installed and GitHub authentication is completed.

## 4. Source Layout & Single Sources of Truth

- **Python dependencies:** Root `requirements.txt` (do not create duplicate requirements files unless separating prod/dev intentionally).
- **Frontend dependencies:** `frontend/package.json`.
- **Status tracking:** `PROJECT_STATUS.md` — always update at the end of a milestone.
- **Architecture & Colab workflow:** `docs/PROJECT_ARCHITECTURE.md`.
- **ML code:** Keep all reusable logic inside `ml/` (`preprocessing`, `training`, `evaluation`, `explainability`, `inference`); keep Colab notebooks in `notebooks/` thin wrappers around `ml/`.

## 5. Immediate Next Steps for Handoff

1. **Unblock local toolchain & GitHub:**
   - Install Git, GitHub CLI (`gh`), Python 3.10+ (3.11 recommended), and Node.js LTS (20.x recommended) on the workstation (e.g., via `winget` or official installers).
   - Authenticate GitHub (`gh auth login`).
   - Run `git init -b main`, verify `git status` and sensitive-file exclusions (`git check-ignore`), commit the scaffold, create private repo `RetinaGuard` (`gh repo create RetinaGuard --private --source=. --remote=origin --push`), and verify `git remote -v`.
2. **Create local dev environments (once Python & Node are installed):**
   - `python -m venv .venv` and `pip install -r requirements.txt`
   - `cd frontend && npm install`
3. **First implementation milestone (after repo setup is complete):**
   - Implement `ml/preprocessing/` + `configs/` baseline config + unit tests in `tests/` using synthetic fundus images.
   - Build a thin Colab training/evaluation notebook in `notebooks/` referencing the existing Colab APTOS directory.
