# Contributing to RetinaGuard

RetinaGuard is a research prototype for five-class diabetic-retinopathy severity grading. Contributions should preserve reproducibility, data privacy, and the separation between model research and clinical decision-making.

## Development workflow

1. Create a focused branch from the appropriate preceding phase branch.
2. Inspect the working tree before making changes. Preserve unrelated local work.
3. Keep changes small and focused; use descriptive Conventional Commit messages.
4. Run the relevant tests and record the commands and outcomes in the pull request.
5. Open a pull request for review. Do not merge into `main` without project-owner approval.
6. Never force-push or rewrite published branch history.

## Data, privacy, and repository safety

Never commit or upload:

- Retinal photographs, patient-identifiable information, medical records, or real clinical reports.
- APTOS, IDRiD, Messidor-2, or other datasets and dataset archives.
- Model checkpoints, trained weights, private model artifacts, or local caches.
- `.env` files, API keys, access tokens, passwords, private keys, database credentials, or hospital secrets.
- Build outputs, temporary files, local databases, or unrelated personal/project files.

Use synthetic data for automated tests. Keep secrets in environment variables or an approved secrets manager. Review every changed, untracked, and staged file, and inspect the complete staged diff before committing or pushing. Treat `.gitignore` as a safeguard, not a substitute for review.

## Machine-learning integrity

- Preserve the Baseline V1 checkpoint and its recorded evaluation results.
- Keep the APTOS held-out test set isolated from training, hyperparameter tuning, threshold selection, and model selection.
- Fit preprocessing decisions and model-selection criteria using training/validation data only.
- Report reproducible metrics, per-class performance, limitations, and external-validation status honestly.
- Do not alter, cherry-pick, or selectively report test results to reach a target accuracy.
- Do not claim lesion-level detection from a model that predicts only overall DR severity.

## Clinical and product boundaries

RetinaGuard is an educational and research prototype, not a clinically validated diagnostic system. Its predictions and Grad-CAM visualisations are decision-support research outputs, not a diagnosis or a substitute for clinician judgement. Do not use model grades alone to determine emergency status, treatment, surgery, or referral urgency.

## Verification expectations

For backend changes, run the relevant `pytest` tests. For frontend changes, run TypeScript checks and a production build. For model-pipeline changes, include focused tests using synthetic fixtures and document any data-dependent evaluation separately. State clearly when a check could not be run.

## Pull request checklist

- [ ] Scope is focused and the correct phase branch is used.
- [ ] No secrets, patient data, datasets, checkpoints, or local artifacts are included.
- [ ] The complete diff and all new files have been reviewed.
- [ ] Relevant tests and build checks have been run and reported.
- [ ] Baseline V1 and held-out test-set integrity are preserved.
- [ ] Clinical claims and limitations are stated accurately.
- [ ] Project-owner approval is obtained before merging into `main`.
