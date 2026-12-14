# Reproducible ID-Only Split Manifests

This version-controlled directory stores **only lightweight ID-based split manifests, configuration snapshots, and dataset metadata** for APTOS 2019 — **never** retinal images, archives, model weights, or credentials.

## Files Written Here After Real Colab Validation

Once `notebooks/02_aptos_splits_and_preprocessing.ipynb` has been executed and visually validated on the real APTOS 2019 archive (3,662 labelled rows in `train.csv`), `export_reproducible_id_manifests()` generates:

- `train_ids.csv` — columns: `id_code,diagnosis,split,dup_group_id`
- `val_ids.csv` — columns: `id_code,diagnosis,split,dup_group_id`
- `test_ids.csv` — columns: `id_code,diagnosis,split,dup_group_id`
- `split_config_snapshot.yaml` — exact split, deduplication, and preprocessing parameters used
- `dataset_metadata.json` — reconciled row accounting, split distributions, duplicate-cluster diagnostics, train-only class weights, and train-only RGB channel statistics

## Current Status

- **Awaiting real APTOS 2019 Colab execution and visual duplicate-group verification.** No synthetic or fabricated APTOS manifests are committed here.
