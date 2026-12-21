# RetinaGuard Phase 11.5 — Experiment E2 Design & Implementation Notes

## Objective
Improve Severe (Grade 3) and Proliferative DR (Grade 4) recognition and reduce multi-grade under-classification (`Proliferative DR -> Mild/Moderate`, `17/45` in E1) by introducing an ordinal-aware hybrid loss while holding all other E1 settings fixed.

## Loss Formulation (`ml/training/losses.py`)
$$L_{\text{ord}} = w_y \sum_{k=0}^{4} p_k \left(\frac{k - y}{4}\right)^2$$
$$L_{\text{E2}} = L_{\text{weighted CE}} + 1.0 \times L_{\text{ord}}$$

- **Why expected squared distance (not squared expected grade):** Symmetric incorrect probability distributions (e.g., $p = [0.5, 0, 0, 0, 0.5]$ for $y = 2$) cannot cancel to zero.
- **Reduction strategy:** Weighted-mean reduction $\frac{\sum_i w_{y_i} \ell_i}{\sum_i w_{y_i}}$ matching `torch.nn.CrossEntropyLoss(weight=w, reduction="mean")`, avoiding double-weighting.
- **Backward compatibility:** `ordinal_loss_weight: 0.0` (default) reduces identically to `CrossEntropyLoss`, preserving Baseline V1 and E1.

## Controlled Settings (`configs/model_training_e2.yaml`)
- Identical to `configs/model_training_e1.yaml` (`efficientnet_b0`, `224x224` `ben_graham_clahe`, `inverse_sqrt` weights, `label_smoothing: 0.05`, E1 train-only augmentations, deterministic validation, `seed: 42`, `epochs: 15`, `batch_size: 64`, `selection_metric: macro_f1`) except:
  - `ordinal_loss_weight: 1.0`
  - `checkpoint_dir: "artifacts/experiments/e2"`
- **Strict data boundaries:** APTOS `train_ids.csv` and `val_ids.csv` only (`test_ids.csv`, IDRiD, and Messidor-2 are never accessed).
