"""Phase 6: Evidence-based final model selection and checkpoint freezing."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any


def select_final_model(
    candidates: list[dict[str, Any]],
    output_dir: str | Path = "artifacts/selected_model",
    copy_checkpoint: bool = True,
) -> dict[str, Any]:
    """Select one final trained checkpoint using imbalanced-aware criteria.

    Ranking priority:
    1. Validation Macro F1-score (primary criterion for 5-class imbalance)
    2. Validation Balanced Accuracy (tie-breaker)
    3. Validation Quadratic Weighted Kappa (secondary tie-breaker)

    Never fabricates a comparison if only one candidate checkpoint exists.
    """
    if not candidates:
        raise ValueError("At least one candidate checkpoint entry is required for model selection.")

    def _score_key(item: dict[str, Any]) -> tuple[float, float, float]:
        val = item.get("validation_metrics", {})
        return (
            float(val.get("macro_f1", 0.0)),
            float(val.get("balanced_accuracy", 0.0)),
            float(val.get("quadratic_weighted_kappa", 0.0)),
        )

    ranked = sorted(candidates, key=_score_key, reverse=True)
    winner = ranked[0]

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    src_ckpt = Path(winner["checkpoint_path"])
    frozen_ckpt_path = out_dir / "final_efficientnet_b0.pt"
    if copy_checkpoint and src_ckpt.is_file():
        shutil.copy2(src_ckpt, frozen_ckpt_path)

    single_candidate = len(candidates) == 1
    rationale = (
        "Single trained EfficientNet-B0 checkpoint evaluated on validation macro F1, "
        "balanced accuracy, and QWK; selected directly from available experimental "
        "evidence without fabricating additional baseline comparisons."
        if single_candidate
        else (
            f"Selected '{winner['name']}' from {len(candidates)} candidate checkpoints "
            "based on highest validation macro F1 (with balanced accuracy and QWK tie-breakers)."
        )
    )

    selection_payload: dict[str, Any] = {
        "selected_name": winner["name"],
        "source_checkpoint": str(src_ckpt),
        "frozen_checkpoint": str(frozen_ckpt_path if frozen_ckpt_path.is_file() else src_ckpt),
        "selection_rationale": rationale,
        "candidate_count": len(candidates),
        "validation_metrics": winner.get("validation_metrics", {}),
        "internal_test_metrics": winner.get("internal_test_metrics"),
        "external_validation_summary": winner.get("external_validation_summary", {}),
        "known_limitations": [
            "APTOS 2019 lacks patient identifiers; internal splits are duplicate-group-aware, not patient-level.",
            "Minority DR grades (Severe / Grade 3 and Proliferative / Grade 4) have smaller support and higher variance.",
            "Grad-CAM provides coarse 7x7 spatial cues and does not prove clinical lesion localization.",
            "Educational and research screening prototype only; not clinically validated.",
        ],
    }

    meta_path = out_dir / "selected_model_metadata.json"
    meta_path.write_text(json.dumps(selection_payload, indent=2), encoding="utf-8")
    selection_payload["metadata_path"] = str(meta_path)
    return selection_payload
