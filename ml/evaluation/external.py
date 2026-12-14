"""Phase 4: Independent external validation adapters for IDRiD and Messidor-2.

Strictly enforces external benchmark independence:
- Neither IDRiD nor Messidor-2 is ever used in training, threshold tuning, or
  model selection.
- Each external dataset is evaluated and reported separately (never blended
  into one combined score).
- Explicitly documents label mapping, ungradable/incompatible exclusions, and
  unavailability when a dataset is not accessible in the current environment.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError
from torch.utils.data import DataLoader, Dataset

from ml.evaluation.evaluator import evaluate_model_on_loader
from ml.evaluation.metrics import plot_confusion_matrix
from ml.preprocessing.aptos_audit import IMAGE_EXTENSIONS, VALID_GRADES
from ml.preprocessing.fundus import PreprocessingConfig, load_preprocessing_config
from ml.preprocessing.isolation import assert_external_isolation
from ml.training.dataset import load_manifest_rows, resolve_manifest_paths
from ml.training.model import load_model_checkpoint
from ml.training.transforms import build_eval_transform

EXTERNAL_DATASET_NOTES: dict[str, dict[str, str]] = {
    "idrid": {
        "display_name": "IDRiD (Indian Diabetic Retinopathy Image Dataset)",
        "label_mapping": (
            "IDRiD 'Retinopathy grade' uses the 5-level ICDR scale (0=No DR, 1=Mild, "
            "2=Moderate, 3=Severe, 4=Proliferative DR), mapping 1:1 to APTOS grades 0-4. "
            "Macular edema risk grades (0-2) are ignored for DR severity evaluation."
        ),
        "domain_shift_notes": (
            "Captured with a Kowa VX-10 alpha fundus camera at 4288x2848 resolution in an "
            "Indian clinic cohort; higher uniform resolution and different field-of-view "
            "color balance compared to APTOS's multi-camera Aravind clinic images."
        ),
    },
    "messidor2": {
        "display_name": "Messidor-2 (Adjudicated ICDR Grades)",
        "label_mapping": (
            "Messidor-2 adjudicated grades (Krause et al. / Google Brain CSV) use the 5-level "
            "ICDR scale (0-4), mapping 1:1 to APTOS grades 0-4. Images marked ungradable "
            "(adjudicated_gradable == 0 or missing grade) are excluded and logged transparently."
        ),
        "domain_shift_notes": (
            "Acquired in French ophthalmology departments (Topcon TRC NW6 non-mydriatic camera, "
            "45-degree FOV, macula-centered); distinct camera optics, ethnic distribution, and "
            "grading protocol relative to APTOS 2019."
        ),
    },
}


def _find_column(columns: list[str], candidates: tuple[str, ...]) -> str | None:
    lower_map = {c.strip().lower(): c for c in columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def _index_directory_images(images_dir: Path) -> dict[str, Path]:
    index: dict[str, Path] = {}
    for path in sorted(images_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            index.setdefault(path.name, path)
            index.setdefault(path.stem, path)
    return index


def load_external_dataset_rows(
    dataset_name: str,
    csv_path: str | Path,
    images_dir: str | Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Parse IDRiD or Messidor-2 labels with transparent exclusion accounting."""
    key = dataset_name.lower().strip()
    if key not in EXTERNAL_DATASET_NOTES:
        raise ValueError(f"Unsupported external dataset '{dataset_name}'; expected 'idrid' or 'messidor2'.")

    csv_file = Path(csv_path)
    img_root = Path(images_dir)
    if not csv_file.is_file() or not img_root.is_dir():
        raise FileNotFoundError(f"External dataset files missing: csv={csv_file}, images_dir={img_root}")

    img_index = _index_directory_images(img_root)

    with csv_file.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        cols = list(reader.fieldnames or [])
        id_col = _find_column(
            cols, ("Image name", "image_id", "id_code", "image", "filename", "Image")
        )
        grade_col = _find_column(
            cols,
            (
                "Retinopathy grade",
                "adjudicated_dr_grade",
                "diagnosis",
                "dr_grade",
                "grade",
            ),
        )
        gradable_col = _find_column(cols, ("adjudicated_gradable", "gradable"))

        if id_col is None or grade_col is None:
            raise ValueError(
                f"Could not locate image ID and DR grade columns in {csv_file}; found {cols}"
            )

        rows: list[dict[str, Any]] = []
        excluded_ungradable = 0
        excluded_invalid_label = 0
        excluded_missing_file = 0
        total_csv_rows = 0

        for raw in reader:
            total_csv_rows += 1
            raw_id = (raw.get(id_col) or "").strip()
            if not raw_id:
                excluded_invalid_label += 1
                continue

            if gradable_col is not None:
                grad_val = (raw.get(gradable_col) or "").strip()
                if grad_val in {"0", "0.0", "false", "False"}:
                    excluded_ungradable += 1
                    continue

            raw_grade = (raw.get(grade_col) or "").strip()
            try:
                g_float = float(raw_grade)
                grade = int(g_float)
                if grade != g_float or grade not in VALID_GRADES:
                    raise ValueError("grade outside 0..4")
            except ValueError:
                excluded_invalid_label += 1
                continue

            img_path = img_index.get(raw_id) or img_index.get(Path(raw_id).stem)
            if img_path is None:
                excluded_missing_file += 1
                continue

            rows.append(
                {
                    "id_code": Path(raw_id).stem,
                    "diagnosis": grade,
                    "image_path": str(img_path),
                }
            )

    accounting = {
        "csv_total_rows": total_csv_rows,
        "usable_labelled_images": len(rows),
        "excluded_ungradable": excluded_ungradable,
        "excluded_invalid_or_missing_label": excluded_invalid_label,
        "excluded_missing_image_file": excluded_missing_file,
        "id_column_used": id_col,
        "grade_column_used": grade_col,
        "gradable_column_used": gradable_col,
    }
    return rows, accounting


class _ExternalImageDataset(Dataset):
    """Simple read-only Dataset for external validation images."""

    def __init__(self, rows: list[dict[str, Any]], transform) -> None:
        self.rows = rows
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        path = Path(row["image_path"])
        try:
            with Image.open(path) as img:
                img.load()
                rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise ValueError(f"Corrupt external image {path}: {exc}") from exc
        return {
            "image": self.transform(rgb),
            "label": torch.tensor(int(row["diagnosis"]), dtype=torch.long),
            "id_code": row["id_code"],
        }


def evaluate_external_dataset(
    *,
    dataset_name: str,
    checkpoint_path: str | Path,
    csv_path: str | Path | None,
    images_dir: str | Path | None,
    output_dir: str | Path = "artifacts/evaluation/external",
    internal_manifest_dir: str | Path | None = None,
    preprocessing_config_path: str | Path = "configs/preprocessing.yaml",
    batch_size: int = 32,
    num_workers: int = 0,
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Evaluate a frozen checkpoint independently on IDRiD or Messidor-2.

    If ``csv_path`` or ``images_dir`` is missing/unavailable, writes an honest
    ``status: "unavailable"`` report instead of fabricating metrics.
    """
    key = dataset_name.lower().strip()
    meta_notes = EXTERNAL_DATASET_NOTES[key]
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / f"{key}_evaluation_report.json"

    if (
        csv_path is None
        or images_dir is None
        or not Path(csv_path).is_file()
        or not Path(images_dir).is_dir()
    ):
        unavailable_report = {
            "dataset_key": key,
            "dataset_name": meta_notes["display_name"],
            "status": "unavailable",
            "reason": (
                f"External dataset files not accessible at csv_path={csv_path}, "
                f"images_dir={images_dir}. Evaluation skipped honestly without fabricating results."
            ),
            "label_mapping": meta_notes["label_mapping"],
            "domain_shift_notes": meta_notes["domain_shift_notes"],
        }
        report_path.write_text(json.dumps(unavailable_report, indent=2), encoding="utf-8")
        return unavailable_report

    rows, accounting = load_external_dataset_rows(key, csv_path=csv_path, images_dir=images_dir)
    if not rows:
        raise ValueError(f"No usable images found for external dataset '{key}' in {csv_path}")

    # Verify zero ID/byte overlap against internal APTOS splits if manifests are supplied.
    isolation_checked = False
    if internal_manifest_dir is not None and Path(internal_manifest_dir).is_dir():
        try:
            mp = resolve_manifest_paths(internal_manifest_dir)
            internal_rows = (
                load_manifest_rows(mp["train"])
                + load_manifest_rows(mp["val"])
                + load_manifest_rows(mp["test"])
            )
            ext_ids = {r["id_code"] for r in rows}
            ext_shas = {
                hashlib.sha256(Path(r["image_path"]).read_bytes()).hexdigest() for r in rows
            }
            assert_external_isolation(internal_rows, external_ids=ext_ids, external_sha256s=ext_shas)
            isolation_checked = True
        except FileNotFoundError:
            isolation_checked = False

    resolved_device = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    model, payload = load_model_checkpoint(checkpoint_path, map_location=resolved_device)

    saved_prep = payload.get("extra_metadata", {}).get("preprocessing_config")
    if isinstance(saved_prep, dict):
        prep_cfg = PreprocessingConfig(**saved_prep)
    elif Path(preprocessing_config_path).is_file():
        prep_cfg = load_preprocessing_config(preprocessing_config_path)
    else:
        prep_cfg = PreprocessingConfig(target_size=model.config.image_size)

    eval_tf = build_eval_transform(
        preprocessing_config=prep_cfg,
        normalization_mean=model.config.normalization_mean,
        normalization_std=model.config.normalization_std,
    )

    ds = _ExternalImageDataset(rows, transform=eval_tf)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    metrics = evaluate_model_on_loader(model, loader, resolved_device)

    cm_path = out_dir / f"{key}_confusion_matrix.png"
    plot_confusion_matrix(
        metrics["confusion_matrix"],
        cm_path,
        title=f"External Validation: {meta_notes['display_name']}",
    )

    report = {
        "dataset_key": key,
        "dataset_name": meta_notes["display_name"],
        "status": "evaluated",
        "independent_of_training_and_tuning": True,
        "internal_overlap_checked": isolation_checked,
        "checkpoint_path": str(checkpoint_path),
        "accounting": accounting,
        "label_mapping": meta_notes["label_mapping"],
        "domain_shift_notes": meta_notes["domain_shift_notes"],
        "metrics": metrics,
        "artifacts": {
            "report_json": str(report_path),
            "confusion_matrix_png": str(cm_path),
        },
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
