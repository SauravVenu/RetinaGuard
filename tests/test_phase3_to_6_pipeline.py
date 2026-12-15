"""Phase 3-6 tests: training/resume, internal & external eval, Grad-CAM, selection, Notebook 03."""

from __future__ import annotations

import ast
import io
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from PIL import Image

from ml.evaluation.evaluator import evaluate_internal_test
from ml.evaluation.external import evaluate_external_dataset
from ml.evaluation.metrics import (
    compute_classification_metrics,
    compute_quadratic_weighted_kappa,
)
from ml.evaluation.model_selection import select_final_model
from ml.explainability.gradcam import (
    EfficientNetGradCAM,
    overlay_gradcam_on_image,
    save_gradcam_comparison,
)
from ml.preprocessing.fundus import PreprocessingConfig
from ml.training.model import ModelConfig, load_model_checkpoint
from ml.training.trainer import TrainingConfig, train_efficientnet
from ml.training.transforms import build_eval_transform


def _synthetic_fundus_rgb(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.zeros((160, 200, 3), dtype=np.uint8)
    cv2.circle(img, (100, 80), 65, (155, 92, 48), -1)
    cx = 80 + int(rng.integers(-20, 20))
    cy = 80 + int(rng.integers(-15, 15))
    cv2.circle(img, (cx, cy), 12, (240, 222, 150), -1)
    cv2.line(img, (cx, cy), (140, 60), (45, 15, 10), 2)
    return img


def _rgb_to_png(rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return buf.getvalue()


def test_metrics_qwk_and_macro_f1_exact_values() -> None:
    y_true = [0, 1, 2, 3, 4, 0, 2]
    y_pred = [0, 1, 2, 3, 4, 0, 2]
    perfect = compute_classification_metrics(y_true, y_pred)
    assert perfect["accuracy"] == 1.0
    assert perfect["balanced_accuracy"] == 1.0
    assert perfect["macro_f1"] == 1.0
    assert perfect["quadratic_weighted_kappa"] == 1.0

    # Off-by-one errors should penalize QWK less than extreme 0-vs-4 errors.
    qwk_near = compute_quadratic_weighted_kappa([0, 1, 2, 3, 4], [1, 1, 2, 3, 3])
    qwk_far = compute_quadratic_weighted_kappa([0, 1, 2, 3, 4], [4, 1, 2, 3, 0])
    assert qwk_near > qwk_far


def test_end_to_end_training_resume_eval_external_gradcam_and_selection(tmp_path: Path) -> None:
    zip_path = tmp_path / "aptos_mini.zip"
    manifest_dir = tmp_path / "manifests"
    manifest_dir.mkdir()

    # Build a 15-image synthetic APTOS ZIP (5 train, 5 val, 5 test covering all grades 0..4).
    with zipfile.ZipFile(zip_path, "w") as zf:
        for split, offset in (("train", 10), ("val", 30), ("test", 50)):
            lines = ["id_code,diagnosis,split,dup_group_id"]
            for g in range(5):
                img_id = f"{split}_g{g}"
                zf.writestr(f"train_images/{img_id}.png", _rgb_to_png(_synthetic_fundus_rgb(offset + g)))
                lines.append(f"{img_id},{g},{split},grp_{img_id}")
            (manifest_dir / f"{split}_ids.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Phase 3: Train 1 epoch, then resume to epoch 2.
    model_cfg = ModelConfig(pretrained=False, image_size=224)
    prep_cfg = PreprocessingConfig(target_size=224)
    ckpt_dir = tmp_path / "ckpts"

    res1 = train_efficientnet(
        source_path=zip_path,
        manifest_dir=manifest_dir,
        model_config=model_cfg,
        training_config=TrainingConfig(
            seed=42, epochs=1, batch_size=5, num_workers=0, mixed_precision=False, early_stopping_patience=3
        ),
        preprocessing_config=prep_cfg,
        output_dir=ckpt_dir,
        device="cpu",
    )
    assert Path(res1["best_checkpoint"]).is_file()
    assert Path(res1["last_checkpoint"]).is_file()
    assert Path(res1["training_history"]).is_file()
    assert Path(res1["validation_report"]).is_file()
    assert Path(res1["validation_confusion_matrix"]).is_file()
    assert res1["epochs_completed"] == 1

    res2 = train_efficientnet(
        source_path=zip_path,
        manifest_dir=manifest_dir,
        model_config=model_cfg,
        training_config=TrainingConfig(
            seed=42, epochs=2, batch_size=5, num_workers=0, mixed_precision=False, early_stopping_patience=3
        ),
        preprocessing_config=prep_cfg,
        output_dir=ckpt_dir,
        resume_from=res1["last_checkpoint"],
        device="cpu",
    )
    assert res2["epochs_completed"] == 2

    # Phase 4A: Internal held-out test evaluation.
    internal = evaluate_internal_test(
        checkpoint_path=res2["best_checkpoint"],
        manifest_dir=manifest_dir,
        source_path=zip_path,
        output_dir=tmp_path / "eval_internal",
        batch_size=5,
        device="cpu",
    )
    assert internal["metrics"]["num_samples"] == 5
    assert Path(internal["artifacts"]["report_json"]).is_file()
    assert Path(internal["artifacts"]["confusion_matrix_png"]).is_file()

    # Phase 4B: Independent external IDRiD (synthetic) + unavailable Messidor-2.
    idrid_dir = tmp_path / "idrid"
    idrid_imgs = idrid_dir / "images"
    idrid_imgs.mkdir(parents=True)
    idrid_lines = ["Image name,Retinopathy grade"]
    for g in range(5):
        img_name = f"IDRiD_{g:02d}"
        (idrid_imgs / f"{img_name}.png").write_bytes(_rgb_to_png(_synthetic_fundus_rgb(900 + g)))
        idrid_lines.append(f"{img_name},{g}")
    idrid_csv = idrid_dir / "labels.csv"
    idrid_csv.write_text("\n".join(idrid_lines) + "\n", encoding="utf-8")

    ext_idrid = evaluate_external_dataset(
        dataset_name="idrid",
        checkpoint_path=res2["best_checkpoint"],
        csv_path=idrid_csv,
        images_dir=idrid_imgs,
        output_dir=tmp_path / "eval_external",
        internal_manifest_dir=manifest_dir,
        batch_size=5,
        device="cpu",
    )
    assert ext_idrid["status"] == "evaluated"
    assert ext_idrid["independent_of_training_and_tuning"] is True
    assert ext_idrid["internal_overlap_checked"] is True
    assert ext_idrid["metrics"]["num_samples"] == 5

    ext_messidor = evaluate_external_dataset(
        dataset_name="messidor2",
        checkpoint_path=res2["best_checkpoint"],
        csv_path=None,
        images_dir=None,
        output_dir=tmp_path / "eval_external",
    )
    assert ext_messidor["status"] == "unavailable"

    # Phase 5: Grad-CAM on reloaded checkpoint.
    model, _ = load_model_checkpoint(res2["best_checkpoint"], map_location="cpu")
    eval_tf = build_eval_transform(preprocessing_config=prep_cfg)
    raw_rgb = _synthetic_fundus_rgb(777)
    prep_rgb = eval_tf.preprocess_rgb(raw_rgb)
    tensor = eval_tf(raw_rgb).unsqueeze(0)

    cam_engine = EfficientNetGradCAM(model)
    with cam_engine:
        hm, pred_cls, probs = cam_engine.generate(tensor)
    assert len(cam_engine._handles) == 0  # Hooks cleanly detached
    assert hm.shape == (224, 224)
    assert float(hm.min()) >= 0.0 and float(hm.max()) <= 1.0
    assert 0 <= pred_cls <= 4
    assert np.isclose(float(np.sum(probs)), 1.0, atol=1e-5)

    overlay = overlay_gradcam_on_image(prep_rgb, hm)
    assert overlay.shape == (224, 224, 3) and overlay.dtype == np.uint8
    saved_panel = save_gradcam_comparison(
        raw_rgb, prep_rgb, overlay, id_code="synth_777", pred_grade=pred_cls, confidence=float(probs[pred_cls]), output_path=tmp_path / "gradcam.png"
    )
    assert saved_panel.is_file() and saved_panel.stat().st_size > 0

    # Phase 6: Final model selection.
    selection = select_final_model(
        candidates=[
            {
                "name": "efficientnet_b0_v1",
                "checkpoint_path": res2["best_checkpoint"],
                "validation_metrics": res2["best_validation_metrics"],
                "internal_test_metrics": internal["metrics"],
                "external_validation_summary": {"idrid": "evaluated", "messidor2": "unavailable"},
            }
        ],
        output_dir=tmp_path / "selected",
    )
    assert Path(selection["frozen_checkpoint"]).is_file()
    assert Path(selection["metadata_path"]).is_file()
    assert selection["candidate_count"] == 1


def test_colab_training_notebook_structure_and_syntax() -> None:
    nb_path = Path("notebooks/03_train_evaluate_gradcam.ipynb")
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    combined = "\n".join("".join(c["source"]) for c in code_cells)
    assert "MOUNT_GOOGLE_DRIVE = False" in combined
    assert "train_efficientnet" in combined
    assert "evaluate_internal_test" in combined
    assert "evaluate_external_dataset" in combined
    assert "EfficientNetGradCAM" in combined
    assert "select_final_model" in combined

    for idx, cell in enumerate(code_cells):
        try:
            ast.parse("".join(cell["source"]))
        except SyntaxError as exc:
            pytest.fail(f"SyntaxError in Notebook 03 cell {idx}: {exc}")
