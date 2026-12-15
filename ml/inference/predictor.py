"""Phase 6 & 7: Unified RetinaGuard inference service with quality, uncertainty, and Grad-CAM.

Loads the frozen EfficientNet-B0 checkpoint once and serves single-image
screening predictions combining:
1. Non-blocking OpenCV image quality warnings (blur, exposure, circular FOV).
2. Shared deterministic OpenCV preprocessing (identical to training).
3. Five-class DR probabilities and predicted grade (0-4).
4. Confidence & predictive-entropy uncertainty warnings.
5. Grad-CAM visual overlay encoded as PNG base64 data URI.
6. Explicit non-clinical educational screening disclaimer.
"""

from __future__ import annotations

import base64
import io
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError

from ml.explainability.gradcam import EfficientNetGradCAM, overlay_gradcam_on_image
from ml.preprocessing.fundus import PreprocessingConfig, load_preprocessing_config
from ml.preprocessing.quality import (
    QualityThresholds,
    assess_image_quality,
    load_quality_thresholds,
)
from ml.training.model import (
    DR_GRADE_NAMES,
    ModelConfig,
    RetinaGuardEfficientNet,
    build_model,
    load_model_checkpoint,
)
from ml.training.transforms import build_eval_transform

EDUCATIONAL_DISCLAIMER = (
    "RetinaGuard is an educational and research screening prototype only. "
    "It is NOT a clinically validated diagnostic system and must not be used "
    "for medical diagnosis, treatment decisions, or patient care."
)

GRADE_INTERPRETATIONS: dict[int, str] = {
    0: "No Diabetic Retinopathy detected by the prototype model.",
    1: "Mild Non-Proliferative Diabetic Retinopathy indicators detected.",
    2: "Moderate Non-Proliferative Diabetic Retinopathy indicators detected.",
    3: "Severe Non-Proliferative Diabetic Retinopathy indicators detected.",
    4: "Proliferative Diabetic Retinopathy indicators detected.",
}


def _rgb_to_png_data_uri(image_rgb: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(image_rgb, mode="RGB").save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


class RetinaGuardPredictor:
    """Singleton-friendly inference wrapper for FastAPI and CLI screening."""

    def __init__(
        self,
        *,
        checkpoint_path: str | Path | None = None,
        preprocessing_config_path: str | Path = "configs/preprocessing.yaml",
        low_confidence_threshold: float = 0.60,
        high_entropy_threshold: float = 1.05,
        device: str | torch.device | None = None,
        allow_untrained_fallback: bool = False,
    ) -> None:
        self.device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.low_confidence_threshold = float(low_confidence_threshold)
        self.high_entropy_threshold = float(high_entropy_threshold)
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self.model_loaded_from_checkpoint = False
        self.checkpoint_metadata: dict[str, Any] = {}

        if self.checkpoint_path is not None and self.checkpoint_path.is_file():
            self.model, payload = load_model_checkpoint(
                self.checkpoint_path, map_location=self.device
            )
            self.model_loaded_from_checkpoint = True
            self.checkpoint_metadata = {
                "checkpoint_path": str(self.checkpoint_path),
                "epoch": payload.get("epoch"),
                "metrics": payload.get("metrics", {}),
            }
            saved_prep = payload.get("extra_metadata", {}).get("preprocessing_config")
            if isinstance(saved_prep, dict):
                self.prep_cfg = PreprocessingConfig(**saved_prep)
            elif Path(preprocessing_config_path).is_file():
                self.prep_cfg = load_preprocessing_config(preprocessing_config_path)
            else:
                self.prep_cfg = PreprocessingConfig(target_size=self.model.config.image_size)
        elif allow_untrained_fallback:
            self.model = build_model(ModelConfig(pretrained=False)).to(self.device)
            self.model.eval()
            self.prep_cfg = (
                load_preprocessing_config(preprocessing_config_path)
                if Path(preprocessing_config_path).is_file()
                else PreprocessingConfig()
            )
            self.checkpoint_metadata = {
                "checkpoint_path": None,
                "warning": "Untrained fallback weights active (demo/test mode only — train in Colab first).",
            }
        else:
            raise FileNotFoundError(
                f"Trained model checkpoint not found at '{checkpoint_path}'. "
                "Place the Colab-trained checkpoint in artifacts/selected_model/final_efficientnet_b0.pt "
                "or set RETINAGUARD_CHECKPOINT_PATH."
            )

        self.quality_thresholds: QualityThresholds = (
            load_quality_thresholds(preprocessing_config_path)
            if Path(preprocessing_config_path).is_file()
            else QualityThresholds()
        )
        self.eval_transform = build_eval_transform(
            preprocessing_config=self.prep_cfg,
            normalization_mean=self.model.config.normalization_mean,
            normalization_std=self.model.config.normalization_std,
        )

    def decode_image_bytes(self, image_bytes: bytes) -> np.ndarray:
        """Decode raw uploaded bytes into an RGB uint8 NumPy array."""
        if not image_bytes:
            raise ValueError("Uploaded image payload is empty.")
        try:
            with Image.open(io.BytesIO(image_bytes)) as img:
                img.load()
                return np.asarray(img.convert("RGB"), dtype=np.uint8)
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise ValueError(f"Invalid or corrupted image file: {exc}") from exc

    def predict_rgb(
        self,
        image_rgb: np.ndarray,
        *,
        include_gradcam: bool = True,
        target_class: int | None = None,
    ) -> dict[str, Any]:
        """Run quality checks, EfficientNet-B0 grading, uncertainty analysis, and Grad-CAM."""
        quality_report = assess_image_quality(
            image_rgb,
            thresholds=self.quality_thresholds,
            border_threshold=self.prep_cfg.border_threshold,
        )
        preprocessed_rgb = self.eval_transform.preprocess_rgb(image_rgb)
        tensor = self.eval_transform(image_rgb).unsqueeze(0).to(self.device)

        gradcam_data_uri: str | None = None
        if include_gradcam:
            with EfficientNetGradCAM(self.model) as cam_engine:
                heatmap_01, cam_class, probs_np = cam_engine.generate(
                    tensor,
                    target_class=target_class,
                    output_size=(preprocessed_rgb.shape[0], preprocessed_rgb.shape[1]),
                )
            overlay_rgb = overlay_gradcam_on_image(preprocessed_rgb, heatmap_01, alpha=0.42)
            gradcam_data_uri = _rgb_to_png_data_uri(overlay_rgb)
        else:
            with torch.no_grad():
                probs_np = self.model.predict_proba(tensor)[0].detach().cpu().numpy().astype(np.float64)
            cam_class = int(np.argmax(probs_np))

        # Ensure finite, strictly normalized probabilities.
        if not np.all(np.isfinite(probs_np)):
            raise RuntimeError("Model produced non-finite probability values.")
        probs_np = np.clip(probs_np, 0.0, 1.0)
        probs_np = probs_np / float(np.sum(probs_np))

        pred_grade = int(np.argmax(probs_np))
        confidence = float(probs_np[pred_grade])
        entropy = float(-np.sum(probs_np * np.log(np.clip(probs_np, 1e-12, 1.0))))
        max_entropy = math.log(len(probs_np))

        low_conf = confidence < self.low_confidence_threshold
        high_ent = entropy > self.high_entropy_threshold
        is_uncertain = low_conf or high_ent

        uncertainty_reasons: list[str] = []
        if low_conf:
            uncertainty_reasons.append(
                f"Top-class confidence ({confidence:.1%}) is below threshold ({self.low_confidence_threshold:.0%})."
            )
        if high_ent:
            uncertainty_reasons.append(
                f"Predictive entropy ({entropy:.2f} / {max_entropy:.2f}) indicates spread across multiple grades."
            )

        probabilities = [
            {
                "grade": g,
                "label": DR_GRADE_NAMES[g],
                "probability": round(float(probs_np[g]), 6),
            }
            for g in range(5)
        ]

        return {
            "predicted_grade": pred_grade,
            "predicted_label": DR_GRADE_NAMES[pred_grade],
            "interpretation": GRADE_INTERPRETATIONS[pred_grade],
            "confidence": round(confidence, 6),
            "probabilities": probabilities,
            "uncertainty": {
                "is_uncertain": is_uncertain,
                "low_confidence": low_conf,
                "high_entropy": high_ent,
                "entropy": round(entropy, 4),
                "max_entropy": round(max_entropy, 4),
                "reasons": uncertainty_reasons,
            },
            "quality": quality_report.to_dict(),
            "explainability": {
                "method": "Grad-CAM (EfficientNet-B0 features[-1])",
                "target_class": cam_class,
                "preprocessed_image_data_uri": _rgb_to_png_data_uri(preprocessed_rgb),
                "gradcam_overlay_data_uri": gradcam_data_uri,
                "limitation_note": (
                    "Grad-CAM highlights coarse spatial regions that influenced the model's "
                    "score; it does not prove clinical lesion localization or diagnostic accuracy."
                ),
            },
            "model_info": {
                "architecture": self.model.config.architecture,
                "trained_checkpoint_loaded": self.model_loaded_from_checkpoint,
                "device": str(self.device),
                **self.checkpoint_metadata,
            },
            "disclaimer": EDUCATIONAL_DISCLAIMER,
        }

    def predict_bytes(
        self,
        image_bytes: bytes,
        *,
        include_gradcam: bool = True,
        target_class: int | None = None,
    ) -> dict[str, Any]:
        """Decode image bytes and execute the full screening pipeline."""
        rgb = self.decode_image_bytes(image_bytes)
        return self.predict_rgb(rgb, include_gradcam=include_gradcam, target_class=target_class)
