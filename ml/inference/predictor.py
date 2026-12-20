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
import ctypes
import gc
import io
import math
import os
import sys
import threading
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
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

DEFAULT_MODEL_CONFIG_PATH = "configs/model_training.yaml"
DEFAULT_LOW_CONFIDENCE_THRESHOLD = 0.60
DEFAULT_HIGH_ENTROPY_THRESHOLD = 1.05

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


def _load_yaml_inference_thresholds(
    model_config_path: str | Path,
) -> dict[str, float]:
    """Read inference uncertainty thresholds from ``configs/model_training.yaml``."""
    path = Path(model_config_path)
    if not path.is_file():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    inf_sec = data.get("inference", {})
    if not isinstance(inf_sec, dict):
        return {}
    out: dict[str, float] = {}
    for key in ("low_confidence_threshold", "high_entropy_threshold"):
        if inf_sec.get(key) is not None:
            out[key] = float(inf_sec[key])
    return out


def _extract_checkpoint_inference_thresholds(
    checkpoint_payload: dict[str, Any] | None,
) -> dict[str, float]:
    """Read optional inference thresholds stored inside checkpoint ``extra_metadata``."""
    if not isinstance(checkpoint_payload, dict):
        return {}
    extra = checkpoint_payload.get("extra_metadata", {})
    if not isinstance(extra, dict):
        return {}
    inf_sec = extra.get("inference", {})
    out: dict[str, float] = {}
    for key in ("low_confidence_threshold", "high_entropy_threshold"):
        if isinstance(inf_sec, dict) and inf_sec.get(key) is not None:
            out[key] = float(inf_sec[key])
        elif extra.get(key) is not None:
            out[key] = float(extra[key])
    return out


def _resolve_uncertainty_thresholds(
    *,
    low_confidence_threshold: float | None,
    high_entropy_threshold: float | None,
    model_config_path: str | Path,
    checkpoint_payload: dict[str, Any] | None = None,
) -> tuple[float, float]:
    """Resolve uncertainty thresholds using explicit, documented precedence.

    Precedence (highest to lowest):
    1. Explicit constructor argument (``low_confidence_threshold`` / ``high_entropy_threshold``).
    2. Environment variable override (``RETINAGUARD_LOW_CONFIDENCE_THRESHOLD`` /
       ``RETINAGUARD_HIGH_ENTROPY_THRESHOLD``).
    3. Checkpoint metadata (``extra_metadata.inference`` or ``extra_metadata``).
    4. Model YAML configuration (``configs/model_training.yaml`` ``inference`` section).
    5. Built-in defaults (``0.60`` / ``1.05``).
    """
    yaml_vals = _load_yaml_inference_thresholds(model_config_path)
    ckpt_vals = _extract_checkpoint_inference_thresholds(checkpoint_payload)

    def _pick(
        explicit: float | None,
        env_var: str,
        key: str,
        default: float,
    ) -> float:
        if explicit is not None:
            return float(explicit)
        env_raw = os.environ.get(env_var)
        if env_raw is not None and env_raw.strip() != "":
            return float(env_raw.strip())
        if key in ckpt_vals:
            return ckpt_vals[key]
        if key in yaml_vals:
            return yaml_vals[key]
        return default

    low_conf = _pick(
        low_confidence_threshold,
        "RETINAGUARD_LOW_CONFIDENCE_THRESHOLD",
        "low_confidence_threshold",
        DEFAULT_LOW_CONFIDENCE_THRESHOLD,
    )
    high_ent = _pick(
        high_entropy_threshold,
        "RETINAGUARD_HIGH_ENTROPY_THRESHOLD",
        "high_entropy_threshold",
        DEFAULT_HIGH_ENTROPY_THRESHOLD,
    )
    if not (math.isfinite(low_conf) and 0.0 < low_conf <= 1.0):
        raise ValueError(
            f"low_confidence_threshold must be finite and in (0, 1], got {low_conf}."
        )
    if not (math.isfinite(high_ent) and high_ent > 0.0):
        raise ValueError(
            f"high_entropy_threshold must be finite and > 0, got {high_ent}."
        )
    return low_conf, high_ent


def _reclaim_process_memory() -> None:
    """Trigger Python GC and (on Linux) best-effort glibc malloc_trim to bound RSS."""
    gc.collect()
    if sys.platform == "linux":
        try:
            libc = ctypes.CDLL("libc.so.6")
            libc.malloc_trim(0)
        except Exception:
            pass


def _rgb_to_png_data_uri(image_rgb: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(image_rgb, mode="RGB").save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


class RetinaGuardPredictor:
    """Singleton-friendly, thread-safe inference wrapper for FastAPI and CLI screening."""

    def __init__(
        self,
        *,
        checkpoint_path: str | Path | None = None,
        preprocessing_config_path: str | Path = "configs/preprocessing.yaml",
        model_config_path: str | Path = DEFAULT_MODEL_CONFIG_PATH,
        low_confidence_threshold: float | None = None,
        high_entropy_threshold: float | None = None,
        device: str | torch.device | None = None,
        allow_untrained_fallback: bool = False,
    ) -> None:
        self.device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self.model_loaded_from_checkpoint = False
        self.checkpoint_metadata: dict[str, Any] = {}
        self._inference_lock = threading.Lock()
        # Serialize the complete bytes-to-result pipeline, including decode and preprocessing.
        self._request_lock = threading.Lock()
        raw_max_pixels = (os.environ.get("RETINAGUARD_MAX_IMAGE_PIXELS") or "8000000").strip()
        try:
            self.max_image_pixels = int(raw_max_pixels)
        except ValueError as exc:
            raise RuntimeError("RETINAGUARD_MAX_IMAGE_PIXELS must be a positive integer.") from exc
        if self.max_image_pixels < 1:
            raise RuntimeError("RETINAGUARD_MAX_IMAGE_PIXELS must be a positive integer.")
        checkpoint_payload: dict[str, Any] | None = None

        if self.checkpoint_path is not None and self.checkpoint_path.is_file():
            self.model, payload = load_model_checkpoint(
                self.checkpoint_path, map_location=self.device
            )
            checkpoint_payload = payload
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

        (
            self.low_confidence_threshold,
            self.high_entropy_threshold,
        ) = _resolve_uncertainty_thresholds(
            low_confidence_threshold=low_confidence_threshold,
            high_entropy_threshold=high_entropy_threshold,
            model_config_path=model_config_path,
            checkpoint_payload=checkpoint_payload,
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
        # Tensor-only transform reusing the exact same normalization stats after a
        # single OpenCV preprocessing pass so preprocess_fundus_image() never runs twice.
        self._tensor_transform = build_eval_transform(
            preprocessing_config=self.prep_cfg,
            normalization_mean=self.model.config.normalization_mean,
            normalization_std=self.model.config.normalization_std,
            skip_opencv_preprocessing=True,
        )

    def decode_image_bytes(self, image_bytes: bytes) -> np.ndarray:
        """Decode raw uploaded bytes into an RGB uint8 NumPy array."""
        if not image_bytes:
            raise ValueError("Uploaded image payload is empty.")
        try:
            with Image.open(io.BytesIO(image_bytes)) as img:
                width, height = img.size
                pixel_count = int(width) * int(height)
                if width < 1 or height < 1:
                    raise ValueError("Uploaded image has invalid dimensions.")
                if pixel_count > self.max_image_pixels:
                    raise ValueError(
                        f"Image dimensions ({width}x{height}) exceed the maximum supported "
                        f"size of {self.max_image_pixels:,} pixels."
                    )
                # Reject excessive decoded images before PIL allocates the full raster.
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
        # Execute deterministic OpenCV preprocessing exactly once, then convert
        # the already-preprocessed 224x224 RGB image directly to a normalized tensor.
        preprocessed_rgb = self.eval_transform.preprocess_rgb(image_rgb)
        tensor = self._tensor_transform(preprocessed_rgb).unsqueeze(0).to(self.device)

        gradcam_data_uri: str | None = None
        heatmap_01: np.ndarray | None = None

        # Serialize shared model forward/backward and Grad-CAM hook registration so
        # concurrent requests cannot interfere with hooks or gradients. Context managers
        # guarantee both hooks and the lock are always released on exceptions.
        with self._inference_lock:
            if include_gradcam:
                with EfficientNetGradCAM(self.model) as cam_engine:
                    heatmap_01, cam_class, probs_np = cam_engine.generate(
                        tensor,
                        target_class=target_class,
                        output_size=(preprocessed_rgb.shape[0], preprocessed_rgb.shape[1]),
                    )
            else:
                with torch.no_grad():
                    probs_np = (
                        self.model.predict_proba(tensor)[0]
                        .detach()
                        .cpu()
                        .numpy()
                        .astype(np.float64)
                    )
                cam_class = int(np.argmax(probs_np))

        if include_gradcam and heatmap_01 is not None:
            overlay_rgb = overlay_gradcam_on_image(preprocessed_rgb, heatmap_01, alpha=0.42)
            gradcam_data_uri = _rgb_to_png_data_uri(overlay_rgb)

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
        with self._request_lock:
            rgb = self.decode_image_bytes(image_bytes)
            try:
                return self.predict_rgb(
                    rgb,
                    include_gradcam=include_gradcam,
                    target_class=target_class,
                )
            finally:
                # Do not keep a full-resolution RGB array alive while the next request starts.
                del rgb
                _reclaim_process_memory()
