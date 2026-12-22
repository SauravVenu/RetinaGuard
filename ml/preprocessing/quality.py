"""Non-blocking OpenCV image-quality heuristics for retinal fundus images.

Evaluates blur (Laplacian variance), brightness/exposure (mean luminance plus
dark/bright clipping ratios), and circular fundus visibility (FOV coverage and
contour circularity). Always sets ``allow_grading=True`` so poor-quality inputs
surface transparent warnings without hard-rejecting educational screening runs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from ml.preprocessing.fundus import compute_fundus_mask, validate_rgb_image


@dataclass(frozen=True)
class QualityThresholds:
    """Configurable thresholds for non-blocking fundus image quality warnings."""

    min_laplacian_variance: float = 45.0
    min_mean_brightness: float = 35.0
    max_mean_brightness: float = 215.0
    max_dark_pixel_ratio: float = 0.35
    max_bright_pixel_ratio: float = 0.25
    min_fov_area_ratio: float = 0.20
    max_fov_area_ratio: float = 0.98
    min_circularity: float = 0.45


@dataclass(frozen=True)
class QualityWarning:
    """Single actionable image-quality warning emitted by OpenCV heuristics."""

    code: str
    severity: str
    message: str
    value: float
    threshold: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
            "value": round(float(self.value), 4),
            "threshold": round(float(self.threshold), 4),
        }


@dataclass(frozen=True)
class QualityReport:
    """Structured non-blocking quality assessment report (JSON-serializable)."""

    passed: bool
    allow_grading: bool
    warnings: list[QualityWarning]
    metrics: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "allow_grading": self.allow_grading,
            "warnings": [w.to_dict() for w in self.warnings],
            "metrics": {k: round(float(v), 4) for k, v in self.metrics.items()},
        }


def load_quality_thresholds(
    config_path: str | Path = "configs/preprocessing.yaml",
) -> QualityThresholds:
    """Load ``QualityThresholds`` from the ``quality`` section of a YAML config."""
    path = Path(config_path)
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    section: dict[str, Any] = data.get("quality", data)
    return QualityThresholds(
        min_laplacian_variance=float(section.get("min_laplacian_variance", 45.0)),
        min_mean_brightness=float(section.get("min_mean_brightness", 35.0)),
        max_mean_brightness=float(section.get("max_mean_brightness", 215.0)),
        max_dark_pixel_ratio=float(section.get("max_dark_pixel_ratio", 0.35)),
        max_bright_pixel_ratio=float(section.get("max_bright_pixel_ratio", 0.25)),
        min_fov_area_ratio=float(section.get("min_fov_area_ratio", 0.20)),
        max_fov_area_ratio=float(section.get("max_fov_area_ratio", 0.98)),
        min_circularity=float(section.get("min_circularity", 0.45)),
    )


def _largest_contour_circularity(mask: np.ndarray) -> float:
    """Compute circularity (4 * pi * area / perimeter^2) of the largest mask contour."""
    mask_u8 = mask.astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0
    largest = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(largest))
    perimeter = float(cv2.arcLength(largest, True))
    if area <= 0.0 or perimeter <= 0.0:
        return 0.0
    return min(1.0, (4.0 * math.pi * area) / (perimeter * perimeter))


def assess_image_quality(
    image_rgb: np.ndarray,
    thresholds: QualityThresholds | None = None,
    border_threshold: int = 10,
) -> QualityReport:
    """Evaluate fundus image quality using fast, non-blocking OpenCV heuristics.

    Checks performed inside the detected fundus foreground mask (falling back
    cleanly to the full frame if no fundus disc is visible):
    1. **Fundus visibility / FOV:** foreground area ratio and contour circularity.
    2. **Blur:** Laplacian variance inside the fundus region.
    3. **Brightness & exposure:** mean luminance, dark-clipping ratio (< 25),
       and bright-clipping ratio (> 240).

    Never rejects an image solely because of heuristic warnings: ``allow_grading``
    is always ``True`` so downstream DR grading and Grad-CAM remain available
    alongside transparent quality alerts.
    """
    th = thresholds or QualityThresholds()
    img = validate_rgb_image(image_rgb)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    mask = compute_fundus_mask(img, border_threshold=border_threshold)
    total_pixels = int(gray.size)
    mask_pixels = int(np.count_nonzero(mask))
    fov_area_ratio = mask_pixels / total_pixels if total_pixels > 0 else 0.0
    circularity = _largest_contour_circularity(mask) if mask_pixels > 0 else 0.0

    # Restrict blur and exposure checks to the retinal region when visible so
    # black outer margins do not artificially lower brightness or sharpness.
    region_mask = mask if mask_pixels >= 64 else np.ones_like(mask, dtype=bool)
    region_pixels = gray[region_mask]

    # float32 preserves the warning metric while using half the scratch memory of CV_64F.
    laplacian = cv2.Laplacian(gray, cv2.CV_32F)
    laplacian_variance = float(np.var(laplacian[region_mask]))

    mean_brightness = float(np.mean(region_pixels))
    dark_pixel_ratio = float(np.mean(region_pixels < 25))
    bright_pixel_ratio = float(np.mean(region_pixels > 240))

    warnings: list[QualityWarning] = []

    # 1. Fundus visibility / FOV checks
    if fov_area_ratio < th.min_fov_area_ratio:
        warnings.append(
            QualityWarning(
                code="LOW_FUNDUS_FOV",
                severity="warning",
                message=(
                    "Retinal field of view covers too little of the frame; "
                    "the image may be mostly dark, blank, or severely cropped."
                ),
                value=fov_area_ratio,
                threshold=th.min_fov_area_ratio,
            )
        )
    elif fov_area_ratio > th.max_fov_area_ratio or circularity < th.min_circularity:
        warnings.append(
            QualityWarning(
                code="NON_CIRCULAR_FOV",
                severity="warning",
                message=(
                    "Expected circular retinal fundus boundary was not clearly detected; "
                    "verify that this is a retinal fundus photograph."
                ),
                value=circularity if circularity < th.min_circularity else fov_area_ratio,
                threshold=th.min_circularity if circularity < th.min_circularity else th.max_fov_area_ratio,
            )
        )

    # 2. Blur check
    if laplacian_variance < th.min_laplacian_variance:
        warnings.append(
            QualityWarning(
                code="BLURRY_IMAGE",
                severity="warning",
                message=(
                    "Image appears out of focus or blurry (low Laplacian variance); "
                    "fine lesions such as microaneurysms may be harder to detect."
                ),
                value=laplacian_variance,
                threshold=th.min_laplacian_variance,
            )
        )

    # 3. Brightness & exposure checks
    if mean_brightness < th.min_mean_brightness or dark_pixel_ratio > th.max_dark_pixel_ratio:
        warnings.append(
            QualityWarning(
                code="UNDEREXPOSED_IMAGE",
                severity="warning",
                message=(
                    "Image appears underexposed or excessively dark inside the retinal field; "
                    "interpret grading with caution."
                ),
                value=mean_brightness if mean_brightness < th.min_mean_brightness else dark_pixel_ratio,
                threshold=(
                    th.min_mean_brightness
                    if mean_brightness < th.min_mean_brightness
                    else th.max_dark_pixel_ratio
                ),
            )
        )

    if mean_brightness > th.max_mean_brightness or bright_pixel_ratio > th.max_bright_pixel_ratio:
        warnings.append(
            QualityWarning(
                code="OVEREXPOSED_IMAGE",
                severity="warning",
                message=(
                    "Image appears overexposed or glare-saturated inside the retinal field; "
                    "bright artifacts can resemble exudates."
                ),
                value=mean_brightness if mean_brightness > th.max_mean_brightness else bright_pixel_ratio,
                threshold=(
                    th.max_mean_brightness
                    if mean_brightness > th.max_mean_brightness
                    else th.max_bright_pixel_ratio
                ),
            )
        )

    metrics = {
        "laplacian_variance": laplacian_variance,
        "mean_brightness": mean_brightness,
        "dark_pixel_ratio": dark_pixel_ratio,
        "bright_pixel_ratio": bright_pixel_ratio,
        "fov_area_ratio": fov_area_ratio,
        "fov_circularity": circularity,
    }
    return QualityReport(
        passed=(len(warnings) == 0),
        allow_grading=True,  # Non-blocking policy: always warn, never reject solely on heuristics.
        warnings=warnings,
        metrics=metrics,
    )
