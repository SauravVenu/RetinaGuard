"""Synthetic-image pytest suite for OpenCV fundus preprocessing & quality warnings.

Verifies deterministic border cropping, illumination/contrast normalization,
exact output shape/dtype, invalid input rejection, and non-blocking image quality
warnings (blur, exposure, circular fundus visibility).
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from ml.preprocessing.fundus import (
    PreprocessingConfig,
    compute_fundus_mask,
    crop_black_borders,
    load_preprocessing_config,
    preprocess_fundus_image,
)
from ml.preprocessing.quality import (
    assess_image_quality,
    load_quality_thresholds,
)


def _make_synthetic_fundus(
    height: int = 400,
    width: int = 560,
    radius: int = 165,
    center_offset: tuple[int, int] = (0, 0),
    brightness: int = 135,
    add_vessels: bool = True,
    blur_ksize: int = 0,
) -> np.ndarray:
    """Create a synthetic RGB retinal fundus image with sharp vessel landmarks."""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    cx = width // 2 + center_offset[0]
    cy = height // 2 + center_offset[1]

    # Warm orange-red retinal disc
    disc_color = (
        int(np.clip(brightness + 25, 0, 255)),
        int(np.clip(brightness * 0.72, 0, 255)),
        int(np.clip(brightness * 0.42, 0, 255)),
    )
    cv2.circle(img, (cx, cy), radius, disc_color, thickness=-1)

    if add_vessels:
        # Optic disc + sharp branching retinal vessels so Laplacian variance is realistic.
        optic_color = (
            int(np.clip(brightness + 75, 0, 255)),
            int(np.clip(brightness + 55, 0, 255)),
            int(np.clip(brightness * 0.85, 0, 255)),
        )
        cv2.circle(img, (cx - radius // 3, cy), max(10, radius // 6), optic_color, thickness=-1)

        vessel_color = (max(0, disc_color[0] - 80), max(0, disc_color[1] - 60), max(0, disc_color[2] - 35))
        for angle_deg in range(-75, 80, 15):
            rad = np.deg2rad(angle_deg)
            x2 = int(cx + np.cos(rad) * radius * 0.85)
            y2 = int(cy + np.sin(rad) * radius * 0.85)
            cv2.line(img, (cx - radius // 3, cy), (x2, y2), vessel_color, thickness=2)
            # Fine secondary branches
            mx, my = (cx + x2) // 2, (cy + y2) // 2
            bx = int(mx + np.cos(rad + 0.5) * radius * 0.25)
            by = int(my + np.sin(rad + 0.5) * radius * 0.25)
            cv2.line(img, (mx, my), (bx, by), vessel_color, thickness=1)

    if blur_ksize > 1:
        k = blur_ksize if blur_ksize % 2 == 1 else blur_ksize + 1
        img = cv2.GaussianBlur(img, (k, k), 0)

    return img


def test_preprocess_crops_black_borders_and_is_deterministic() -> None:
    cfg = load_preprocessing_config("configs/preprocessing.yaml")
    # Off-center fundus surrounded by wide black margins.
    raw = _make_synthetic_fundus(height=420, width=640, radius=130, center_offset=(60, -25))
    raw_fov = float(np.mean(compute_fundus_mask(raw, border_threshold=cfg.border_threshold)))

    cropped = crop_black_borders(raw, border_threshold=cfg.border_threshold)
    assert cropped.shape[0] == cropped.shape[1]  # Square aspect preserved
    cropped_fov = float(np.mean(compute_fundus_mask(cropped, border_threshold=cfg.border_threshold)))
    assert cropped_fov > raw_fov * 1.5

    out1 = preprocess_fundus_image(raw, config=cfg)
    out2 = preprocess_fundus_image(raw, config=cfg)
    assert out1.shape == (224, 224, 3)
    assert out1.dtype == np.uint8
    assert np.array_equal(out1, out2)

    # Confirm all configured normalization modes execute cleanly.
    for method in ("ben_graham_clahe", "clahe", "none"):
        m_cfg = PreprocessingConfig(target_size=224, normalization_method=method)
        m_out = preprocess_fundus_image(raw, config=m_cfg)
        assert m_out.shape == (224, 224, 3) and m_out.dtype == np.uint8


def test_preprocess_rejects_invalid_and_oversized_inputs() -> None:
    with pytest.raises(ValueError, match="3-channel RGB"):
        preprocess_fundus_image(np.zeros((100, 100), dtype=np.uint8))

    with pytest.raises(ValueError, match="zero dimension"):
        preprocess_fundus_image(np.zeros((0, 100, 3), dtype=np.uint8))

    tiny_limit_cfg = PreprocessingConfig(max_input_pixels=100)
    with pytest.raises(ValueError, match="exceeds safety limit"):
        preprocess_fundus_image(np.zeros((20, 20, 3), dtype=np.uint8), config=tiny_limit_cfg)


def test_quality_passes_clean_synthetic_fundus() -> None:
    thresholds = load_quality_thresholds("configs/preprocessing.yaml")
    clean_fundus = _make_synthetic_fundus(height=400, width=440, radius=175, brightness=135)

    report = assess_image_quality(clean_fundus, thresholds=thresholds)
    assert report.passed is True
    assert report.allow_grading is True
    assert report.warnings == []

    payload = report.to_dict()
    assert payload["passed"] is True
    assert payload["allow_grading"] is True
    assert payload["metrics"]["laplacian_variance"] >= thresholds.min_laplacian_variance
    assert payload["metrics"]["fov_circularity"] >= thresholds.min_circularity


def test_quality_warns_without_blocking_on_blur_exposure_and_fov_issues() -> None:
    thresholds = load_quality_thresholds("configs/preprocessing.yaml")

    # 1. Blurry fundus
    blurry = _make_synthetic_fundus(height=400, width=440, radius=175, blur_ksize=29)
    blur_rep = assess_image_quality(blurry, thresholds=thresholds)
    assert blur_rep.allow_grading is True
    assert blur_rep.passed is False
    assert "BLURRY_IMAGE" in {w.code for w in blur_rep.warnings}

    # 2. Underexposed (dark) fundus
    dark = _make_synthetic_fundus(height=400, width=440, radius=175, brightness=22, add_vessels=False)
    dark_rep = assess_image_quality(dark, thresholds=thresholds)
    assert dark_rep.allow_grading is True
    assert "UNDEREXPOSED_IMAGE" in {w.code for w in dark_rep.warnings}

    # 3. Overexposed (glare-saturated) fundus
    bright = np.zeros((400, 440, 3), dtype=np.uint8)
    cv2.circle(bright, (220, 200), 175, (250, 248, 245), thickness=-1)
    bright_rep = assess_image_quality(bright, thresholds=thresholds)
    assert bright_rep.allow_grading is True
    assert "OVEREXPOSED_IMAGE" in {w.code for w in bright_rep.warnings}

    # 4. Low fundus visibility (blank / mostly black image)
    blank = np.zeros((300, 300, 3), dtype=np.uint8)
    blank_rep = assess_image_quality(blank, thresholds=thresholds)
    assert blank_rep.allow_grading is True
    assert "LOW_FUNDUS_FOV" in {w.code for w in blank_rep.warnings}

    # 5. Non-circular full-frame image (e.g., non-fundus photograph)
    full_rect = np.full((300, 400, 3), 130, dtype=np.uint8)
    rect_rep = assess_image_quality(full_rect, thresholds=thresholds)
    assert rect_rep.allow_grading is True
    assert "NON_CIRCULAR_FOV" in {w.code for w in rect_rep.warnings}
