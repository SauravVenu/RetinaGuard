"""Shared deterministic OpenCV fundus preprocessing pipeline.

Used identically by Google Colab training/evaluation scripts and the local
FastAPI inference backend so train/serve preprocessing never drifts.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml


@dataclass(frozen=True)
class PreprocessingConfig:
    """Deterministic fundus preprocessing configuration."""

    target_size: int = 224
    border_threshold: int = 10
    min_crop_fraction: float = 0.25
    normalization_method: str = "ben_graham_clahe"
    ben_graham_sigma_ratio: float = 0.033
    clahe_clip_limit: float = 2.0
    clahe_tile_grid_size: int = 8
    max_input_pixels: int = 40_000_000


def load_preprocessing_config(
    config_path: str | Path = "configs/preprocessing.yaml",
) -> PreprocessingConfig:
    """Load ``PreprocessingConfig`` from a YAML configuration file."""
    path = Path(config_path)
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    section: dict[str, Any] = data.get("preprocessing", data)
    return PreprocessingConfig(
        target_size=int(section.get("target_size", 224)),
        border_threshold=int(section.get("border_threshold", 10)),
        min_crop_fraction=float(section.get("min_crop_fraction", 0.25)),
        normalization_method=str(section.get("normalization_method", "ben_graham_clahe")),
        ben_graham_sigma_ratio=float(section.get("ben_graham_sigma_ratio", 0.033)),
        clahe_clip_limit=float(section.get("clahe_clip_limit", 2.0)),
        clahe_tile_grid_size=int(section.get("clahe_tile_grid_size", 8)),
        max_input_pixels=int(section.get("max_input_pixels", 40_000_000)),
    )


def validate_rgb_image(
    image: np.ndarray,
    max_input_pixels: int = 40_000_000,
) -> np.ndarray:
    """Validate that an image is a non-empty 3-channel RGB uint8 NumPy array."""
    if not isinstance(image, np.ndarray):
        raise ValueError(f"Expected numpy.ndarray for image, got {type(image).__name__}.")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected 3-channel RGB array (H, W, 3), got shape {image.shape}.")
    h, w, _ = image.shape
    if h == 0 or w == 0:
        raise ValueError(f"Image has zero dimension: {image.shape}.")
    if h * w > max_input_pixels:
        raise ValueError(
            f"Image pixel count ({h * w}) exceeds safety limit ({max_input_pixels})."
        )

    if image.dtype == np.uint8:
        return image
    if np.issubdtype(image.dtype, np.floating):
        # Accept [0, 1] or [0, 255] floating arrays deterministically.
        max_val = float(np.nanmax(image)) if image.size > 0 else 0.0
        scaled = image * 255.0 if max_val <= 1.0 else image
        return np.clip(np.rint(scaled), 0, 255).astype(np.uint8)
    return np.clip(image, 0, 255).astype(np.uint8)


def compute_fundus_mask(
    image_rgb: np.ndarray,
    border_threshold: int = 10,
) -> np.ndarray:
    """Compute a binary foreground mask separating the fundus disc from dark borders.

    Returns:
        Boolean ``np.ndarray`` of shape ``(H, W)`` where True marks retinal pixels.
    """
    img = validate_rgb_image(image_rgb)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    mask = (gray > border_threshold).astype(np.uint8) * 255

    # Small morphological open + close cleans isolated dead pixels on dark borders.
    kernel_size = max(3, min(img.shape[0], img.shape[1]) // 64)
    if kernel_size % 2 == 0:
        kernel_size += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask > 0


def crop_black_borders(
    image_rgb: np.ndarray,
    border_threshold: int = 10,
    min_crop_fraction: float = 0.25,
) -> np.ndarray:
    """Crop black outer borders around the fundus disc and pad to a centered square.

    Padding the tight fundus bounding box into a square before resizing preserves
    the circular retinal geometry without stretching lesions or the optic disc.
    Falls back safely to the original image if the foreground mask is empty or
    smaller than ``min_crop_fraction`` in both axes.
    """
    img = validate_rgb_image(image_rgb)
    h, w, _ = img.shape
    mask = compute_fundus_mask(img, border_threshold=border_threshold)

    # Reduce the mask along each axis instead of materializing two int64 coordinate
    # arrays for every retinal pixel (which can consume hundreds of MiB at 12 MP).
    rows_with_foreground = np.flatnonzero(np.any(mask, axis=1))
    cols_with_foreground = np.flatnonzero(np.any(mask, axis=0))
    if rows_with_foreground.size == 0 or cols_with_foreground.size == 0:
        return img.copy()

    y_min, y_max = int(rows_with_foreground[0]), int(rows_with_foreground[-1]) + 1
    x_min, x_max = int(cols_with_foreground[0]), int(cols_with_foreground[-1]) + 1
    crop_h = y_max - y_min
    crop_w = x_max - x_min

    if (crop_h / h) < min_crop_fraction and (crop_w / w) < min_crop_fraction:
        return img.copy()

    cropped = img[y_min:y_max, x_min:x_max]
    side = max(crop_h, crop_w)
    square = np.zeros((side, side, 3), dtype=np.uint8)
    y_off = (side - crop_h) // 2
    x_off = (side - crop_w) // 2
    square[y_off : y_off + crop_h, x_off : x_off + crop_w] = cropped
    return square


def apply_lighting_normalization(
    image_rgb: np.ndarray,
    config: PreprocessingConfig | None = None,
) -> np.ndarray:
    """Normalize retinal illumination and local contrast deterministically.

    Supported methods (via ``config.normalization_method``):
    - ``"ben_graham_clahe"`` (default): Gentle LAB L-channel CLAHE followed by
      Ben Graham local Gaussian color-contrast normalization (``4*I - 4*G(I) + 128``),
      masked to keep the outer border black.
    - ``"clahe"``: Gentle LAB L-channel CLAHE only.
    - ``"none"``: No illumination transform (identity copy).
    """
    cfg = config or PreprocessingConfig()
    img = validate_rgb_image(image_rgb, max_input_pixels=cfg.max_input_pixels)
    method = cfg.normalization_method.lower()

    if method == "none":
        return img.copy()

    mask = compute_fundus_mask(img, border_threshold=cfg.border_threshold)

    # Step 1: Gentle CLAHE on perceptual luminance (L channel in LAB space).
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(
        clipLimit=cfg.clahe_clip_limit,
        tileGridSize=(cfg.clahe_tile_grid_size, cfg.clahe_tile_grid_size),
    )
    l_eq = clahe.apply(l_ch)
    clahe_rgb = cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2RGB)

    if method == "clahe":
        out = clahe_rgb
    elif method == "ben_graham_clahe":
        # Step 2: Ben Graham local-mean subtraction to attenuate uneven illumination
        # across heterogeneous retinal cameras while highlighting microaneurysms/exudates.
        sigma = max(1.0, min(img.shape[0], img.shape[1]) * cfg.ben_graham_sigma_ratio)
        blurred = cv2.GaussianBlur(clahe_rgb, (0, 0), sigmaX=sigma, sigmaY=sigma)
        out = cv2.addWeighted(clahe_rgb, 4.0, blurred, -4.0, 128.0)
    else:
        raise ValueError(
            f"Unsupported normalization_method '{cfg.normalization_method}'. "
            "Expected one of: 'ben_graham_clahe', 'clahe', 'none'."
        )

    # Preserve clean black outer borders when a valid fundus mask is detected.
    if np.any(mask):
        out = out.copy()
        out[~mask] = 0
    return out


def preprocess_fundus_image(
    image_rgb: np.ndarray,
    config: PreprocessingConfig | None = None,
) -> np.ndarray:
    """Run the full deterministic fundus preprocessing pipeline.

    Steps:
        1. Validate input RGB array and pixel-count safety limit.
        2. Crop black borders and pad to a centered square.
        3. Resize to ``(target_size, target_size)`` using ``cv2.INTER_AREA``.
        4. Apply configured illumination/contrast normalization.

    Returns:
        Preprocessed RGB ``np.ndarray`` of shape ``(target_size, target_size, 3)``
        and dtype ``uint8``.
    """
    cfg = config or PreprocessingConfig()
    img = validate_rgb_image(image_rgb, max_input_pixels=cfg.max_input_pixels)
    cropped = crop_black_borders(
        img,
        border_threshold=cfg.border_threshold,
        min_crop_fraction=cfg.min_crop_fraction,
    )
    interp = (
        cv2.INTER_AREA
        if cropped.shape[0] >= cfg.target_size and cropped.shape[1] >= cfg.target_size
        else cv2.INTER_LINEAR
    )
    resized = cv2.resize(cropped, (cfg.target_size, cfg.target_size), interpolation=interp)
    return apply_lighting_normalization(resized, config=cfg)
