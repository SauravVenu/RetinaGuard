"""Phase 2: Separate training and inference image transformation pipelines.

Both pipelines apply the identical Phase 1 OpenCV retinal preprocessing
(`preprocess_fundus_image`: border cropping, square aspect preservation,
resize, and illumination normalization) so training and inference never drift.
Training adds conservative, label-preserving retinal augmentations; validation,
test, and inference remain strictly deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T

from ml.preprocessing.fundus import PreprocessingConfig, preprocess_fundus_image


@dataclass(frozen=True)
class AugmentationConfig:
    """Label-preserving retinal fundus augmentation settings for training only."""

    horizontal_flip_prob: float = 0.5
    vertical_flip_prob: float = 0.5
    rotation_degrees: float = 15.0
    brightness_jitter: float = 0.10
    contrast_jitter: float = 0.10
    saturation_jitter: float = 0.0
    hue_jitter: float = 0.0
    gamma_range: tuple[float, float] | None = None
    gamma_prob: float = 0.0
    channel_gain_range: tuple[float, float] | None = None
    white_balance_prob: float = 0.0


class RandomGammaTransform:
    """Training-only power-law gamma variation on RGB PIL images."""

    def __init__(self, gamma_range: tuple[float, float] = (0.80, 1.25), p: float = 0.5) -> None:
        lo, hi = float(gamma_range[0]), float(gamma_range[1])
        if lo <= 0 or hi < lo:
            raise ValueError(f"Invalid gamma_range={gamma_range}; expected 0 < min <= max.")
        self.gamma_min = lo
        self.gamma_max = hi
        self.p = float(p)

    def __call__(self, img: Image.Image) -> Image.Image:
        if self.p <= 0.0 or float(torch.rand(1).item()) >= self.p:
            return img
        gamma = self.gamma_min + (self.gamma_max - self.gamma_min) * float(torch.rand(1).item())
        arr = np.asarray(img, dtype=np.float32) / 255.0
        adjusted = np.clip(np.power(np.clip(arr, 0.0, 1.0), gamma), 0.0, 1.0)
        return Image.fromarray((adjusted * 255.0).round().astype(np.uint8), mode="RGB")


class RandomWhiteBalanceTransform:
    """Training-only per-channel RGB gain variation simulating camera colour-temperature shift."""

    def __init__(self, gain_range: tuple[float, float] = (0.90, 1.10), p: float = 0.5) -> None:
        lo, hi = float(gain_range[0]), float(gain_range[1])
        if lo <= 0 or hi < lo:
            raise ValueError(f"Invalid gain_range={gain_range}; expected 0 < min <= max.")
        self.gain_min = lo
        self.gain_max = hi
        self.p = float(p)

    def __call__(self, img: Image.Image) -> Image.Image:
        if self.p <= 0.0 or float(torch.rand(1).item()) >= self.p:
            return img
        gains = self.gain_min + (self.gain_max - self.gain_min) * torch.rand(3).numpy()
        arr = np.asarray(img, dtype=np.float32) * gains.reshape(1, 1, 3)
        return Image.fromarray(np.clip(arr, 0.0, 255.0).round().astype(np.uint8), mode="RGB")


class RetinalTransformPipeline:
    """Callable turning raw RGB numpy/PIL images into normalized ``(3, H, W)`` tensors."""

    def __init__(
        self,
        *,
        preprocessing_config: PreprocessingConfig | None = None,
        normalization_mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
        normalization_std: tuple[float, float, float] = (0.229, 0.224, 0.225),
        is_train: bool = False,
        augmentation_config: AugmentationConfig | None = None,
        skip_opencv_preprocessing: bool = False,
    ) -> None:
        self.preprocessing_config = preprocessing_config or PreprocessingConfig()
        self.normalization_mean = normalization_mean
        self.normalization_std = normalization_std
        self.is_train = is_train
        self.augmentation_config = augmentation_config or AugmentationConfig()
        self.skip_opencv_preprocessing = bool(skip_opencv_preprocessing)

        steps: list[Callable] = []
        if self.is_train:
            aug = self.augmentation_config
            if aug.horizontal_flip_prob > 0:
                steps.append(T.RandomHorizontalFlip(p=aug.horizontal_flip_prob))
            if aug.vertical_flip_prob > 0:
                steps.append(T.RandomVerticalFlip(p=aug.vertical_flip_prob))
            if aug.rotation_degrees > 0:
                steps.append(T.RandomRotation(degrees=aug.rotation_degrees))
            if (
                aug.brightness_jitter > 0
                or aug.contrast_jitter > 0
                or aug.saturation_jitter > 0
                or aug.hue_jitter > 0
            ):
                steps.append(
                    T.ColorJitter(
                        brightness=aug.brightness_jitter,
                        contrast=aug.contrast_jitter,
                        saturation=aug.saturation_jitter,
                        hue=aug.hue_jitter,
                    )
                )
            if aug.gamma_range is not None and aug.gamma_prob > 0:
                steps.append(RandomGammaTransform(gamma_range=aug.gamma_range, p=aug.gamma_prob))
            if aug.channel_gain_range is not None and aug.white_balance_prob > 0:
                steps.append(
                    RandomWhiteBalanceTransform(
                        gain_range=aug.channel_gain_range,
                        p=aug.white_balance_prob,
                    )
                )

        steps.append(T.ToTensor())
        steps.append(T.Normalize(mean=self.normalization_mean, std=self.normalization_std))
        self._torch_transform = T.Compose(steps)

    def preprocess_rgb(self, image: np.ndarray | Image.Image) -> np.ndarray:
        """Apply shared OpenCV preprocessing and return ``(H, W, 3)`` RGB ``uint8``."""
        if isinstance(image, Image.Image):
            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        else:
            rgb = image
        return preprocess_fundus_image(rgb, config=self.preprocessing_config)

    def __call__(self, image: np.ndarray | Image.Image) -> torch.Tensor:
        """Return normalized float32 tensor of shape ``(3, target_size, target_size)``."""
        if self.skip_opencv_preprocessing:
            pil_img = (
                image.convert("RGB")
                if isinstance(image, Image.Image)
                else Image.fromarray(image, mode="RGB")
            )
            return self._torch_transform(pil_img)
        processed_rgb = self.preprocess_rgb(image)
        pil_img = Image.fromarray(processed_rgb, mode="RGB")
        return self._torch_transform(pil_img)


def build_train_transform(
    preprocessing_config: PreprocessingConfig | None = None,
    normalization_mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
    normalization_std: tuple[float, float, float] = (0.229, 0.224, 0.225),
    augmentation_config: AugmentationConfig | None = None,
    skip_opencv_preprocessing: bool = False,
) -> RetinalTransformPipeline:
    """Create the training transform pipeline (OpenCV preprocessing + augmentations)."""
    return RetinalTransformPipeline(
        preprocessing_config=preprocessing_config,
        normalization_mean=normalization_mean,
        normalization_std=normalization_std,
        is_train=True,
        augmentation_config=augmentation_config,
        skip_opencv_preprocessing=skip_opencv_preprocessing,
    )


def build_eval_transform(
    preprocessing_config: PreprocessingConfig | None = None,
    normalization_mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
    normalization_std: tuple[float, float, float] = (0.229, 0.224, 0.225),
    skip_opencv_preprocessing: bool = False,
) -> RetinalTransformPipeline:
    """Create the deterministic validation/test/inference transform pipeline."""
    return RetinalTransformPipeline(
        preprocessing_config=preprocessing_config,
        normalization_mean=normalization_mean,
        normalization_std=normalization_std,
        is_train=False,
        skip_opencv_preprocessing=skip_opencv_preprocessing,
    )
