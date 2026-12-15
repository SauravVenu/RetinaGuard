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
            if aug.brightness_jitter > 0 or aug.contrast_jitter > 0:
                steps.append(
                    T.ColorJitter(
                        brightness=aug.brightness_jitter,
                        contrast=aug.contrast_jitter,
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
