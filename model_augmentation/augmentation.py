# Ahmad Serhal and Melissa Karakouzian
"""Small geometric and intensity changes for training images."""

from dataclasses import dataclass
from math import isfinite

import torch
import torch.nn.functional as F
from torch.utils.data import default_collate


@dataclass(frozen=True)
class AugmentationConfig:
    rotation_degrees: float = 7.0
    translation_x: float = 2.0
    translation_y: float = 2.0
    scale_delta: float = 0.06
    noise_std: float = 0.015
    brightness: float = 0.0
    blur_probability: float = 0.0
    probability: float = 1.0

    def __post_init__(self):
        limits = {
            "rotation_degrees": 15,
            "translation_x": 5,
            "translation_y": 5,
            "scale_delta": 0.15,
            "noise_std": 0.05,
            "brightness": 0.15,
            "blur_probability": 1.0,
            "probability": 1.0,
        }
        for name, limit in limits.items():
            value = getattr(self, name)
            if not isfinite(value) or not 0 <= value <= limit:
                raise ValueError(f"{name} must be between 0 and {limit}")


def cnn_pixels(images):
    """Use the baseline CNN's input range of [-1, 1]."""
    return images * 2 - 1


class HandwritingAugmentation:
    """Augment CPU batches of grayscale float32 images in [0, 1]."""

    def __init__(self, config, seed):
        self.config = config
        self.generator = torch.Generator().manual_seed(seed)

    def __call__(self, images):
        if images.ndim != 4 or images.shape[1:] != (1, 64, 64):
            raise ValueError("Expected images with shape (N, 1, 64, 64).")
        if images.device.type != "cpu" or images.dtype != torch.float32:
            raise ValueError("Expected CPU float32 images.")

        original = images
        config = self.config
        if any((config.rotation_degrees, config.translation_x,
                config.translation_y, config.scale_delta)):
            draws = torch.rand((len(images), 4), generator=self.generator, dtype=images.dtype) * 2 - 1
            angle = torch.deg2rad(draws[:, 0] * config.rotation_degrees)
            scale = 1 + draws[:, 1] * config.scale_delta
            shift_x = draws[:, 2] * config.translation_x * (2 / 64)
            shift_y = draws[:, 3] * config.translation_y * (2 / 64)

            # grid_sample maps each output pixel back into the source image.
            c = angle.cos() / scale
            s = angle.sin() / scale
            affine = torch.stack((
                c, s, -c * shift_x - s * shift_y,
                -s, c, s * shift_x - c * shift_y,
            ), dim=1).reshape(-1, 2, 3)
            grid = F.affine_grid(affine, images.shape, align_corners=False)
            images = F.grid_sample(images, grid, align_corners=False)

        shape = (len(images), 1, 1, 1)
        if config.brightness:
            gain = 1 + (torch.rand(shape, generator=self.generator) * 2 - 1) * config.brightness
            images = images * gain
        if config.blur_probability:
            mask = torch.rand(shape, generator=self.generator) < config.blur_probability
            kernel = images.new_tensor([1, 2, 1]) / 4
            blurred = F.conv2d(images, torch.outer(kernel, kernel)[None, None], padding=1)
            images = torch.where(mask, blurred, images)
        if config.noise_std:
            noise = torch.randn(images.shape, generator=self.generator, dtype=images.dtype)
            images = images + noise * config.noise_std
        if config.probability < 1:
            apply = torch.rand(shape, generator=self.generator) < config.probability
            images = torch.where(apply, images, original)
        return images.clamp(0, 1)

    def collate(self, samples):
        images, labels = default_collate(samples)
        return cnn_pixels(self(images)), labels
