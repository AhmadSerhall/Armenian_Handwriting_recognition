"""Shared image preprocessing for ArmScribe AI."""

from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image


@dataclass(slots=True)
class ImagePreprocessor:
    """Preprocessing shared by CNN, k-NN, and predictions."""

    image_size: tuple[int, int] = (64, 64)
    normalize: bool = True
    invert_colors: bool = False

    def __post_init__(self) -> None:
        if len(self.image_size) != 2:
            raise ValueError(
                "image_size must contain exactly width and height."
            )

        if any(
            not isinstance(size, int) or size <= 0
            for size in self.image_size
        ):
            raise ValueError(
                "image_size values must be positive integers."
            )

    def preprocess(self, image: Any) -> np.ndarray:

        if isinstance(image, Image.Image):
            img = image.copy()
        else:
            img = Image.fromarray(np.asarray(image))

        img = img.convert("L")

        if img.size != self.image_size:
            img = img.resize(
                self.image_size,
                Image.Resampling.LANCZOS
            )

        pixels = np.asarray(img, dtype = np.float32)

        if self.invert_colors:
            pixels = 255.0 - pixels

        if self.normalize:
            pixels = pixels / 255.0

        return pixels
