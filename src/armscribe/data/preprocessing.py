"""Shared image preprocessing for PyTorch dataset loading."""

from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image, ImageOps


@dataclass(slots=True)
class ImagePreprocessor:
    """Convert handwriting images into consistently shaped grayscale tensors.

    When normalize is enabled, pixel values are first scaled to [0, 1] then
    standardized with mean and standard deviation of 0.5. The output tensor is
    shaped (1, height, width) with values in [-1, 1].
    """

    image_size: tuple[int, int] = (64, 64)
    normalize: bool = True
    invert_colors: bool = False

    def __post_init__(self) -> None:
        if len(self.image_size) != 2:
            raise ValueError("image_size must contain exactly width and height.")
        if any(not isinstance(size, int) or size <= 0 for size in self.image_size):
            raise ValueError("image_size values must be positive integers.")

    def preprocess(self, image: Image.Image) -> torch.Tensor:
        """Convert a PIL image to a grayscale, resized tensor."""
        if not isinstance(image, Image.Image):
            raise TypeError("image must be a PIL.Image.Image instance.")

        prepared_image = ImageOps.exif_transpose(image).convert("L")
        if self.invert_colors:
            prepared_image = ImageOps.invert(prepared_image)
        resized_image = prepared_image.resize(
            self.image_size,
            resample=Image.Resampling.LANCZOS,
        )
        pixels = np.asarray(resized_image, dtype=np.float32).copy() / 255.0
        tensor = torch.from_numpy(pixels).unsqueeze(0)
        if self.normalize:
            tensor = (tensor - 0.5) / 0.5
        return tensor
