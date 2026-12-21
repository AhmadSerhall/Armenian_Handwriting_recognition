# Ahmad Serhal and Melissa Karakouzian

"""Shared image preprocessing for Aybloom AI."""

from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image, ImageOps


@dataclass(slots=True)
class ImagePreprocessor:
    """Prepare grayscale images for CNN, k-NN, and prediction."""

    image_size: tuple[int, int] = (64, 64)
    normalize: bool = True
    invert_colors: bool = False

    def __post_init__(self) -> None:
        # Validate image dimensions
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

    def preprocess(self, image: Image.Image) -> torch.Tensor:
        """Convert a Pillow image into a grayscale PyTorch tensor."""

        # Validate the input
        if not isinstance(image, Image.Image):
            raise TypeError(
                "image must be a PIL.Image.Image instance."
            )

        # Correct orientation and convert to grayscale
        img = ImageOps.exif_transpose(image).convert("L")

        # Optionally invert colors
        if self.invert_colors:
            img = ImageOps.invert(img)

        # Resize only when necessary
        if img.size != self.image_size:
            img = img.resize(
                self.image_size,
                Image.Resampling.LANCZOS
            )

        # Convert image to NumPy float32
        pixels = np.asarray(
            img, dtype=np.float32
        ).copy()

        # Scale pixels from [0, 255] to [0, 1]
        pixels = pixels / 255.0

        # Convert to PyTorch tensor: (1, 64, 64)
        tensor = torch.from_numpy(pixels).unsqueeze(0)

        # Standardize from [0, 1] to [-1, 1]
        if self.normalize:
            tensor = (tensor - 0.5) / 0.5

        return tensor
