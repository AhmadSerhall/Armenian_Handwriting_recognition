# Ahmad Serhal and Melissa Karakouzian
"""Convolutional neural network for grayscale Armenian character images."""

import torch
from torch import nn


class ArmenianCNN(nn.Module):
    """Compact CNN for 64-by-64 single-channel handwriting images."""

    def __init__(
        self,
        num_classes: int,
        input_channels: int = 1,
        dropout: float = 0.30,
    ) -> None:
        super().__init__()
        if num_classes <= 1:
            raise ValueError("num_classes must be greater than one.")
        if input_channels <= 0:
            raise ValueError("input_channels must be positive.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1).")

        self.num_classes = num_classes
        self.features = nn.Sequential(
            self._convolution_block(input_channels, 32),
            nn.MaxPool2d(kernel_size=2),
            self._convolution_block(32, 64),
            nn.MaxPool2d(kernel_size=2),
            self._convolution_block(64, 128),
            nn.MaxPool2d(kernel_size=2),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(256, num_classes),
        )

    @staticmethod
    def _convolution_block(in_channels: int, out_channels: int) -> nn.Sequential:
        """Create one convolution, activation, and normalization block."""
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return unnormalized class scores for a batch of image tensors."""
        return self.classifier(self.features(inputs))
