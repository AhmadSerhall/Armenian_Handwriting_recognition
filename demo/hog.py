# Ahmad Serhal and Melissa Karakouzian
"""Gradient histograms for the separate local k-NN experiment."""
import numpy as np


def hog(images):
    """Pool unsigned gradients into 8x8 cells and normalize overlapping blocks."""
    x = np.asarray(images, dtype=np.float32).reshape(-1, 64, 64)
    dy, dx = np.gradient(x, axis=(1, 2))
    angle = np.arctan2(dy, dx) * (9 / np.pi) % 9
    mag = np.hypot(dx, dy)
    bins = angle.astype(int)
    frac = angle - bins
    cell = np.arange(len(x) * 64).reshape(-1, 8, 8).repeat(8, 1).repeat(8, 2)
    hist = sum(np.bincount((cell * 9 + (bins + i) % 9).ravel(),
                           weights=(mag * weight).ravel(), minlength=len(x)*576)
               for i, weight in enumerate((1-frac, frac)))
    grid = hist.reshape(-1, 8, 8, 9)
    blocks = np.lib.stride_tricks.sliding_window_view(grid, (2, 2), axis=(1, 2))
    blocks = blocks.reshape(len(x), 49, 36)
    for _ in range(2):
        blocks = blocks / np.sqrt((blocks**2).sum(-1, keepdims=True) + 1e-6)
        if _ == 0:
            blocks = blocks.clip(max=0.2)
    return blocks.reshape(len(x), -1).astype(np.float32)
