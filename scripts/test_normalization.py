# Ahmad Serhal and Melissa Karakouzian
from pathlib import Path
import numpy as np
from PIL import Image 

import matplotlib.pyplot as plt

dataset_path = Path("data/compressed-dataset")

folder = next(
    f for f in dataset_path.iterdir()
    if f.is_dir()
)

image_path = next(folder.glob("*.png"))

print("Selected image:", image_path)

with Image.open(image_path) as image:
    pixels = np.array(image, dtype = np.float32)

print("Image shape:", pixels.shape)
print("Minimum pixel value:", pixels.min())
print("Maximum pixel value:", pixels.max())

normalized = pixels / 255.0

print("Normalized minimum:", normalized.min())
print("Normalized maximum:", normalized.max())

from aybloom.data.preprocessing import ImagePreprocessor

preprocessor = ImagePreprocessor(normalize=False)

with Image.open(image_path) as img:
    result = preprocessor.preprocess(img).squeeze(0).numpy()

print("Processed shape:", result.shape)
print("Processed range:", result.min(), result.max())
print("Processed dtype:", result.dtype)

assert result.shape == (64, 64)
assert result.dtype == np.float32
assert 0 <= result.min() <= result.max() <= 1

print("Preprocessor test passed!")

# Check that both normalization methods agree
assert np.allclose(normalized, result)

# Visualize original vs processed image
fig, axes = plt.subplots(1, 2, figsize=(8, 4))

axes[0].imshow(pixels, cmap="gray", vmin=0, vmax=255)
axes[0].set_title("Original Image")
axes[0].axis("off")

axes[1].imshow(result, cmap="gray", vmin=0, vmax=1)
axes[1].set_title("Preprocessed Image")
axes[1].axis("off")

plt.tight_layout()
plt.show()