# Ahmad Serhal and Melissa Karakouzian
"""Recognize a single handwritten Armenian letter."""
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from aybloom.data.preprocessing import ImagePreprocessor
from aybloom.models import ArmenianCNN


def prepare_drawing(image):
    """Preserve prepared images and fit new ink to the training set's median size."""
    if isinstance(image, np.ndarray):
        if image.dtype != np.uint8 or image.ndim not in (2, 3):
            raise ValueError("Use a grayscale or RGB image with 8-bit pixels.")
        image = Image.fromarray(image)
    if not isinstance(image, Image.Image) or min(image.size) < 2:
        raise ValueError("Choose an image containing one letter.")
    if image.width * image.height > 16_000_000:
        raise ValueError("Choose an image smaller than 16 megapixels.")
    rgba = ImageOps.exif_transpose(image).convert("RGBA")
    alpha = rgba.getchannel("A")
    if alpha.getextrema()[0] < 255:
        visible = np.asarray(rgba.convert("L"))[np.asarray(alpha) > 127]
        if not visible.size:
            raise ValueError("The drawing is empty.")
        background = "white" if np.median(visible) < 128 else "black"
        rgba = Image.alpha_composite(Image.new("RGBA", rgba.size, background), rgba)
    pixels = np.asarray(rgba.convert("L"), dtype=np.float32)
    border = np.concatenate((pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]))
    background = np.median(border)
    ink = background - pixels if background >= 128 else pixels - background
    contrast = float(ink.max())
    if contrast < 25:
        raise ValueError("Draw one letter with a clear contrast against the background.")
    ink[ink < max(12, contrast * 0.15)] = 0
    if np.count_nonzero(ink) < 5:
        raise ValueError("Please draw a larger letter.")
    if rgba.size == (64, 64) and (background <= 20 or background >= 235):
        gray = rgba.convert("L")
        return gray if background < 128 else ImageOps.invert(gray)
    strokes = Image.fromarray(np.clip(ink * (255 / contrast), 0, 255).astype(np.uint8))
    cropped = strokes.crop(strokes.getbbox())
    size = max(cropped.size)
    fitted = cropped.resize(tuple(max(1, round(38 * n / size)) for n in cropped.size),
                            Image.Resampling.LANCZOS)
    canvas = Image.new("L", (64, 64))
    canvas.paste(fitted, ((64 - fitted.width) // 2, (64 - fitted.height) // 2))
    return canvas


class CharacterPredictor:
    def __init__(self, model, mapping=None, device=None):
        if mapping is None:
            root = Path(__file__).resolve().parents[3]
            mapping = json.loads((root / "data/processed/mashtots_uppercase_38/audit.json")
                                 .read_text(encoding="utf-8"))["class_to_id"]
        if len(mapping) != 38 or set(mapping.values()) != set(range(38)) or "ԵՎ" in mapping:
            raise ValueError("Expected 38 contiguous Armenian class IDs.")
        self.letters = sorted(mapping, key=mapping.get)
        expected = [chr(code) for code in range(0x531, 0x557) if code != 0x552]
        expected.insert(24, chr(0x548) + chr(0x552))
        if self.letters != expected:
            raise ValueError("Class order differs from the Mashtots checkpoint.")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = model.to(self.device).eval()
        self.preprocess = ImagePreprocessor()

    @classmethod
    def from_checkpoint(cls, checkpoint, mapping, device=None):
        model = ArmenianCNN(num_classes=38)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        return cls(model, mapping, device)

    @torch.inference_mode()
    def predict(self, image):
        canvas = prepare_drawing(image)
        batch = self.preprocess.preprocess(canvas).unsqueeze(0).to(self.device)
        logits = self.model(batch)
        if logits.shape != (1, 38) or not torch.isfinite(logits).all():
            raise ValueError("Invalid model output.")
        probabilities = logits.softmax(dim=1)[0]
        values, indices = probabilities.topk(3)
        choices = [(self.letters[i], float(value)) for i, value in zip(indices.tolist(), values.tolist())]
        return {"letter": choices[0][0], "confidence": choices[0][1],
                "top_three": choices, "preview": canvas}
