# Ahmad Serhal and Melissa Karakouzian
import numpy as np
import pytest
import torch
from PIL import Image, ImageOps

from aybloom.inference.predictor import CharacterPredictor, prepare_drawing
from model_augmentation.augmentation import AugmentationConfig, HandwritingAugmentation

from scripts.prepare_data import LABELS

LETTERS = {letter: i for i, letter in enumerate(LABELS)}


def sample():
    pixels = np.full((80, 120), 255, dtype=np.uint8)
    pixels[10:60, 45:53] = 0
    pixels[53:60, 45:70] = 0
    return Image.fromarray(pixels)


def test_ink_alignment_and_polarity():
    image = sample()
    result = prepare_drawing(image)
    assert result.size == (64, 64)
    assert result.getbbox() == (22, 13, 41, 51)
    assert prepare_drawing(ImageOps.invert(image)).tobytes() == result.tobytes()
    transparent = Image.new("RGBA", image.size, "black")
    transparent.putalpha(ImageOps.invert(image))
    assert prepare_drawing(transparent).tobytes() == result.tobytes()


@pytest.mark.parametrize("bad", [Image.new("L", (64, 64)), Image.new("RGBA", (32, 32)),
                                 np.zeros((10, 10), dtype=np.float32), None])
def test_reject_invalid_drawings(bad):
    with pytest.raises(ValueError):
        prepare_drawing(bad)


class Scores(torch.nn.Module):
    def forward(self, images):
        assert not self.training and not torch.is_grad_enabled()
        assert images.shape == (1, 1, 64, 64)
        assert images.dtype == torch.float32 and -1 <= images.min() < images.max() <= 1
        return torch.arange(38, dtype=torch.float32).reshape(1, 38)


def test_prediction():
    predictor = CharacterPredictor(Scores(), LETTERS, "cpu")
    result = predictor.predict(sample())
    assert result["letter"] == chr(0x556)
    assert len(result["top_three"]) == 3
    assert result["confidence"] == pytest.approx(torch.arange(38.).softmax(0)[-1].item())
    with pytest.raises(ValueError):
        CharacterPredictor(Scores(), {}, "cpu")


def test_blur_gain_and_probability():
    batch = torch.zeros((2, 1, 64, 64))
    batch[:, :, 20, 20] = 0.5
    blur = AugmentationConfig(0, 0, 0, 0, 0, blur_probability=1)
    blurred = HandwritingAugmentation(blur, 42)(batch)
    assert blurred[0, 0, 20, 20] == 0.125
    assert blurred.sum() == batch.sum()
    gain = AugmentationConfig(0, 0, 0, 0, 0, brightness=0.1)
    brighter = HandwritingAugmentation(gain, 42)(batch)
    assert not torch.equal(brighter, batch)
    assert torch.allclose(brighter, HandwritingAugmentation(gain, 42)(batch))
    assert torch.equal(HandwritingAugmentation(AugmentationConfig(probability=0), 42)(batch), batch)
