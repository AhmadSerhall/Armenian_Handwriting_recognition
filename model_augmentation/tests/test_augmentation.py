# Ahmad Serhal and Melissa Karakouzian
import pytest
import torch

from model_augmentation.augmentation import AugmentationConfig, HandwritingAugmentation
from model_augmentation.train_augmented import ARTIFACTS_DIR, owned_output


def sample_images():
    images = torch.zeros(3, 1, 64, 64)
    images[:, :, 24:41, 25:29] = 1
    images[:, :, 36:41, 29:40] = 1
    return images


def test_seed_repeatability_and_variation():
    images = sample_images()
    config = AugmentationConfig()
    first = HandwritingAugmentation(config, seed=42)
    expected = first(images)
    assert torch.equal(expected, HandwritingAugmentation(config, seed=42)(images))
    assert not torch.equal(expected, first(images))
    assert not torch.equal(expected, images)
    assert images.unique().tolist() == [0, 1]


def test_collation_preserves_labels_and_model_format():
    images = sample_images()
    labels = torch.tensor([0, 15, 37])
    transform = HandwritingAugmentation(AugmentationConfig(), seed=9)
    batch, actual_labels = transform.collate(list(zip(images, labels, strict=True)))
    assert torch.equal(labels, actual_labels)
    assert batch.shape == images.shape
    assert batch.dtype == torch.float32
    assert torch.isfinite(batch).all()
    assert -1 <= batch.min() <= batch.max() <= 1


def test_disabled_transforms_preserve_pixels():
    images = sample_images()
    disabled = AugmentationConfig(0, 0, 0, 0, 0)
    assert torch.equal(HandwritingAugmentation(disabled, seed=0)(images), images)


@pytest.mark.parametrize("settings", [
    {"rotation_degrees": 90}, {"translation_x": -1}, {"scale_delta": 0.5},
    {"noise_std": float("nan")},
])
def test_unsafe_ranges_are_rejected(settings):
    with pytest.raises(ValueError):
        AugmentationConfig(**settings)


def test_artifacts_cannot_be_written_outside_owned_directory():
    assert owned_output(ARTIFACTS_DIR / "other_run").name == "other_run"
    with pytest.raises(ValueError):
        owned_output(ARTIFACTS_DIR.parent.parent / "results")
