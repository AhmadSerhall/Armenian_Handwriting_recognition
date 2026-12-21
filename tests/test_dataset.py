# Ahmad Serhal and Melissa Karakouzian
"""Tests for local image discovery, labels, and PyTorch batch loading."""

from pathlib import Path

from PIL import Image

from aybloom.data import (
    ArmenianDataset,
    ImagePreprocessor,
    create_dataloader,
    validate_dataset_directory,
)


def _write_image(path: Path, value: int) -> None:
    """Create a small grayscale fixture image."""
    image = Image.new("L", size=(12, 10), color=value)
    image.save(path)


def test_dataset_loads_tensors_and_contiguous_labels(tmp_path: Path) -> None:
    """Folder names map deterministically to labels and yield image tensors."""
    class_a = tmp_path / "class-a"
    class_b = tmp_path / "class-b"
    class_a.mkdir()
    class_b.mkdir()
    _write_image(class_a / "sample-1.png", value=0)
    _write_image(class_a / "sample-2.png", value=64)
    _write_image(class_b / "sample-1.png", value=255)

    dataset = ArmenianDataset.from_directory(
        tmp_path,
        preprocessor=ImagePreprocessor(image_size=(8, 6), normalize=False),
    )
    image, label = dataset[0]

    assert len(dataset) == 3
    assert dataset.class_to_index == {"class-a": 0, "class-b": 1}
    assert tuple(image.shape) == (1, 6, 8)
    assert image.dtype.is_floating_point
    assert label == 0


def test_dataloader_returns_a_real_batch(tmp_path: Path) -> None:
    """The loader collates tensors and integer labels for a training loop."""
    for class_name, pixel_value in (("class-a", 0), ("class-b", 255)):
        class_directory = tmp_path / class_name
        class_directory.mkdir()
        _write_image(class_directory / "sample.png", value=pixel_value)

    dataset = ArmenianDataset.from_directory(tmp_path)
    images, labels = next(iter(create_dataloader(dataset, batch_size=2)))

    assert tuple(images.shape) == (2, 1, 64, 64)
    assert labels.tolist() == [0, 1]


def test_validation_reports_a_class_count_difference_as_warning(tmp_path: Path) -> None:
    """Dataset contents remain valid while an expected-count mismatch is visible."""
    class_directory = tmp_path / "class-a"
    class_directory.mkdir()
    _write_image(class_directory / "sample.png", value=120)

    report = validate_dataset_directory(tmp_path, expected_num_classes=38)

    assert report.is_valid
    assert report.total_images == 1
    assert report.class_to_index == {"class-a": 0}
    assert report.warnings == ("Expected 38 classes but found 1 class folders.",)


def test_directory_dataset_excludes_yev(tmp_path: Path) -> None:
    for label in ("Ք", "ԵՎ-Yev", "Օ"):
        directory = tmp_path / label
        directory.mkdir()
        _write_image(directory / "sample.png", value=120)
    dataset = ArmenianDataset.from_directory(tmp_path)
    assert dataset.class_to_index == {"Ք": 0, "Օ": 1}
