# Ahmad Serhal and Melissa Karakouzian
"""PyTorch dataset, loader, and validation utilities for Armenian characters."""

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, UnidentifiedImageError
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from .preprocessing import ImagePreprocessor

IMAGE_EXTENSIONS = frozenset({".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"})


@dataclass(frozen=True, slots=True)
class DatasetSample:
    """One image record and its deterministic class label."""

    image_path: Path
    label: int
    class_name: str
    writer_id: str | None = None


@dataclass(frozen=True, slots=True)
class DatasetValidationReport:
    """Summary produced by a local image dataset validation pass."""

    dataset_root: Path
    class_to_index: Mapping[str, int]
    class_counts: Mapping[str, int]
    image_modes: Mapping[str, int]
    image_sizes: Mapping[tuple[int, int], int]
    unreadable_files: tuple[Path, ...]
    errors: tuple[str, ...]
    warnings: tuple[str, ...]

    @property
    def total_images(self) -> int:
        """Return the number of discovered image files."""
        return sum(self.class_counts.values())

    @property
    def is_valid(self) -> bool:
        """Return whether validation found structural or image-read errors."""
        return not self.errors and not self.unreadable_files


class ArmenianDataset(Dataset[tuple[Tensor, int]]):
    """Load Armenian character images from class-named directory folders.

    Labels are assigned deterministically by sorting class folder names. The
    folder name is retained in the class-to-index mapping so reports can always
    relate a numeric label back to the original dataset class.
    """

    def __init__(
        self,
        samples: Sequence[DatasetSample],
        class_to_index: Mapping[str, int],
        preprocessor: ImagePreprocessor | None = None,
    ) -> None:
        if not samples:
            raise ValueError("ArmenianDataset requires at least one image sample.")
        self.samples = list(samples)
        self.class_to_index = dict(class_to_index)
        self.index_to_class = {
            index: class_name for class_name, index in self.class_to_index.items()
        }
        self.preprocessor = preprocessor or ImagePreprocessor()
        self.validate_label_mapping()

    @classmethod
    def from_directory(
        cls,
        dataset_root: Path | str,
        preprocessor: ImagePreprocessor | None = None,
        extensions: Iterable[str] = IMAGE_EXTENSIONS,
    ) -> "ArmenianDataset":
        """Build a dataset from root/class-folder/image-file paths."""
        root = Path(dataset_root)
        class_to_index, samples = discover_samples(root, extensions)
        return cls(
            samples=samples,
            class_to_index=class_to_index,
            preprocessor=preprocessor,
        )

    def __len__(self) -> int:
        """Return the number of discoverable image samples."""
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[Tensor, int]:
        """Load one grayscale, resized tensor and its integer class label."""
        sample = self.samples[index]
        try:
            with Image.open(sample.image_path) as image:
                tensor = self.preprocessor.preprocess(image)
        except (OSError, UnidentifiedImageError) as error:
            raise RuntimeError(
                f"Could not load dataset image: {sample.image_path}"
            ) from error
        return tensor, sample.label

    def validate_label_mapping(self) -> None:
        """Verify labels are contiguous and every sample matches its folder map."""
        expected_indices = set(range(len(self.class_to_index)))
        actual_indices = set(self.class_to_index.values())
        if actual_indices != expected_indices:
            raise ValueError(
                "class_to_index labels must be contiguous integers beginning at 0."
            )
        if len(self.index_to_class) != len(self.class_to_index):
            raise ValueError("class_to_index contains duplicate numeric labels.")
        for sample in self.samples:
            mapped_label = self.class_to_index.get(sample.class_name)
            if mapped_label != sample.label:
                raise ValueError(
                    "A sample label does not match its class mapping: "
                    f"{sample.image_path}"
                )


def discover_samples(
    dataset_root: Path | str,
    extensions: Iterable[str] = IMAGE_EXTENSIONS,
) -> tuple[dict[str, int], list[DatasetSample]]:
    """Discover sorted classes and image records without decoding image data."""
    root = Path(dataset_root)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {root}")

    allowed_extensions = {extension.lower() for extension in extensions}
    class_directories = sorted(
        (path for path in root.iterdir()
         if path.is_dir() and path.name.split("-", 1)[0].upper() != "ԵՎ"),
        key=lambda path: path.name,
    )
    if not class_directories:
        raise ValueError(f"No class directories found in: {root}")

    class_to_index = {
        class_directory.name: index
        for index, class_directory in enumerate(class_directories)
    }
    samples: list[DatasetSample] = []
    for class_directory in class_directories:
        label = class_to_index[class_directory.name]
        image_paths = sorted(
            (
                path
                for path in class_directory.iterdir()
                if path.is_file() and path.suffix.lower() in allowed_extensions
            ),
            key=lambda path: path.name,
        )
        samples.extend(
            DatasetSample(
                image_path=image_path,
                label=label,
                class_name=class_directory.name,
            )
            for image_path in image_paths
        )
    if not samples:
        raise ValueError(f"No supported image files found in: {root}")
    return class_to_index, samples


def create_dataloader(
    dataset: ArmenianDataset,
    batch_size: int,
    *,
    shuffle: bool = False,
    num_workers: int = 0,
) -> DataLoader[tuple[Tensor, Tensor]]:
    """Create a Windows-safe PyTorch loader for an Armenian dataset."""
    if batch_size <= 0:
        raise ValueError("batch_size must be a positive integer.")
    if num_workers < 0:
        raise ValueError("num_workers cannot be negative.")
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
    )


def validate_dataset_directory(
    dataset_root: Path | str,
    *,
    expected_num_classes: int | None = None,
    extensions: Iterable[str] = IMAGE_EXTENSIONS,
) -> DatasetValidationReport:
    """Decode every discovered image and return structural validation results.

    A class-count difference is a warning rather than an image corruption
    error. The team can investigate dataset/documentation differences without
    hiding otherwise usable data.
    """
    root = Path(dataset_root)
    errors: list[str] = []
    warnings: list[str] = []
    try:
        class_to_index, samples = discover_samples(root, extensions)
    except (FileNotFoundError, ValueError) as error:
        return DatasetValidationReport(
            dataset_root=root,
            class_to_index={},
            class_counts={},
            image_modes={},
            image_sizes={},
            unreadable_files=(),
            errors=(str(error),),
            warnings=(),
        )

    class_counts = Counter(sample.class_name for sample in samples)
    empty_classes = [
        class_name
        for class_name in class_to_index
        if class_counts.get(class_name, 0) == 0
    ]
    if empty_classes:
        errors.append(f"Empty class folders: {', '.join(empty_classes)}")
    if expected_num_classes is not None and len(class_to_index) != expected_num_classes:
        warnings.append(
            f"Expected {expected_num_classes} classes but found "
            f"{len(class_to_index)} class folders."
        )

    image_modes: Counter[str] = Counter()
    image_sizes: Counter[tuple[int, int]] = Counter()
    unreadable_files: list[Path] = []
    for sample in samples:
        try:
            with Image.open(sample.image_path) as image:
                image.load()
                image_modes[image.mode] += 1
                image_sizes[image.size] += 1
        except (OSError, UnidentifiedImageError):
            unreadable_files.append(sample.image_path)

    if unreadable_files:
        errors.append(f"Unreadable image files: {len(unreadable_files)}")
    return DatasetValidationReport(
        dataset_root=root,
        class_to_index=class_to_index,
        class_counts=dict(sorted(class_counts.items())),
        image_modes=dict(sorted(image_modes.items())),
        image_sizes=dict(sorted(image_sizes.items())),
        unreadable_files=tuple(unreadable_files),
        errors=tuple(errors),
        warnings=tuple(warnings),
    )
