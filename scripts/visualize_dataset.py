# Ahmad Serhal and Melissa Karakouzian
"""Create dataset sample and class-distribution visualizations."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from aybloom.data import ArmenianDataset

DEFAULT_DATASET_ROOT = PROJECT_ROOT / "data" / "compressed-dataset"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "reports" / "dataset_visualization"


def parse_arguments() -> argparse.Namespace:
    """Parse visualization options."""
    parser = argparse.ArgumentParser(
        description="Visualize local Aybloom data without modifying it."
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=DEFAULT_DATASET_ROOT,
        help="Directory containing one folder per character class.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for generated PNG and JSON report files.",
    )
    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=1,
        help="Number of examples to show for each class.",
    )
    return parser.parse_args()


def save_class_distribution(dataset: ArmenianDataset, output_path: Path) -> None:
    """Save a bar chart of images available for every class."""
    counts = {
        class_name: sum(
            sample.class_name == class_name for sample in dataset.samples
        )
        for class_name in dataset.class_to_index
    }
    indices = list(range(len(counts)))
    labels = [
        f"{index}: {class_name.split('-', maxsplit=1)[-1]}"
        for index, class_name in enumerate(counts)
    ]
    figure, axis = plt.subplots(figsize=(16, 7))
    axis.bar(indices, counts.values(), color="#386641")
    axis.set_title("Aybloom Dataset Class Distribution")
    axis.set_xlabel("Label index and folder transliteration")
    axis.set_ylabel("Number of images")
    axis.set_xticks(indices, labels, rotation=65, ha="right")
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def save_sample_grid(
    dataset: ArmenianDataset,
    output_path: Path,
    samples_per_class: int,
) -> None:
    """Save a grid of unprocessed source images, grouped by label."""
    if samples_per_class <= 0:
        raise ValueError("samples_per_class must be a positive integer.")

    selected_samples = []
    for class_name in dataset.class_to_index:
        class_samples = [
            sample for sample in dataset.samples if sample.class_name == class_name
        ]
        selected_samples.extend(class_samples[:samples_per_class])

    columns = 6
    rows = math.ceil(len(selected_samples) / columns)
    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(columns * 2.2, rows * 2.2),
        squeeze=False,
    )
    for axis, sample in zip(axes.flat, selected_samples):
        with Image.open(sample.image_path) as image:
            axis.imshow(image.convert("L"), cmap="gray")
        axis.set_title(f"{sample.label}: {sample.class_name}", fontsize=8)
        axis.axis("off")
    for axis in list(axes.flat)[len(selected_samples):]:
        axis.axis("off")
    figure.suptitle("Aybloom Dataset Samples", y=1.01)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    """Load local data and write distribution, sample, and mapping artifacts."""
    arguments = parse_arguments()
    dataset = ArmenianDataset.from_directory(arguments.dataset_root)
    arguments.output_dir.mkdir(parents=True, exist_ok=True)

    save_class_distribution(dataset, arguments.output_dir / "class_distribution.png")
    save_sample_grid(
        dataset,
        arguments.output_dir / "sample_grid.png",
        arguments.samples_per_class,
    )
    mapping_path = arguments.output_dir / "label_mapping.json"
    mapping_path.write_text(
        json.dumps(dataset.class_to_index, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Saved visualizations to: {arguments.output_dir}")
    print(f"Loaded {len(dataset)} images across {len(dataset.class_to_index)} classes.")


if __name__ == "__main__":
    main()
