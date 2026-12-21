# Ahmad Serhal and Melissa Karakouzian
"""Validate local image data, label mapping, and one PyTorch batch."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from aybloom.data import (
    ArmenianDataset,
    ImagePreprocessor,
    create_dataloader,
    validate_dataset_directory,
)

DEFAULT_DATASET_ROOT = PROJECT_ROOT / "data" / "compressed-dataset"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "reports" / "dataset_validation.json"


def parse_arguments() -> argparse.Namespace:
    """Parse local-only dataset validation options."""
    parser = argparse.ArgumentParser(
        description="Validate Aybloom image data and inspect one loader batch."
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=DEFAULT_DATASET_ROOT,
        help="Directory containing one folder per character class.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Number of images to inspect in the first PyTorch batch.",
    )
    parser.add_argument(
        "--expected-classes",
        type=int,
        default=38,
        help="Expected class count; a mismatch is reported as a warning.",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=DEFAULT_REPORT_PATH,
        help="JSON destination for the validation report and label mapping.",
    )
    parser.add_argument(
        "--strict-class-count",
        action="store_true",
        help="Return a non-zero exit code if the class count differs.",
    )
    return parser.parse_args()


def main() -> int:
    """Run full validation, then load one actual batch through PyTorch."""
    sys.stdout.reconfigure(encoding="utf-8")
    arguments = parse_arguments()
    report = validate_dataset_directory(
        arguments.dataset_root,
        expected_num_classes=arguments.expected_classes,
    )
    if not report.is_valid:
        print("Dataset validation failed:")
        for error in report.errors:
            print(f"  ERROR: {error}")
        return 1

    dataset = ArmenianDataset.from_directory(
        arguments.dataset_root,
        preprocessor=ImagePreprocessor(image_size=(64, 64)),
    )
    loader = create_dataloader(
        dataset,
        batch_size=arguments.batch_size,
        shuffle=False,
        num_workers=0,
    )
    images, labels = next(iter(loader))
    expected_labels = set(range(len(dataset.class_to_index)))
    observed_labels = {sample.label for sample in dataset.samples}
    if observed_labels != expected_labels:
        raise RuntimeError("Label mapping is not contiguous or does not cover samples.")

    serializable_report = {
        "dataset_root": str(report.dataset_root),
        "is_valid": report.is_valid,
        "total_images": report.total_images,
        "num_classes": len(report.class_to_index),
        "class_to_index": dict(report.class_to_index),
        "class_counts": dict(report.class_counts),
        "image_modes": dict(report.image_modes),
        "image_sizes": {
            f"{width}x{height}": count
            for (width, height), count in report.image_sizes.items()
        },
        "unreadable_files": [str(path) for path in report.unreadable_files],
        "errors": list(report.errors),
        "warnings": list(report.warnings),
        "batch_check": {
            "image_shape": list(images.shape),
            "image_dtype": str(images.dtype),
            "label_shape": list(labels.shape),
            "label_dtype": str(labels.dtype),
            "first_batch_labels": labels.tolist(),
        },
    }
    arguments.report_path.parent.mkdir(parents=True, exist_ok=True)
    arguments.report_path.write_text(
        json.dumps(serializable_report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("Dataset validation passed.")
    print(f"Images: {report.total_images}")
    print(f"Classes: {len(report.class_to_index)}")
    print(f"Batch images: {tuple(images.shape)} ({images.dtype})")
    print(f"Batch labels: {tuple(labels.shape)} ({labels.dtype})")
    print(f"Label mapping written to: {arguments.report_path}")
    for warning in report.warnings:
        print(f"WARNING: {warning}")

    class_count_mismatch = (
        arguments.expected_classes is not None
        and len(report.class_to_index) != arguments.expected_classes
    )
    return 2 if arguments.strict_class_count and class_count_mismatch else 0


if __name__ == "__main__":
    raise SystemExit(main())
