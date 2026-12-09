"""Validate and evaluate independently collected volunteer handwriting samples."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from core import (
    EvaluationData,
    build_external_dataset,
    default_model_paths,
    evaluate_cnn,
    evaluate_knn,
    load_regular_test_data,
    validate_augmented_artifacts,
)


def parse_arguments() -> argparse.Namespace:
    """Parse volunteer samples and optional model artifact locations."""
    defaults = default_model_paths()
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Evaluate external volunteer samples.")
    parser.add_argument("--samples-root", type=Path, default=root / "unseen_samples")
    parser.add_argument("--dataset-root", type=Path, default=Path(__file__).resolve().parents[1] / "data" / "compressed-dataset")
    parser.add_argument("--knn-model", type=Path, default=defaults.knn)
    parser.add_argument("--cnn-model", type=Path, default=defaults.cnn)
    parser.add_argument("--augmented-model", type=Path, default=defaults.augmented)
    parser.add_argument("--augmented-artifacts", type=Path, default=defaults.augmented_artifacts)
    parser.add_argument("--output-dir", type=Path, default=root / "results" / "unseen_writer")
    return parser.parse_args()


def main() -> None:
    """Evaluate samples kept separate from training; no split is generated."""
    arguments = parse_arguments()
    supported_extensions = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}
    has_images = arguments.samples_root.is_dir() and any(
        path.is_file() and path.suffix.lower() in supported_extensions
        for path in arguments.samples_root.rglob("*")
    )
    if not has_images:
        print(
            "No volunteer images found. Add labelled samples under "
            f"{arguments.samples_root} and run this command again."
        )
        return
    reference = load_regular_test_data(arguments.dataset_root, max_samples_per_class=0)
    mapping = reference.dataset.class_to_index
    cnn_dataset = build_external_dataset(arguments.samples_root, mapping, normalize=True)
    knn_dataset = build_external_dataset(arguments.samples_root, mapping, normalize=False)
    cnn_data = EvaluationData(cnn_dataset, list(range(len(cnn_dataset))), reference.class_names)
    knn_data = EvaluationData(knn_dataset, list(range(len(knn_dataset))), reference.class_names)
    records = []
    if arguments.knn_model.is_file():
        records.append(evaluate_knn(arguments.knn_model, knn_data))
    if arguments.cnn_model.is_file():
        records.append(evaluate_cnn(arguments.cnn_model, cnn_data, model_name="cnn"))
    available, message = validate_augmented_artifacts(arguments.augmented_artifacts, mapping)
    if available:
        records.append(evaluate_cnn(arguments.augmented_model, cnn_data, model_name="cnn_augmented"))
    else:
        records.append({"model": "cnn_augmented", "status": "pending", "reason": message})
    regular_metrics_dir = Path(__file__).resolve().parent / "results" / "metrics"
    for record in records:
        regular_path = regular_metrics_dir / f"{record['model']}.json"
        if record.get("status") == "evaluated" and regular_path.is_file():
            regular = json.loads(regular_path.read_text(encoding="utf-8"))
            if regular.get("status") == "evaluated":
                record["regular_test_accuracy"] = regular["accuracy"]
                record["unseen_minus_regular_accuracy_percentage_points"] = (
                    100 * (record["accuracy"] - regular["accuracy"])
                )
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    (arguments.output_dir / "unseen_writer_metrics.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("Volunteer samples were evaluated separately from training data.")
    print(f"Saved results to: {arguments.output_dir}")


if __name__ == "__main__":
    main()
