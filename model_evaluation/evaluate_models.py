"""Evaluate saved Week 2 models and Melissa's optional augmented CNN."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from core import (
    PROJECT_ROOT,
    default_model_paths,
    evaluate_cnn,
    evaluate_knn,
    load_regular_test_data,
    validate_augmented_artifacts,
)
from visualizations import save_confusion_plots, save_training_history_comparison


def parse_arguments() -> argparse.Namespace:
    """Parse configurable model paths and deterministic split settings."""
    defaults = default_model_paths()
    parser = argparse.ArgumentParser(description="Evaluate ArmScribe models.")
    parser.add_argument("--dataset-root", type=Path, default=PROJECT_ROOT / "data" / "compressed-dataset")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-samples-per-class", type=int, default=0)
    parser.add_argument("--knn-model", type=Path, default=defaults.knn)
    parser.add_argument("--cnn-model", type=Path, default=defaults.cnn)
    parser.add_argument("--augmented-model", type=Path, default=defaults.augmented)
    parser.add_argument("--augmented-artifacts", type=Path, default=defaults.augmented_artifacts)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    return parser.parse_args()


def save_record(record: dict, output_dir: Path) -> None:
    """Persist JSON records and visualizations only beneath the owned directory."""
    metrics_dir = output_dir / "metrics"
    plots_dir = output_dir / "plots"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / f"{record['model']}.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if record["status"] == "evaluated":
        save_confusion_plots(record, plots_dir)


def main() -> None:
    """Evaluate available models and write a manifest, never retraining models."""
    arguments = parse_arguments()
    records = []
    cnn_data = load_regular_test_data(
        arguments.dataset_root,
        seed=arguments.seed,
        max_samples_per_class=arguments.max_samples_per_class,
        normalize=True,
    )
    knn_data = load_regular_test_data(
        arguments.dataset_root,
        seed=arguments.seed,
        max_samples_per_class=arguments.max_samples_per_class,
        normalize=False,
    )
    if arguments.knn_model.is_file():
        records.append(evaluate_knn(arguments.knn_model, knn_data))
    else:
        records.append({"model": "knn", "status": "pending", "reason": "missing model"})
    if arguments.cnn_model.is_file():
        records.append(evaluate_cnn(arguments.cnn_model, cnn_data, model_name="cnn"))
    else:
        records.append({"model": "cnn", "status": "pending", "reason": "missing model"})

    available, status = validate_augmented_artifacts(
        arguments.augmented_artifacts,
        cnn_data.dataset.class_to_index,
    )
    if available:
        records.append(
            evaluate_cnn(
                arguments.augmented_model,
                cnn_data,
                model_name="cnn_augmented",
            )
        )
    else:
        records.append({"model": "cnn_augmented", "status": "pending", "reason": status})

    for record in records:
        save_record(record, arguments.output_dir)
        print(f"{record['model']}: {record['status']}")
    histories = {}
    standard_metrics_path = PROJECT_ROOT / "results" / "cnn_no_augmentation" / "metrics.json"
    if standard_metrics_path.is_file():
        standard = json.loads(standard_metrics_path.read_text(encoding="utf-8"))
        history = standard.get("history", {})
        histories["cnn"] = {
            "train_loss": [item["loss"] for item in history.get("train", [])],
            "validation_loss": [item["loss"] for item in history.get("validation", [])],
            "train_accuracy": [item["accuracy"] for item in history.get("train", [])],
            "validation_accuracy": [item["accuracy"] for item in history.get("validation", [])],
        }
    augmented_history = arguments.augmented_artifacts / "training_history.json"
    if augmented_history.is_file():
        history = json.loads(augmented_history.read_text(encoding="utf-8"))
        histories["cnn_augmented"] = {
            "train_loss": history.get("train_loss", []),
            "validation_loss": history.get("val_loss", []),
            "train_accuracy": history.get("train_accuracy", []),
            "validation_accuracy": history.get("val_accuracy", []),
        }
    save_training_history_comparison(histories, arguments.output_dir / "plots")
    (arguments.output_dir / "metrics" / "evaluation_manifest.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
