# Ahmad Serhal and Melissa Karakouzian
"""Train the initial Aybloom CNN without data augmentation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from aybloom.data import (
    ArmenianDataset,
    ImagePreprocessor,
    create_stratified_split_indices,
)
from aybloom.evaluation import ErrorAnalyzer, ModelEvaluator
from aybloom.models import ArmenianCNN
from aybloom.training import ModelTrainer, save_training_curves
from aybloom.utils import set_global_seed


def parse_arguments() -> argparse.Namespace:
    """Parse CPU-safe initial CNN experiment settings."""
    parser = argparse.ArgumentParser(description="Train Aybloom CNN without augmentation.")
    parser.add_argument("--dataset-root", type=Path, default=PROJECT_ROOT / "data" / "compressed-dataset")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--max-samples-per-class", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results" / "standalone_cnn")
    return parser.parse_args()


def select_indices(dataset: ArmenianDataset, limit_per_class: int) -> list[int]:
    """Return a deterministic balanced subset; zero selects every sample."""
    if limit_per_class < 0:
        raise ValueError("max-samples-per-class cannot be negative.")
    selected: list[int] = []
    for label in range(len(dataset.class_to_index)):
        indices = [
            index
            for index, sample in enumerate(dataset.samples)
            if sample.label == label
        ]
        selected.extend(indices if limit_per_class == 0 else indices[:limit_per_class])
    return selected


def make_loader(dataset: ArmenianDataset, indices: list[int], batch_size: int, shuffle: bool) -> DataLoader:
    """Build a standard loader over an index partition."""
    return DataLoader(Subset(dataset, indices), batch_size=batch_size, shuffle=shuffle)


def main() -> None:
    """Train, checkpoint, and evaluate one no-augmentation CNN experiment."""
    arguments = parse_arguments()
    set_global_seed(arguments.seed)
    dataset = ArmenianDataset.from_directory(arguments.dataset_root)
    selected = select_indices(dataset, arguments.max_samples_per_class)
    labels = [dataset.samples[index].label for index in selected]
    splits = create_stratified_split_indices(labels, random_state=arguments.seed)
    index_partitions = {
        name: [selected[index] for index in partition]
        for name, partition in {
            "train": splits.train,
            "validation": splits.validation,
            "test": splits.test,
        }.items()
    }
    train_loader = make_loader(dataset, index_partitions["train"], arguments.batch_size, True)
    validation_loader = make_loader(dataset, index_partitions["validation"], arguments.batch_size, False)
    test_loader = make_loader(dataset, index_partitions["test"], arguments.batch_size, False)
    class_names = [
        dataset.index_to_class[index] for index in range(len(dataset.index_to_class))
    ]
    model = ArmenianCNN(num_classes=len(class_names))
    trainer = ModelTrainer(model, learning_rate=arguments.learning_rate)
    arguments.output_dir.mkdir(parents=True, exist_ok=False)
    checkpoint_path = arguments.output_dir / "best_model.pt"
    history = trainer.train(
        train_loader,
        validation_loader,
        epochs=arguments.epochs,
        checkpoint_path=checkpoint_path,
    )
    model.load_state_dict(torch.load(checkpoint_path, map_location=trainer.device))
    expected, predicted = trainer.predict(test_loader)
    evaluator = ModelEvaluator()
    result = evaluator.evaluate(expected, predicted, class_names)
    errors = ErrorAnalyzer().analyze(expected, predicted)
    (arguments.output_dir / "metrics.json").write_text(
        json.dumps(
            {
                **result.to_dict(),
                "history": history.to_dict(),
                "subset_size": len(selected),
                "split_strategy": "stratified_by_class_not_writer_independent",
                "top_errors": [
                    {
                        "expected_label": item.expected_label,
                        "predicted_label": item.predicted_label,
                        "count": item.count,
                    }
                    for item in errors
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    save_training_curves(history, arguments.output_dir / "training_curves.png")
    evaluator.save_confusion_matrix(
        result,
        class_names,
        arguments.output_dir / "confusion_matrix.png",
        "CNN Test Confusion Matrix",
    )
    print(f"CNN test accuracy: {result.accuracy:.4f}")
    print(f"Saved best model and results to: {arguments.output_dir}")


if __name__ == "__main__":
    main()
