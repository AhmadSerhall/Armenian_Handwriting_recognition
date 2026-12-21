# Ahmad Serhal and Melissa Karakouzian
"""Train and evaluate a reproducible k-NN image baseline."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import joblib
import numpy as np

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
from aybloom.models import KNNClassifier


def parse_arguments() -> argparse.Namespace:
    """Parse baseline controls; zero samples means use the full dataset."""
    parser = argparse.ArgumentParser(description="Train the Aybloom k-NN baseline.")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=PROJECT_ROOT / "data" / "compressed-dataset",
    )
    parser.add_argument("--neighbors", type=int, default=5)
    parser.add_argument("--max-samples-per-class", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "standalone_knn",
    )
    return parser.parse_args()


def select_indices(dataset: ArmenianDataset, limit_per_class: int) -> list[int]:
    """Select a balanced, deterministic per-class subset for feasible baselines."""
    if limit_per_class < 0:
        raise ValueError("max-samples-per-class cannot be negative.")
    selected: list[int] = []
    for label in range(len(dataset.class_to_index)):
        matching = [
            index
            for index, sample in enumerate(dataset.samples)
            if sample.label == label
        ]
        selected.extend(matching if limit_per_class == 0 else matching[:limit_per_class])
    return selected


def load_features(
    dataset: ArmenianDataset,
    indices: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Load selected images into a two-dimensional array for scikit-learn."""
    features, labels = [], []
    for index in indices:
        image, label = dataset[index]
        features.append(image.flatten().numpy())
        labels.append(label)
    return np.stack(features), np.asarray(labels)


def main() -> None:
    """Fit k-NN, evaluate held-out data, and save only genuine results."""
    arguments = parse_arguments()
    dataset = ArmenianDataset.from_directory(
        arguments.dataset_root,
        preprocessor=ImagePreprocessor(normalize=False),
    )
    selected_indices = select_indices(dataset, arguments.max_samples_per_class)
    features, labels = load_features(dataset, selected_indices)
    splits = create_stratified_split_indices(labels, random_state=arguments.seed)
    classifier = KNNClassifier(n_neighbors=arguments.neighbors).fit(
        features[splits.train],
        labels[splits.train],
    )
    predictions = classifier.predict(features[splits.test])
    class_names = [
        dataset.index_to_class[index] for index in range(len(dataset.index_to_class))
    ]
    evaluator = ModelEvaluator()
    result = evaluator.evaluate(labels[splits.test], predictions, class_names)
    errors = ErrorAnalyzer().analyze(labels[splits.test], predictions)

    arguments.output_dir.mkdir(parents=True, exist_ok=False)
    joblib.dump(classifier.estimator, arguments.output_dir / "knn_model.joblib")
    (arguments.output_dir / "metrics.json").write_text(
        json.dumps(
            {
                **result.to_dict(),
                "subset_size": len(selected_indices),
                "split_strategy": "stratified_by_class_not_writer_independent",
                "top_errors": [asdict(error) for error in errors],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    evaluator.save_confusion_matrix(
        result,
        class_names,
        arguments.output_dir / "confusion_matrix.png",
        "k-NN Test Confusion Matrix",
    )
    print(f"k-NN test accuracy: {result.accuracy:.4f}")
    print(f"Saved results to: {arguments.output_dir}")


if __name__ == "__main__":
    main()
