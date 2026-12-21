# Ahmad Serhal and Melissa Karakouzian
"""Shared classification metrics and confusion-matrix reporting."""

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    """Serializable classification metrics produced from real predictions."""

    accuracy: float
    precision_weighted: float
    recall_weighted: float
    f1_weighted: float
    confusion_matrix: list[list[int]]
    per_class: Mapping[str, Mapping[str, float]]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible representation."""
        return asdict(self)


class ModelEvaluator:
    """Calculate shared classification metrics for CNN and k-NN experiments."""

    def evaluate(
        self,
        expected_labels: Sequence[int] | np.ndarray,
        predicted_labels: Sequence[int] | np.ndarray,
        class_names: Sequence[str],
    ) -> EvaluationResult:
        """Calculate aggregate, per-class, and confusion-matrix metrics."""
        expected = np.asarray(expected_labels)
        predicted = np.asarray(predicted_labels)
        if expected.ndim != 1 or predicted.ndim != 1:
            raise ValueError("Labels must be one-dimensional sequences.")
        if len(expected) == 0 or len(expected) != len(predicted):
            raise ValueError("Expected and predicted labels must be non-empty and equal.")

        labels = list(range(len(class_names)))
        precision, recall, f1_score, _ = precision_recall_fscore_support(
            expected,
            predicted,
            labels=labels,
            average="weighted",
            zero_division=0,
        )
        report = classification_report(
            expected,
            predicted,
            labels=labels,
            target_names=list(class_names),
            output_dict=True,
            zero_division=0,
        )
        per_class = {
            class_name: {
                metric: float(report[class_name][metric])
                for metric in ("precision", "recall", "f1-score", "support")
            }
            for class_name in class_names
        }
        return EvaluationResult(
            accuracy=float(accuracy_score(expected, predicted)),
            precision_weighted=float(precision),
            recall_weighted=float(recall),
            f1_weighted=float(f1_score),
            confusion_matrix=confusion_matrix(expected, predicted, labels=labels).tolist(),
            per_class=per_class,
        )

    @staticmethod
    def save_confusion_matrix(
        result: EvaluationResult,
        class_names: Sequence[str],
        output_path: Path | str,
        title: str,
    ) -> None:
        """Save a readable confusion-matrix image for a completed experiment."""
        matrix = np.asarray(result.confusion_matrix)
        figure, axis = plt.subplots(figsize=(14, 12))
        image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
        figure.colorbar(image, ax=axis)
        indices = np.arange(len(class_names))
        axis.set(
            xticks=indices,
            yticks=indices,
            xticklabels=class_names,
            yticklabels=class_names,
            ylabel="True label",
            xlabel="Predicted label",
            title=title,
        )
        plt.setp(axis.get_xticklabels(), rotation=90, ha="center", fontsize=7)
        plt.setp(axis.get_yticklabels(), fontsize=7)
        figure.tight_layout()
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(destination, dpi=180)
        plt.close(figure)
