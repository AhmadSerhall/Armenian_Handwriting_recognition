# Ahmad Serhal and Melissa Karakouzian
"""Plotting helpers for Week 3 evaluation artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix


def class_identifiers(class_names: list[str]) -> list[str]:
    """Return compact readable identifiers with the Armenian folder labels."""
    return [f"{index}: {name}" for index, name in enumerate(class_names)]


def save_confusion_plots(record: dict[str, Any], output_dir: Path) -> None:
    """Save ordinary and row-normalized matrices for a successful model record."""
    expected = np.asarray(record["expected"])
    predicted = np.asarray(record["predicted"])
    class_names = class_identifiers(record["class_names"])
    matrix = confusion_matrix(expected, predicted, labels=range(len(class_names)))
    _save_matrix(
        matrix,
        class_names,
        output_dir / f"{record['model']}_confusion_matrix.png",
        f"{record['model']} confusion matrix",
    )
    normalized = matrix.astype(float)
    row_sums = normalized.sum(axis=1, keepdims=True)
    np.divide(normalized, row_sums, out=normalized, where=row_sums != 0)
    _save_matrix(
        normalized,
        class_names,
        output_dir / f"{record['model']}_normalized_confusion_matrix.png",
        f"{record['model']} normalized confusion matrix",
        values_format=".2f",
    )


def _save_matrix(
    matrix: np.ndarray,
    labels: list[str],
    destination: Path,
    title: str,
    values_format: str = "d",
) -> None:
    """Render a square confusion matrix without requiring optional libraries."""
    figure, axis = plt.subplots(figsize=(14, 12))
    image = axis.imshow(matrix, cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set(
        title=title,
        xlabel="Predicted label",
        ylabel="True label",
        xticks=range(len(labels)),
        yticks=range(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
    )
    plt.setp(axis.get_xticklabels(), rotation=90, fontsize=6)
    plt.setp(axis.get_yticklabels(), fontsize=6)
    figure.tight_layout()
    figure.savefig(destination, dpi=180)
    plt.close(figure)


def save_model_comparison(records: list[dict[str, Any]], output_dir: Path) -> None:
    """Save aggregate and per-character plots for available evaluated models."""
    evaluated = [record for record in records if record.get("status") == "evaluated"]
    if not evaluated:
        return
    names = [record["model"] for record in evaluated]
    _bar_chart(
        names,
        [record["accuracy"] for record in evaluated],
        "Model accuracy comparison",
        "Accuracy",
        output_dir / "accuracy_comparison.png",
    )
    figure, axis = plt.subplots(figsize=(10, 5))
    metrics = ("precision_macro", "recall_macro", "f1_macro", "f1_weighted")
    positions = np.arange(len(metrics))
    width = 0.75 / len(evaluated)
    for index, record in enumerate(evaluated):
        axis.bar(
            positions - 0.375 + width / 2 + index * width,
            [record[metric] for metric in metrics],
            width=width,
            label=record["model"],
        )
    axis.set(
        title="Precision, recall, and F1 comparison",
        ylabel="Score",
        ylim=(0, 1),
        xticks=positions,
        xticklabels=("Macro precision", "Macro recall", "Macro F1", "Weighted F1"),
    )
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "metric_comparison.png", dpi=180)
    plt.close(figure)
    top3_records = [record for record in evaluated if record["top3_accuracy"] is not None]
    if top3_records:
        _bar_chart(
            [record["model"] for record in top3_records],
            [record["top3_accuracy"] for record in top3_records],
            "Top-3 accuracy comparison",
            "Top-3 accuracy",
            output_dir / "top3_accuracy_comparison.png",
        )
    figure, axis = plt.subplots(figsize=(16, 6))
    labels = class_identifiers(evaluated[0]["class_names"])
    positions = np.arange(len(labels))
    width = 0.8 / len(evaluated)
    for index, record in enumerate(evaluated):
        values = [
            record["per_character_accuracy"][class_name]
            for class_name in record["class_names"]
        ]
        axis.bar(positions - 0.4 + width / 2 + index * width, values, width, label=record["model"])
    axis.set(
        title="Per-character accuracy comparison",
        ylabel="Accuracy",
        ylim=(0, 1),
        xticks=positions,
        xticklabels=labels,
    )
    plt.setp(axis.get_xticklabels(), rotation=90, fontsize=6)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "per_character_accuracy_comparison.png", dpi=180)
    plt.close(figure)


def _bar_chart(
    names: list[str],
    values: list[float],
    title: str,
    ylabel: str,
    destination: Path,
) -> None:
    """Save a labelled one-metric comparison chart."""
    figure, axis = plt.subplots(figsize=(8, 5))
    bars = axis.bar(names, values, color="#386641")
    axis.set(title=title, ylabel=ylabel, ylim=(0, 1))
    axis.bar_label(bars, fmt="%.3f", padding=3)
    figure.tight_layout()
    figure.savefig(destination, dpi=180)
    plt.close(figure)


def save_training_history_comparison(
    histories: dict[str, dict[str, list[float]]],
    output_dir: Path,
) -> None:
    """Plot available train/validation accuracy and loss histories."""
    if not histories:
        return
    for metric, title, destination in (
        ("loss", "Training and validation loss", "training_loss_comparison.png"),
        ("accuracy", "Training and validation accuracy", "training_accuracy_comparison.png"),
    ):
        figure, axis = plt.subplots(figsize=(9, 5))
        for model_name, history in histories.items():
            for split in ("train", "validation"):
                values = history.get(f"{split}_{metric}", [])
                if values:
                    axis.plot(range(1, len(values) + 1), values, label=f"{model_name} {split}")
        axis.set(title=title, xlabel="Epoch", ylabel=metric.title())
        axis.legend()
        figure.tight_layout()
        figure.savefig(output_dir / destination, dpi=180)
        plt.close(figure)
