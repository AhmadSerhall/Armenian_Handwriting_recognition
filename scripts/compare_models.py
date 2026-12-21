# Ahmad Serhal and Melissa Karakouzian
"""Compare saved CNN and k-NN metrics without fabricating measurements."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_arguments() -> argparse.Namespace:
    """Parse saved metrics locations and a comparison output directory."""
    parser = argparse.ArgumentParser(description="Compare Aybloom CNN and k-NN.")
    parser.add_argument(
        "--cnn-metrics",
        type=Path,
        default=PROJECT_ROOT / "results" / "cnn_no_augmentation" / "metrics.json",
    )
    parser.add_argument(
        "--knn-metrics",
        type=Path,
        default=PROJECT_ROOT / "results" / "knn" / "metrics.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "reports" / "model_comparison",
    )
    return parser.parse_args()


def load_metrics(path: Path) -> dict[str, object]:
    """Load one metrics JSON file and validate its aggregate metric keys."""
    metrics = json.loads(path.read_text(encoding="utf-8"))
    required = {"accuracy", "precision_weighted", "recall_weighted", "f1_weighted"}
    missing = required.difference(metrics)
    if missing:
        raise ValueError(f"{path} is missing: {', '.join(sorted(missing))}")
    return metrics


def main() -> None:
    """Write a Markdown and chart comparison from saved experiment metrics."""
    arguments = parse_arguments()
    cnn = load_metrics(arguments.cnn_metrics)
    knn = load_metrics(arguments.knn_metrics)
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    metrics = ("accuracy", "precision_weighted", "recall_weighted", "f1_weighted")
    display_names = ("Accuracy", "Precision", "Recall", "F1")

    figure, axis = plt.subplots(figsize=(9, 5))
    positions = list(range(len(metrics)))
    width = 0.36
    axis.bar(
        [position - width / 2 for position in positions],
        [cnn[metric] for metric in metrics],
        width=width,
        label="CNN without augmentation",
    )
    axis.bar(
        [position + width / 2 for position in positions],
        [knn[metric] for metric in metrics],
        width=width,
        label="k-NN",
    )
    axis.set(xticks=positions, xticklabels=display_names, ylim=(0, 1), ylabel="Score")
    axis.set_title("CNN and k-NN Comparison")
    axis.legend()
    figure.tight_layout()
    figure.savefig(arguments.output_dir / "model_comparison.png", dpi=180)
    plt.close(figure)

    report = [
        "# CNN and k-NN Comparison",
        "",
        "| Metric | CNN without augmentation | k-NN |",
        "| --- | ---: | ---: |",
    ]
    for metric, display_name in zip(metrics, display_names, strict=True):
        report.append(f"| {display_name} | {cnn[metric]:.4f} | {knn[metric]:.4f} |")
    report.extend(
        [
            "",
            f"- CNN split: {cnn.get('split_strategy', 'not recorded')}",
            f"- k-NN split: {knn.get('split_strategy', 'not recorded')}",
            "- Results use the supplied 38-class dataset mapping.",
        ]
    )
    (arguments.output_dir / "comparison.md").write_text(
        "\n".join(report) + "\n",
        encoding="utf-8",
    )
    print(f"Saved comparison to: {arguments.output_dir}")


if __name__ == "__main__":
    main()
