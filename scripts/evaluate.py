# Ahmad Serhal and Melissa Karakouzian
"""Render a concise report from saved, real model evaluation metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_arguments() -> argparse.Namespace:
    """Parse a saved metrics source and optional report destination."""
    parser = argparse.ArgumentParser(description="Summarize saved Aybloom metrics.")
    parser.add_argument("metrics_path", type=Path, help="Path to a metrics.json file.")
    parser.add_argument("--output-path", type=Path, help="Optional Markdown report path.")
    return parser.parse_args()


def main() -> None:
    """Print aggregate results and optionally write an auditable Markdown report."""
    arguments = parse_arguments()
    metrics = json.loads(arguments.metrics_path.read_text(encoding="utf-8"))
    required_metrics = (
        "accuracy",
        "precision_weighted",
        "recall_weighted",
        "f1_weighted",
    )
    missing = [metric for metric in required_metrics if metric not in metrics]
    if missing:
        raise ValueError(f"Metrics file is missing required values: {', '.join(missing)}")

    lines = [
        f"# Evaluation report: {arguments.metrics_path.parent.name}",
        "",
        f"- Accuracy: {metrics['accuracy']:.4f}",
        f"- Weighted precision: {metrics['precision_weighted']:.4f}",
        f"- Weighted recall: {metrics['recall_weighted']:.4f}",
        f"- Weighted F1: {metrics['f1_weighted']:.4f}",
        f"- Split strategy: {metrics.get('split_strategy', 'not recorded')}",
        "",
        "## Most frequent errors",
        "",
        "| True label | Predicted label | Count |",
        "| --- | --- | ---: |",
    ]
    for error in metrics.get("top_errors", []):
        lines.append(
            f"| {error['expected_label']} | {error['predicted_label']} | "
            f"{error['count']} |"
        )
    report = "\n".join(lines) + "\n"
    print(report)
    if arguments.output_path:
        arguments.output_path.parent.mkdir(parents=True, exist_ok=True)
        arguments.output_path.write_text(report, encoding="utf-8")
        print(f"Saved report to: {arguments.output_path}")


if __name__ == "__main__":
    main()
