"""Create Week 3 three-model comparison tables and visualizations."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from visualizations import save_model_comparison

METRICS = (
    "accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "f1_weighted",
    "top3_accuracy",
    "num_samples",
)


def parse_arguments() -> argparse.Namespace:
    """Parse evaluation results locations."""
    base = Path(__file__).resolve().parent / "results"
    parser = argparse.ArgumentParser(description="Compare evaluated ArmScribe models.")
    parser.add_argument("--metrics-dir", type=Path, default=base / "metrics")
    parser.add_argument("--output-dir", type=Path, default=base)
    return parser.parse_args()


def main() -> None:
    """Build comparison artifacts from saved evaluation records."""
    arguments = parse_arguments()
    records = []
    for model in ("knn", "cnn", "cnn_augmented"):
        path = arguments.metrics_dir / f"{model}.json"
        if path.is_file():
            records.append(json.loads(path.read_text(encoding="utf-8")))
        else:
            records.append({"model": model, "status": "pending", "reason": "no record"})
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    with (arguments.output_dir / "comparison.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=("model", "status", *METRICS, "reason"))
        writer.writeheader()
        for record in records:
            writer.writerow({key: record.get(key) for key in writer.fieldnames})
    evaluated = [record for record in records if record.get("status") == "evaluated"]
    save_model_comparison(evaluated, arguments.output_dir / "plots")
    cnn = next((record for record in records if record["model"] == "cnn" and record["status"] == "evaluated"), None)
    augmented = next((record for record in records if record["model"] == "cnn_augmented" and record["status"] == "evaluated"), None)
    improvement = None if not cnn or not augmented else 100 * (augmented["accuracy"] - cnn["accuracy"])
    summary = {
        "models": [{key: record.get(key) for key in ("model", "status", *METRICS, "reason")} for record in records],
        "cnn_to_augmented_accuracy_improvement_percentage_points": improvement,
    }
    (arguments.output_dir / "comparison.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    lines = [
        "# Week 3 Experimental Comparison",
        "",
        "| Model | Status | Accuracy | Macro precision | Macro recall | Macro F1 | Weighted F1 | Top-3 accuracy | Samples |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for record in records:
        if record.get("status") == "evaluated":
            lines.append(
                f"| {record['model']} | evaluated | {record['accuracy']:.4f} | "
                f"{record['precision_macro']:.4f} | {record['recall_macro']:.4f} | "
                f"{record['f1_macro']:.4f} | {record['f1_weighted']:.4f} | "
                f"{record['top3_accuracy']:.4f} | {record['num_samples']} |"
            )
        else:
            lines.append(f"| {record['model']} | {record.get('status')} | unavailable | unavailable | unavailable | unavailable | unavailable | unavailable | unavailable |")
    lines.extend(
        [
            "",
            "## CNN augmentation comparison",
            "",
            (
                f"Augmented CNN improvement over standard CNN: {improvement:.2f} percentage points."
                if improvement is not None
                else "Augmented CNN improvement is unavailable until valid Melissa artifacts are evaluated."
            ),
            "",
            "All regular-test results use the deterministic class-stratified split; they are not unseen-writer results.",
        ]
    )
    reports_dir = arguments.output_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved comparison artifacts to: {arguments.output_dir}")


if __name__ == "__main__":
    main()
