"""Generate error reports and representative misclassification image grids."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def parse_arguments() -> argparse.Namespace:
    """Parse an evaluated metrics record and owned output location."""
    base = Path(__file__).resolve().parent / "results"
    parser = argparse.ArgumentParser(description="Analyze model errors.")
    parser.add_argument("metrics_path", type=Path)
    parser.add_argument("--output-dir", type=Path, default=base / "reports")
    parser.add_argument("--max-images", type=int, default=12)
    return parser.parse_args()


def main() -> None:
    """Write only observations calculated from saved model predictions."""
    arguments = parse_arguments()
    record = json.loads(arguments.metrics_path.read_text(encoding="utf-8"))
    if record.get("status") != "evaluated":
        raise ValueError("Error analysis requires an evaluated metrics record.")
    expected = np.asarray(record["expected"])
    predicted = np.asarray(record["predicted"])
    class_names = record["class_names"]
    errors = Counter(
        (int(actual), int(guess))
        for actual, guess in zip(expected, predicted, strict=True)
        if actual != guess
    )
    lowest = sorted(record["per_character_accuracy"].items(), key=lambda item: item[1])[:10]
    top3_correct = 0
    top3_but_not_top1 = 0
    if record.get("probabilities") is not None:
        probabilities = np.asarray(record["probabilities"])
        top3 = np.argsort(probabilities, axis=1)[:, -3:]
        top3_correct = int(np.any(top3 == expected[:, None], axis=1).sum())
        top3_but_not_top1 = int(
            np.logical_and(np.any(top3 == expected[:, None], axis=1), expected != predicted).sum()
        )
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# Error Analysis: {record['model']}",
        "",
        f"- Evaluated samples: {record['num_samples']}",
        f"- Incorrect top-1 predictions: {int((expected != predicted).sum())}",
        f"- Correct class in top 3: {top3_correct if record.get('probabilities') is not None else 'unavailable'}",
        f"- Correct in top 3 but not top 1: {top3_but_not_top1 if record.get('probabilities') is not None else 'unavailable'}",
        "",
        "## Most frequently confused pairs",
        "",
        "| True class | Predicted class | Count |",
        "| --- | --- | ---: |",
    ]
    for (actual, guess), count in errors.most_common(10):
        lines.append(f"| {actual}: {class_names[actual]} | {guess}: {class_names[guess]} | {count} |")
    lines.extend(["", "## Lowest per-character accuracy", "", "| Class | Accuracy |", "| --- | ---: |"])
    lines.extend(f"| {name} | {score:.4f} |" for name, score in lowest)
    (arguments.output_dir / f"{record['model']}_error_analysis.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )
    save_representative_errors(record, arguments.output_dir, arguments.max_images)
    print(f"Saved error analysis to: {arguments.output_dir}")


def save_representative_errors(record: dict, output_dir: Path, maximum: int) -> None:
    """Save the first actual misclassified source samples; never synthesize images."""
    mistakes = [
        index
        for index, (actual, guess) in enumerate(zip(record["expected"], record["predicted"], strict=True))
        if actual != guess
    ][:maximum]
    if not mistakes:
        return
    columns = 4
    rows = int(np.ceil(len(mistakes) / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(12, rows * 3), squeeze=False)
    for axis, index in zip(axes.flat, mistakes):
        with Image.open(record["source_paths"][index]) as image:
            axis.imshow(image.convert("L"), cmap="gray")
        actual, guess = record["expected"][index], record["predicted"][index]
        axis.set_title(f"True {actual}, predicted {guess}", fontsize=8)
        axis.axis("off")
    for axis in list(axes.flat)[len(mistakes):]:
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(output_dir / f"{record['model']}_representative_errors.png", dpi=180)
    plt.close(figure)


if __name__ == "__main__":
    main()
