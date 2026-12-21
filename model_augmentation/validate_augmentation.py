# Ahmad Serhal and Melissa Karakouzian
"""Save paired original and augmented images for a visual check."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from .augmentation import HandwritingAugmentation
from .train_augmented import (
    ARTIFACTS_DIR, DATASET_DIR, SELECTION_FILE, add_augmentation_arguments,
    augmentation_config, baseline_selection, class_mapping, load_split, owned_output,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET_DIR)
    parser.add_argument("--selection", type=Path, default=SELECTION_FILE)
    parser.add_argument("--output", type=Path, default=ARTIFACTS_DIR / "augmentation_preview.png")
    parser.add_argument("--classes", type=int, default=8)
    parser.add_argument("--variants", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    add_augmentation_arguments(parser)
    args = parser.parse_args()
    if not 2 <= args.classes <= 38 or not 1 <= args.variants <= 6:
        parser.error("Choose 2–38 classes and 1–6 variants.")
    output = owned_output(args.output)
    if output.exists():
        parser.error(f"{output} already exists. Choose a fresh --output.")

    mapping = class_mapping(args.dataset)
    indices, _ = baseline_selection(args.dataset, args.selection)
    images, labels = load_split(args.dataset, "train", indices, smoke=True)
    generator = torch.Generator().manual_seed(args.seed)
    sampled_classes = torch.randperm(len(mapping), generator=generator)[:args.classes]
    sample_indices = [int(torch.where(labels == label)[0][0]) for label in sampled_classes]
    names = {value: key for key, value in mapping.items()}
    original = images[sample_indices]
    expected_labels = labels[sample_indices]
    pairs = list(zip(original, expected_labels, strict=True))
    transform = HandwritingAugmentation(augmentation_config(args), args.seed)
    variations = []
    for _ in range(args.variants):
        model_inputs, observed_labels = transform.collate(pairs)
        if (model_inputs.shape != original.shape or model_inputs.dtype != torch.float32
                or not torch.isfinite(model_inputs).all() or model_inputs.min() < -1
                or model_inputs.max() > 1 or not torch.equal(observed_labels, expected_labels)):
            raise RuntimeError("Augmentation changed the label or broke the CNN input format.")
        variations.append((model_inputs + 1) / 2)

    figure, axes = plt.subplots(args.classes, 1 + args.variants,
                               figsize=(2 * (1 + args.variants), 1.6 * args.classes),
                               constrained_layout=True)
    for row, label in enumerate(expected_labels.tolist()):
        for column, batch in enumerate((original, *variations)):
            axis = axes[row, column]
            axis.imshow(batch[row, 0].numpy(), cmap="gray", vmin=0, vmax=1)
            axis.set_axis_off()
            if column == 0:
                axis.set_title(f"{names[label]}  (ID {label}) · Original", fontsize=9)
            elif row == 0:
                axis.set_title(f"Augmented {column}", fontsize=9)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=140)
    plt.close(figure)
    print(f"Verified unchanged labels and (1, 64, 64) CNN inputs. Saved {output}.")


if __name__ == "__main__":
    main()
