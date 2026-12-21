# Ahmad Serhal and Melissa Karakouzian
"""Train Aybloom's CNN with augmentation on the baseline train rows."""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from aybloom.models import ArmenianCNN
from aybloom.training import ModelTrainer
from aybloom.utils import set_global_seed

from .augmentation import AugmentationConfig, HandwritingAugmentation, cnn_pixels


MODULE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = MODULE_DIR.parent
ARTIFACTS_DIR = MODULE_DIR / "artifacts"
DATASET_DIR = PROJECT_DIR / "data" / "processed" / "mashtots_uppercase_38"
SELECTION_FILE = PROJECT_DIR / "results" / "split_selection.json"
SPLITS = ("train", "validation", "test")
OUTPUT_FILES = (
    "cnn_augmented.pth", "training_history.json", "augmentation_config.json",
    "class_mapping.json", "model_metadata.json",
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def owned_output(path):
    resolved = path.resolve()
    if not resolved.is_relative_to(ARTIFACTS_DIR.resolve()):
        raise ValueError(f"Output must be inside {ARTIFACTS_DIR}.")
    return resolved


def class_mapping(dataset):
    mapping = read_json(dataset / "audit.json")["class_to_id"]
    if len(mapping) != 38 or set(mapping.values()) != set(range(38)) or "ԵՎ" in mapping:
        raise ValueError("Expected the prepared 38-class mapping.")
    return mapping


def load_split(dataset, split, indices=None, smoke=False):
    with np.load(dataset / f"{split}.npz", allow_pickle=False) as data:
        images, labels = data["images"], data["labels"]
    if (images.shape != (len(labels), 64, 64) or images.dtype != np.float32
            or labels.dtype != np.int64 or set(labels) != set(range(38))):
        raise ValueError(f"Unexpected shape, type, or labels in {split} split.")
    if indices is not None:
        if (indices.ndim != 1 or len(indices) == 0 or indices.min() < 0
                or indices.max() >= len(labels) or len(np.unique(indices)) != len(indices)):
            raise ValueError("Invalid baseline training indices.")
        images, labels = images[indices], labels[indices]
    if smoke:
        subset = np.sort(np.concatenate([
            np.flatnonzero(labels == label)[:2] for label in range(38)
        ]))
        images, labels = images[subset], labels[subset]
    if (set(labels) != set(range(38)) or not np.isfinite(images).all()
            or images.min() < 0 or images.max() > 1):
        raise ValueError(f"Invalid pixel range or missing classes in {split} selection.")
    return torch.from_numpy(images[:, None]), torch.from_numpy(labels)


def baseline_selection(dataset, selection_path):
    selection = read_json(selection_path)
    for split in SPLITS:
        digest = sha256((dataset / f"{split}.csv").read_bytes()).hexdigest()
        if digest != selection["manifest_sha256"][split]:
            raise ValueError(f"{split} manifest differs from the baseline selection.")
    if not (dataset / "test.npz").is_file():
        raise FileNotFoundError("The original prepared test split is missing.")
    indices = np.asarray(selection["train_array_indices"])
    if indices.dtype.kind not in "iu":
        raise ValueError("Baseline training indices must be integers.")
    return indices, selection


def add_augmentation_arguments(parser):
    defaults = AugmentationConfig()
    for name, default in asdict(defaults).items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=float, default=default)


def augmentation_config(args):
    return AugmentationConfig(**{name: getattr(args, name) for name in asdict(AugmentationConfig())})


def train(args):
    output = owned_output(args.output_dir or (ARTIFACTS_DIR / "smoke" if args.smoke else ARTIFACTS_DIR))
    output.mkdir(parents=True, exist_ok=True)
    for filename in OUTPUT_FILES:
        if (output / filename).exists():
            raise FileExistsError(f"{output / filename} already exists. Choose a fresh --output-dir.")

    epochs = args.epochs if args.epochs is not None else (1 if args.smoke else 5)
    if min(epochs, args.batch_size, args.threads) <= 0 or args.learning_rate <= 0:
        raise ValueError("Epochs, batch size, threads, and learning rate must be positive.")

    torch.set_num_threads(args.threads)
    mapping = class_mapping(args.dataset)
    indices, selection = baseline_selection(args.dataset, args.selection)
    train_images, train_labels = load_split(args.dataset, "train", indices, args.smoke)
    val_images, val_labels = load_split(args.dataset, "validation", smoke=args.smoke)

    set_global_seed(args.seed)
    config = augmentation_config(args)
    transform = HandwritingAugmentation(config, args.seed)
    training = DataLoader(
        TensorDataset(train_images, train_labels), batch_size=args.batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(args.seed), collate_fn=transform.collate,
    )
    validation = DataLoader(
        TensorDataset(cnn_pixels(val_images), val_labels), batch_size=args.batch_size
    )

    model = ArmenianCNN(num_classes=len(mapping)).to(memory_format=torch.channels_last)
    trainer = ModelTrainer(model, learning_rate=args.learning_rate, device=args.device)
    print(f"Training on {len(train_labels):,} images and validating on "
          f"{len(val_labels):,} images for {epochs} epoch(s).", flush=True)

    # Publish the files together only after training and export succeed.
    with TemporaryDirectory(dir=output) as temporary:
        staging = Path(temporary)
        checkpoint = staging / OUTPUT_FILES[0]
        history = trainer.train(training, validation, epochs, checkpoint)
        best_epoch = max(range(epochs), key=lambda i: history.validation[i].accuracy) + 1
        write_json(staging / "training_history.json", {
            "epochs": list(range(1, epochs + 1)),
            "train_loss": [item.loss for item in history.train],
            "val_loss": [item.loss for item in history.validation],
            "train_accuracy": [item.accuracy for item in history.train],
            "val_accuracy": [item.accuracy for item in history.validation],
        })
        write_json(staging / "augmentation_config.json", {
            "transforms": asdict(config),
            "training": {
                "epochs": epochs, "learning_rate": args.learning_rate,
                "batch_size": args.batch_size, "seed": args.seed,
                "device": str(trainer.device), "threads": args.threads,
                "optimizer": "Adam", "loss": "CrossEntropyLoss", "smoke": args.smoke,
            },
        })
        write_json(staging / "class_mapping.json", mapping)
        write_json(staging / "model_metadata.json", {
            "architecture": "aybloom.models.ArmenianCNN",
            "model_kwargs": {"num_classes": len(mapping), "input_channels": 1, "dropout": 0.30},
            "num_classes": len(mapping),
            "seed": args.seed,
            "torch_version": torch.__version__,
            "preprocessing": {
                "image_shape": [1, 64, 64], "image_mode": "L", "dtype": "float32",
                "resize": "Lanczos", "prepared_range": [0, 1], "model_range": [-1, 1],
                "model_input_formula": "prepared_pixels * 2 - 1",
            },
            "splits": {
                "train_images": len(train_labels), "validation_images": len(val_labels),
                "test_images": read_json(args.dataset / "audit.json")["totals"]["test"],
                "manifest_sha256": selection["manifest_sha256"],
                "training_selection_sha256": sha256(args.selection.read_bytes()).hexdigest(),
                "test_used_for_selection": False,
                "smoke": args.smoke,
            },
            "checkpoint": {
                "filename": checkpoint.name, "format": "state_dict",
                "selection_metric": "validation_accuracy", "best_epoch": best_epoch,
                "best_validation_accuracy": history.best_validation_accuracy,
                "sha256": sha256(checkpoint.read_bytes()).hexdigest(),
            },
        })
        for filename in OUTPUT_FILES:
            (staging / filename).rename(output / filename)

    print(f"Saved checkpoint from epoch {best_epoch} "
          f"(validation accuracy {history.best_validation_accuracy:.2%}) to {output}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET_DIR)
    parser.add_argument("--selection", type=Path, default=SELECTION_FILE)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--smoke", action="store_true", help="Use two images per class in each training split.")
    add_augmentation_arguments(parser)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
