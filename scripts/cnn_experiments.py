# Ahmad Serhal and Melissa Karakouzian
"""Matched five-epoch runs with validation checkpoint selection."""
from pathlib import Path
from dataclasses import asdict
from tempfile import TemporaryDirectory
from hashlib import sha256

import torch
from torch.utils.data import DataLoader, TensorDataset

from aybloom.models import ArmenianCNN
from aybloom.training import ModelTrainer
from aybloom.utils import set_global_seed
from model_augmentation.augmentation import AugmentationConfig, HandwritingAugmentation, cnn_pixels
from model_augmentation.train_augmented import (
    DATASET_DIR, SELECTION_FILE, baseline_selection, load_split, read_json, write_json, class_mapping,
)

RUNS = Path("results/matched_cnn")
SEEDS = (42, 123, 2026)
MILD = AugmentationConfig(rotation_degrees=4, translation_x=1, translation_y=1,
                          scale_delta=0.03, noise_std=0.007, brightness=0.06,
                          blur_probability=0.12, probability=0.55)


def main():
    torch.set_num_threads(4)
    indices, selection = baseline_selection(DATASET_DIR, SELECTION_FILE)
    mapping = class_mapping(DATASET_DIR)
    x, y = load_split(DATASET_DIR, "train", indices)
    vx, vy = load_split(DATASET_DIR, "validation")
    validation = DataLoader(TensorDataset(cnn_pixels(vx), vy), batch_size=64)
    RUNS.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        for variant in ("baseline", "augmented"):
            destination = RUNS / f"{variant}_{seed}"
            settings = dict(seed=seed, variant=variant, epochs=5, learning_rate=0.001,
                            batch_size=64, train_size=len(y), validation_size=len(vy),
                            class_mapping=mapping, manifest_sha256=selection["manifest_sha256"],
                            selection_sha256=sha256(SELECTION_FILE.read_bytes()).hexdigest(),
                            augmentation=asdict(MILD) if variant == "augmented" else None)
            if destination.exists():
                if (read_json(destination / "settings.json") != settings
                        or not (destination / "best.pt").is_file()
                        or not (destination / "history.json").is_file()):
                    raise ValueError(f"Existing run differs or is incomplete: {destination}")
                continue
            set_global_seed(seed)
            if variant == "augmented":
                transform = HandwritingAugmentation(MILD, seed)
                dataset = TensorDataset(x, y)
                collate = transform.collate
            else:
                dataset = TensorDataset(cnn_pixels(x), y)
                collate = None
            training = DataLoader(dataset, batch_size=64, shuffle=True, collate_fn=collate,
                                  generator=torch.Generator().manual_seed(seed))
            model = ArmenianCNN(num_classes=len(mapping)).to(memory_format=torch.channels_last)
            trainer = ModelTrainer(model, device="cpu", learning_rate=0.001)
            print("Training", destination, flush=True)
            with TemporaryDirectory(dir=RUNS) as temp:
                bundle = Path(temp) / "model"
                bundle.mkdir()
                history = trainer.train(training, validation, 5, bundle / "best.pt")
                write_json(bundle / "settings.json", settings)
                write_json(bundle / "history.json", history.to_dict())
                bundle.rename(destination)
            print("Best validation accuracy", history.best_validation_accuracy, flush=True)


if __name__ == "__main__":
    main()
