# Ahmad Serhal and Melissa Karakouzian
"""Build local demo weights. Run from the project root with python -m scripts.train_demo."""
from argparse import Namespace
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from aybloom.inference.predictor import CharacterPredictor, prepare_drawing
from aybloom.training import ModelTrainer
from aybloom.utils import set_global_seed
from model_augmentation.augmentation import AugmentationConfig, HandwritingAugmentation, cnn_pixels
from model_augmentation.train_augmented import (
    ARTIFACTS_DIR, DATASET_DIR, SPLITS, load_split, read_json, train, write_json,
)
from scripts.cnn_experiments import MILD

BASE = ARTIFACTS_DIR / "demo_full"
OUTPUT = Path("results/demo_canvas")
FONTS = ("sylfaen.ttf", "NotoSansArmenian-Regular.ttf", "NotoSansArmenian-Bold.ttf",
         "NotoSerifArmenian-Regular.ttf", "NotoSerifArmenian-Bold.ttf")


def train_base():
    """Use all prepared train rows without replacing the original selection."""
    selection = Path("results/demo_train_selection.json")
    selection.parent.mkdir(exist_ok=True)
    with np.load(DATASET_DIR / "train.npz") as data:
        count = len(data["labels"])
    write_json(selection, {
        "manifest_sha256": {k: sha256((DATASET_DIR / f"{k}.csv").read_bytes()).hexdigest()
                            for k in SPLITS},
        "train_array_indices": list(range(count)),
    })
    train(Namespace(selection=selection, dataset=DATASET_DIR, output_dir=BASE,
                    epochs=10, threads=4, device="cpu", seed=42, learning_rate=.001,
                    batch_size=64, smoke=False, **asdict(MILD)))


def glyphs(mapping):
    """Render all labels with varied stroke weights and aspect ratios."""
    images, labels = [], []
    for filename in FONTS:
        font = ImageFont.truetype(filename, 240)
        for letter, label in mapping.items():
            for stroke in (0, 4, 8):
                image = Image.new("L", (800, 480))
                ImageDraw.Draw(image).text((30, 30), letter, font=font, fill=255,
                                           stroke_width=stroke)
                for width in (640, 800, 960):
                    canvas = prepare_drawing(image.resize((width, 480)))
                    images.append(np.asarray(canvas, dtype=np.float32) / 255)
                    labels.append(label)
    return torch.from_numpy(np.stack(images))[:, None], torch.tensor(labels)


def adapt():
    """Fine-tune with a mix of training handwriting and printed glyphs."""
    torch.set_num_threads(4)
    set_global_seed(42)
    mapping = read_json(BASE / "class_mapping.json")
    metadata = read_json(BASE / "model_metadata.json")
    source = BASE / "cnn_augmented.pth"
    if sha256(source.read_bytes()).hexdigest() != metadata["checkpoint"]["sha256"]:
        raise ValueError("Unexpected base weights")
    model = CharacterPredictor.from_checkpoint(source, mapping, "cpu").model
    model.to(memory_format=torch.channels_last)
    x, y = load_split(DATASET_DIR, "train")
    vx, vy = load_split(DATASET_DIR, "validation")
    gx, gy = glyphs(mapping)
    config = AugmentationConfig(rotation_degrees=9, scale_delta=.14, probability=.85)
    transform = HandwritingAugmentation(config, 42)
    rows = torch.randperm(len(y))[:6400]
    data = TensorDataset(torch.cat((x[rows], gx)), torch.cat((y[rows], gy)))
    training = DataLoader(data, batch_size=64, shuffle=True, collate_fn=transform.collate)
    validation = DataLoader(TensorDataset(cnn_pixels(vx), vy), batch_size=64)
    OUTPUT.mkdir(parents=True, exist_ok=False)
    path = OUTPUT / "cnn_augmented.pth"
    history = ModelTrainer(model, learning_rate=.00025, device="cpu").train(
        training, validation, 5, path)
    metadata["adaptation"] = dict(base_sha256=metadata["checkpoint"]["sha256"],
                                  handwriting=len(rows), rendered=len(gy), fonts=FONTS,
                                  transforms=asdict(config), learning_rate=.00025, epochs=5)
    metadata["checkpoint"].update(
        sha256=sha256(path.read_bytes()).hexdigest(),
        best_epoch=1 + int(np.argmax([v.accuracy for v in history.validation])),
        best_validation_accuracy=history.best_validation_accuracy)
    write_json(OUTPUT / "training_history.json", history.to_dict())
    write_json(OUTPUT / "class_mapping.json", mapping)
    write_json(OUTPUT / "model_metadata.json", metadata)


if __name__ == "__main__":
    if not (BASE / "model_metadata.json").exists():
        train_base()
    adapt()
