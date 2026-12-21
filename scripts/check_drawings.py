# Ahmad Serhal and Melissa Karakouzian
"""Measure the effect of drawing preparation on validation images."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

from aybloom.inference.predictor import CharacterPredictor, prepare_drawing
from model_augmentation.augmentation import HandwritingAugmentation, cnn_pixels
from model_augmentation.train_augmented import DATASET_DIR, class_mapping, load_split, write_json
from scripts.cnn_experiments import MILD
from scripts.evaluate_prepared import REPORT


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    mapping = class_mapping(DATASET_DIR)
    model = CharacterPredictor.from_checkpoint(
        Path("results/cnn_no_augmentation/best_model.pt"), mapping, device="cpu")
    images, labels = load_split(DATASET_DIR, "validation")
    preview = Image.new("L", (4 * 190, 10 * 80), 28)
    draw = ImageDraw.Draw(preview)
    training, targets = load_split(DATASET_DIR, "train", smoke=True)
    examples = training[[int(torch.where(targets == i)[0][0]) for i in range(38)]]
    changes = HandwritingAugmentation(MILD, 42)(examples)
    for i, (before, after) in enumerate(zip(examples, changes)):
        x, y = i % 4 * 190, i // 4 * 80
        draw.text((x + 4, y + 30), str(i), fill=255)
        for k, pixels in enumerate([before, after]):
            preview.paste(Image.fromarray((pixels[0].numpy() * 255).round().astype(np.uint8)),
                          (x + 26 + k * 70, y + 8))
    REPORT.mkdir(parents=True, exist_ok=True)
    preview.save(REPORT / "training_pairs.png")
    original = prepared = enlarged = 0
    for batch, expected in zip(images.split(64), labels.split(64)):
        drawings = [prepare_drawing(Image.fromarray((item[0].numpy() * 255).round().astype(np.uint8)))
                    for item in batch]
        inputs = torch.stack([model.preprocess.preprocess(d) for d in drawings])
        simulated = [prepare_drawing(Image.fromarray((item[0].numpy() * 255).round().astype(np.uint8)).resize((256, 256))) for item in batch]
        resized = torch.stack([model.preprocess.preprocess(d) for d in simulated])
        enlarged += int((model.model(resized).argmax(1) == expected).sum())
        original += int((model.model(cnn_pixels(batch)).argmax(1) == expected).sum())
        prepared += int((model.model(inputs).argmax(1) == expected).sum())
    results = dict(validation_images=len(labels), standard_correct=original, drawing_correct=prepared, simulated_upload_correct=enlarged)
    print(results)
    write_json(REPORT / "drawing_validation.json", results)


if __name__ == "__main__":
    main()
