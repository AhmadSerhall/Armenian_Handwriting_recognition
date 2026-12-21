# Ahmad Serhal and Melissa Karakouzian
"""Score independent drawings with the same checkpoint and preprocessing as the demo."""
import csv
from collections import Counter
from hashlib import sha256
from pathlib import Path
import re

import numpy as np
from PIL import Image
import torch

from aybloom.inference.predictor import CharacterPredictor
from model_augmentation.train_augmented import DATASET_DIR, SPLITS, class_mapping, write_json
from scripts.evaluate_prepared import REPORT

ROOT = Path("data/volunteers")


def samples(root, mapping):
    """Expect anonymous writer folders, followed by numeric class folders."""
    files = sorted(p for p in root.rglob("*") if p.is_file() and not p.name.startswith("."))
    if not files:
        raise ValueError("No volunteer samples. See README.md for the collection protocol.")
    for path in files:
        parts = path.relative_to(root).parts
        if (len(parts) != 3 or not re.fullmatch(r"W[0-9]{3,}", parts[0])
                or parts[1] not in {str(i) for i in mapping.values()}
                or path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}
                or not path.resolve().is_relative_to(root.resolve())):
            raise ValueError(f"Expected W001/0/example.png, got {path}")
        yield path, parts[0], int(parts[1])


def score(root):
    mapping = class_mapping(DATASET_DIR)
    records = list(samples(root, mapping))
    predictor = CharacterPredictor.from_checkpoint(
        "results/cnn_no_augmentation/best_model.pt", mapping, "cpu")
    known = set()
    for split in SPLITS:
        with (DATASET_DIR / f"{split}.csv").open(encoding="utf-8-sig", newline="") as stream:
            known.update(row["sha256"] for row in csv.DictReader(stream))
    seen = set()
    totals, correct, classes = Counter(), Counter(), Counter()
    for path, writer, label in records:
        with Image.open(path) as image:
            pixels = predictor.preprocess.preprocess(image)
            raw = np.rint(((pixels + 1) / 2).numpy() * 255).astype(np.float32) / 255
            if sha256(raw.tobytes()).hexdigest() in known:
                raise ValueError(f"Image matches Mashtots: {path}")
            result = predictor.predict(image)
        digest = sha256(result["preview"].tobytes()).digest()
        if digest in seen:
            raise ValueError(f"Repeated volunteer drawing: {path}")
        seen.add(digest)
        totals[writer] += 1
        correct[writer] += int(mapping[result["letter"]] == label)
        classes[label] += 1
    return dict(samples=sum(totals.values()), accuracy=sum(correct.values()) / sum(totals.values()),
                per_writer={w: dict(samples=n, correct=correct[w], accuracy=correct[w] / n)
                            for w, n in totals.items()},
                counts_by_class={name: classes[i] for name, i in mapping.items()})


if __name__ == "__main__":
    torch.set_num_threads(2)
    try:
        report = score(ROOT)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(REPORT / "volunteers.json", report)
    print(f"{report['samples']} drawings, accuracy {report['accuracy']:.2%}")
