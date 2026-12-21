# Ahmad Serhal and Melissa Karakouzian
"""Evaluate consented drawings separately from Mashtots, with one row per writer."""
import csv
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import numpy as np
import torch
from PIL import Image
from model_evaluation.core import evaluate_cnn, evaluate_knn, check_selection, digest
from model_evaluation.tune_knn import OUTPUT
from model_augmentation.train_augmented import (
    ARTIFACTS_DIR, DATASET_DIR, SELECTION_FILE, SPLITS, class_mapping, read_json, write_json,
)
from scripts.score_drawings import samples


def read_drawing(path, label):
    with Image.open(path) as image:
        if (image.info.get("consent") != "evaluation-v1" or not image.info.get("consent_utc")
                or image.info.get("confirmed_label") != str(label)):
            raise ValueError("Consent or label confirmation missing for a volunteer sample.")
        if image.mode != "L" or image.size != (64, 64):
            raise ValueError("Expected a prepared canvas drawing.")
        if sha256(image.tobytes()).hexdigest() != path.stem:
            raise ValueError("Drawing fingerprint differs from the saved file.")
        return np.asarray(image, dtype=np.float32) / 255


def external_data(root):
    mapping = class_mapping(DATASET_DIR)
    records = list(samples(root, mapping))
    known = set()
    for split in SPLITS:
        with (DATASET_DIR / f"{split}.csv").open(encoding="utf-8-sig", newline="") as stream:
            known.update(row["sha256"] for row in csv.DictReader(stream))
    images, writers, labels = [], [], []
    for path, writer, label in records:
        pixels = read_drawing(path, label)
        fingerprint = sha256(pixels.tobytes()).hexdigest()
        if fingerprint in known:
            raise ValueError("Duplicate drawing or overlap with Mashtots.")
        known.add(fingerprint)
        images.append(pixels)
        labels.append(label)
        writers.append(writer)
    return torch.from_numpy(np.stack(images)[:, None]), np.array(labels), np.array(writers)


def main():
    root = ROOT / "data/volunteers"
    if not any(p.is_file() and not p.name.startswith(".") for p in root.rglob("*")):
        print("No volunteer drawings yet. No accuracy was calculated.")
        return
    x, y, writers = external_data(root)
    torch.set_num_threads(3)
    tuning = read_json(OUTPUT / "tuning.json")
    check_selection(tuning, read_json(SELECTION_FILE))
    if digest(OUTPUT / "knn.joblib") != tuning["checkpoint_sha256"]:
        raise ValueError("Wrong KNN artifact")
    paths = {"knn": OUTPUT / "knn.joblib", "cnn": ROOT / "results/cnn_no_augmentation/best_model.pt",
             "cnn_augmented": ARTIFACTS_DIR / "cnn_augmented.pth"}
    result = {"samples": len(y), "writers": int(len(np.unique(writers))),
              "counts_by_id": np.bincount(y, minlength=38).tolist(), "models": {}}
    for name, path in paths.items():
        if digest(path) != read_json(OUTPUT / "metrics" / f"{name}.json")["checkpoint_sha256"]:
            raise ValueError("Use the same frozen models as the prepared comparison.")
        scores = (evaluate_knn if name == "knn" else evaluate_cnn)(path, x)
        correct = scores.argmax(1) == y
        by_writer = {}
        for writer in np.unique(writers):
            mask = writers == writer
            by_writer[str(writer)] = dict(samples=int(mask.sum()), accuracy=float(correct[mask].mean()),
                                          counts_by_id=np.bincount(y[mask], minlength=38).tolist())
        result["models"][name] = dict(accuracy=float(correct.mean()), per_writer=by_writer,
            mean_writer_accuracy=float(np.mean([v["accuracy"] for v in by_writer.values()])))
    write_json(root / ".evaluation.json", result)
    print("Private per-writer results saved inside data/volunteers.")


if __name__ == "__main__":
    main()
