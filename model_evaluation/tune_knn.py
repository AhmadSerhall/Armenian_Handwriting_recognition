# Ahmad Serhal and Melissa Karakouzian
"""Select the nearest-neighbor configuration using validation images only."""
from itertools import product
from hashlib import sha256
from pathlib import Path

import joblib
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from model_augmentation.train_augmented import (
    DATASET_DIR, SELECTION_FILE, baseline_selection, load_split, write_json,
)

OUTPUT = Path("model_evaluation/prepared")
K_VALUES = (1, 3, 5, 7, 9)


def vote(distances, labels, weights):
    scores = np.zeros((len(labels), 38), dtype=np.float64)
    values = np.ones_like(distances, dtype=np.float64)
    if weights == "distance":
        zero = distances == 0
        np.divide(1, distances, out=values, where=~zero)
        values = np.where(zero.any(axis=1, keepdims=True), zero, values)
    np.add.at(scores, (np.arange(len(labels))[:, None], labels), values)
    return scores.argmax(axis=1)


def train():
    indices, selection = baseline_selection(DATASET_DIR, SELECTION_FILE)
    x, y = load_split(DATASET_DIR, "train", indices)
    vx, vy = load_split(DATASET_DIR, "validation")
    x, vx = x.flatten(1).numpy(), vx.flatten(1).numpy()
    y, vy = y.numpy(), vy.numpy()
    trials = []
    for metric in ("euclidean", "manhattan"):
        print("Searching", metric, flush=True)
        search = KNeighborsClassifier(n_neighbors=max(K_VALUES), algorithm="brute",
                                      metric=metric, n_jobs=1).fit(x, y)
        distances, neighbors = search.kneighbors(vx)
        for k, weights in product(K_VALUES, ("uniform", "distance")):
            predicted = vote(distances[:, :k], y[neighbors[:, :k]], weights)
            trials.append(dict(metric=metric, n_neighbors=k, weights=weights,
                               validation_accuracy=float(np.mean(predicted == vy))))
    best = max(trials, key=lambda item: item["validation_accuracy"])
    settings = {key: best[key] for key in ("metric", "n_neighbors", "weights")}
    model = KNeighborsClassifier(**settings, algorithm="brute", n_jobs=1).fit(x, y)
    actual = float(np.mean(model.predict(vx) == vy))
    OUTPUT.mkdir(exist_ok=True, parents=True)
    path = OUTPUT / "knn.joblib"
    joblib.dump(model, path, compress=3)
    write_json(OUTPUT / "tuning.json", dict(
        train_size=len(y), validation_size=len(vy), trials=trials, selected=settings,
        validation_accuracy=actual, manifest_sha256=selection["manifest_sha256"],
        selection_sha256=sha256(SELECTION_FILE.read_bytes()).hexdigest(),
        checkpoint_sha256=sha256(path.read_bytes()).hexdigest()))
    print(settings, actual, flush=True)


if __name__ == "__main__":
    train()
