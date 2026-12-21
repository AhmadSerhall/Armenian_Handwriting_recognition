# Ahmad Serhal and Melissa Karakouzian
"""Run with python -m scripts.train_hog from the project root."""
from pathlib import Path
import json

import joblib
import numpy as np
from sklearn.neighbors import KNeighborsClassifier

from demo.hog import hog

DATA = Path("data/processed/mashtots_uppercase_38")


def split(name):
    with np.load(DATA / f"{name}.npz") as data:
        x = data["images"]
        return np.vstack([hog(x[i:i+128]) for i in range(0, len(x), 128)]), data["labels"]


def main():
    x, y = split("train")
    vx, vy = split("validation")
    model = KNeighborsClassifier(weights="distance", algorithm="brute").fit(x, y)
    distances, rows = model.kneighbors(vx, 9)
    trials = {}
    for k in (1, 3, 5, 7, 9):
        votes = np.zeros((len(vy), 38))
        d = distances[:, :k]
        weights = np.where((d == 0).any(1, keepdims=True), d == 0, 1 / d.clip(min=1e-9))
        np.add.at(votes, (np.arange(len(vy))[:, None], y[rows[:, :k]]), weights)
        trials[k] = float((votes.argmax(1) == vy).mean())
    model.n_neighbors = max(trials, key=trials.get)
    tx, ty = split("test")
    report = dict(validation=trials, k=model.n_neighbors, test=model.score(tx, ty),
                  train_size=len(y), test_size=len(ty))
    print(report)
    out = Path("results/hog")
    out.mkdir(exist_ok=True, parents=True)
    joblib.dump(model, out / "knn.joblib")
    (out / "scores.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
