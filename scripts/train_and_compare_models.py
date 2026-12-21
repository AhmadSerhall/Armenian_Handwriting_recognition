# Ahmad Serhal and Melissa Karakouzian
"""Tune a CNN and compare it with k-NN on the prepared Mashtots splits."""

import argparse
import csv
from dataclasses import asdict
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import matplotlib
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from aybloom.evaluation import ErrorAnalyzer, ModelEvaluator
from aybloom.models import ArmenianCNN, KNNClassifier
from aybloom.training import ModelTrainer, save_training_curves
from aybloom.utils import set_global_seed


matplotlib.use("Agg")


def read_split(root, name, limit_per_class, seed):
    with np.load(root / f"{name}.npz", allow_pickle=False) as data:
        images, labels = data["images"], data["labels"]
    if images.shape != (len(labels), 64, 64) or set(labels) != set(range(38)):
        raise ValueError(f"Unexpected images or class IDs in {name}")
    indices = np.arange(len(labels))
    if limit_per_class:
        rng = np.random.default_rng(seed)
        indices = np.sort(np.concatenate([
            rng.permutation(indices[labels == label])[:limit_per_class]
            for label in range(38)
        ]))
    return images[indices], labels[indices], indices


def tensor_data(split):
    images, labels, _ = split
    return TensorDataset(torch.from_numpy(images[:, None] * 2 - 1), torch.from_numpy(labels))


def train_cnn(train, validation, lr, batch_size, epochs, checkpoint, seed):
    set_global_seed(seed)
    model = ArmenianCNN(num_classes=38).to(memory_format=torch.channels_last)
    trainer = ModelTrainer(model, learning_rate=lr)
    history = trainer.train(
        DataLoader(train, batch_size=batch_size, shuffle=True),
        DataLoader(validation, batch_size=batch_size),
        epochs,
        checkpoint,
    )
    return trainer, history


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


def evaluate(destination, title, truth, predictions, names, settings, metadata):
    evaluator = ModelEvaluator()
    result = evaluator.evaluate(truth, predictions, names)
    errors = ErrorAnalyzer().analyze(truth, predictions)
    write_json(destination / "metrics.json", {
        **result.to_dict(), **metadata, **settings, "class_names": names,
        "top_errors": [asdict(error) for error in errors],
    })
    with (destination / "predictions.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(("test_array_index", "true_id", "predicted_id", "true_label", "predicted_label"))
        writer.writerows((i, y, p, names[y], names[p])
                         for i, (y, p) in enumerate(zip(truth, predictions, strict=True)))
    evaluator.save_confusion_matrix(result, names, destination / "confusion_matrix.png", title)
    print(f"{title}: accuracy={result.accuracy:.4f}, weighted F1={result.f1_weighted:.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/mashtots_uppercase_38"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--train-per-class", type=int, default=160)
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    font = Path("C:/Windows/Fonts/sylfaen.ttf")
    if font.is_file():
        from matplotlib import font_manager
        font_manager.fontManager.addfont(font)
        matplotlib.rcParams["font.family"] = ["DejaVu Sans", "Sylfaen"]

    root = args.dataset
    audit = json.loads((root / "audit.json").read_text(encoding="utf-8"))
    names = sorted(audit["class_to_id"], key=audit["class_to_id"].get)
    if len(names) != 38 or "ԵՎ" in names:
        raise ValueError("Choose the prepared 38-class dataset.")
    cnn_dir, knn_dir = (args.output / name for name in ("cnn_no_augmentation", "knn"))
    for destination in (cnn_dir, knn_dir, args.output / "split_selection.json"):
        if destination.exists():
            parser.error(f"{destination} already exists. Choose a fresh --output location.")
    args.output.mkdir(parents=True, exist_ok=True)
    cnn_dir.mkdir()
    knn_dir.mkdir()

    train = read_split(root, "train", args.train_per_class, args.seed)
    test = read_split(root, "test", 0, args.seed)
    validation = read_split(root, "validation", 0, args.seed)
    tuning_train = tensor_data(read_split(root, "train", min(80, args.train_per_class) if args.train_per_class else 80, args.seed))
    tuning_validation = tensor_data(read_split(root, "validation", 40, args.seed))
    write_json(args.output / "split_selection.json", {
        "seed": args.seed,
        "train_array_indices": train[2].tolist(),
        "manifest_sha256": {
            name: sha256((root / f"{name}.csv").read_bytes()).hexdigest()
            for name in ("train", "validation", "test")
        },
    })
    metadata = {
        "seed": args.seed,
        "train_size": len(train[1]),
        "test_size": len(test[1]),
        "split_strategy": "Same balanced subset of the prepared train split and full prepared test split; class-stratified, writer IDs unavailable",
    }

    knn = KNNClassifier(n_neighbors=5, n_jobs=args.threads)
    knn.fit(train[0].reshape(len(train[1]), -1), train[1])
    prediction = knn.predict(test[0].reshape(len(test[1]), -1))
    joblib.dump(knn.estimator, knn_dir / "knn_model.joblib")
    evaluate(knn_dir, "k-NN test confusion matrix", test[1], prediction, names,
             {"neighbors": 5, "weights": "distance"}, metadata)

    trials = []
    with TemporaryDirectory(dir=cnn_dir) as temporary:
        for lr, batch_size in product((0.001, 0.003), (64, 128)):
            _, history = train_cnn(tuning_train, tuning_validation, lr, batch_size,
                                   2, Path(temporary) / "trial.pt", args.seed)
            trials.append({"learning_rate": lr, "batch_size": batch_size, **history.to_dict()})
            print(f"Tuning: lr={lr}, batch={batch_size}, validation accuracy="
                  f"{history.best_validation_accuracy:.4f}", flush=True)
    best = max(trials, key=lambda trial: trial["best_validation_accuracy"])
    lr, batch_size = best["learning_rate"], best["batch_size"]
    write_json(cnn_dir / "tuning.json", {
        "selection_metric": "highest validation accuracy; ties use trial order",
        "epochs_per_trial": 2,
        "train_size": len(tuning_train),
        "validation_size": len(tuning_validation),
        "trials": trials,
        "selected": {"learning_rate": lr, "batch_size": batch_size},
    })
    checkpoint = cnn_dir / "best_model.pt"
    trainer, history = train_cnn(tensor_data(train), tensor_data(validation), lr, batch_size,
                                 args.epochs, checkpoint, args.seed)
    trainer.model.load_state_dict(torch.load(checkpoint, map_location=trainer.device, weights_only=True))
    expected, predictions = trainer.predict(DataLoader(tensor_data(test), batch_size=batch_size))
    save_training_curves(history, cnn_dir / "training_curves.png")
    evaluate(cnn_dir, "CNN test confusion matrix", expected, predictions, names, {
        "augmentation": False, "learning_rate": lr, "batch_size": batch_size,
        "validation_size": len(validation[1]), "history": history.to_dict(),
    }, metadata)


if __name__ == "__main__":
    main()
