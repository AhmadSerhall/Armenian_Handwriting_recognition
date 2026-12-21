# Ahmad Serhal and Melissa Karakouzian
"""Evaluation on the immutable prepared Mashtots partition."""
from hashlib import sha256
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.metrics import precision_recall_fscore_support
from torch.utils.data import DataLoader, TensorDataset

from aybloom.evaluation import ModelEvaluator
from aybloom.models import ArmenianCNN
from model_augmentation.train_augmented import ARTIFACTS_DIR, SELECTION_FILE, read_json
from scripts.evaluate_prepared import check_data
from model_evaluation.tune_knn import OUTPUT


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def canonical(mapping):
    labels = {key.split("-", 1)[0]: value for key, value in mapping.items()}
    if len(labels) != len(mapping) or set(labels.values()) != set(range(38)) or len(labels) != 38 or "ԵՎ" in labels:
        raise ValueError("Invalid 38-class label mapping")
    return labels


def validate_augmented_artifacts(artifacts_dir, expected_mapping):
    for name in ("cnn_augmented.pth", "class_mapping.json", "model_metadata.json",
                 "training_history.json", "augmentation_config.json"):
        if not (artifacts_dir / name).is_file():
            return False, f"pending: missing {name}"
    mapping = read_json(artifacts_dir / "class_mapping.json")
    metadata = read_json(artifacts_dir / "model_metadata.json")
    if canonical(mapping) != canonical(expected_mapping) or metadata["num_classes"] != 38:
        return False, "Class IDs differ"
    if digest(artifacts_dir / "cnn_augmented.pth") != metadata["checkpoint"]["sha256"]:
        return False, "Wrong augmented weights"
    return True, "available"


def load_regular_test_data():
    mapping, selection, counts, (x, y) = check_data()
    if len(y) != 5040 or min(counts["test"]) < 1:
        raise ValueError("Expected 5,040 prepared images covering all classes")
    return canonical(mapping), selection, x, y.numpy()


def check_selection(settings, selection):
    if (settings["manifest_sha256"] != selection["manifest_sha256"]
            or settings.get("selection_sha256", settings.get("training_selection_sha256")) != digest(SELECTION_FILE)):
        raise ValueError("Different training selection or partition")


def align_probabilities(
    probabilities: np.ndarray,
    probability_labels: np.ndarray,
    num_classes: int,
) -> np.ndarray:
    """Place each k-NN probability column in the project label-index column."""
    aligned = np.zeros((len(probabilities), num_classes), dtype=np.float64)
    for source_column, label in enumerate(probability_labels):
        if not 0 <= int(label) < num_classes:
            raise ValueError(f"k-NN probability label is outside mapping: {label}")
        aligned[:, int(label)] = probabilities[:, source_column]
    return aligned


def evaluate_knn(path, images):
    estimator = joblib.load(path)
    features = images.flatten(1).numpy()
    if not np.array_equal(estimator.classes_, np.arange(38)):
        raise ValueError("Incomplete KNN class ordering")
    return align_probabilities(estimator.predict_proba(features), estimator.classes_, 38)


@torch.inference_mode()
def evaluate_cnn(path, images):
    model = ArmenianCNN(num_classes=38)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()
    batches = DataLoader(TensorDataset(images), batch_size=64, shuffle=False)
    return torch.cat([model(batch * 2 - 1).softmax(1) for batch, in batches]).numpy()


def build_evaluation_record(name, expected, probabilities, letters):
    if (probabilities.shape != (len(expected), len(letters)) or not np.isfinite(probabilities).all()
            or (probabilities < 0).any() or not np.allclose(probabilities.sum(axis=1), 1)):
        raise ValueError("Invalid class probabilities")
    order = np.argsort(-probabilities, axis=1, kind="stable")
    predicted = order[:, 0]
    scores = ModelEvaluator().evaluate(expected, predicted, letters).to_dict()
    p, r, f, _ = precision_recall_fscore_support(expected, predicted, average="macro",
                                                 labels=range(len(letters)), zero_division=0)
    return dict(scores, model=name, status="evaluated", class_names=letters,
                num_samples=len(expected), correct=int((expected == predicted).sum()),
                expected=expected.tolist(), predicted=predicted.tolist(),
                top3=order[:, :3].tolist(),
                top3_accuracy=float((order[:, :3] == expected[:, None]).any(axis=1).mean()),
                precision_macro=float(p), recall_macro=float(r), f1_macro=float(f),
                per_character_accuracy={key: value["recall"] for key, value in scores["per_class"].items()})
