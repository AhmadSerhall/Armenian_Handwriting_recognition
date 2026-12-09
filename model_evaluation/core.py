"""Reusable evaluation functions for saved ArmScribe model artifacts."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
from PIL import Image, UnidentifiedImageError
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader, Subset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from armscribe.data import (
    ArmenianDataset,
    DatasetSample,
    ImagePreprocessor,
    create_stratified_split_indices,
)
from armscribe.models import ArmenianCNN

IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}


@dataclass(frozen=True, slots=True)
class EvaluationData:
    """Test data, source paths, and the original project class mapping."""

    dataset: ArmenianDataset
    indices: list[int]
    class_names: list[str]


@dataclass(frozen=True, slots=True)
class ModelPaths:
    """Configurable locations of the three supported model artifacts."""

    knn: Path
    cnn: Path
    augmented: Path
    augmented_artifacts: Path


def default_model_paths() -> ModelPaths:
    """Return existing Week 2 and expected Melissa artifact locations."""
    return ModelPaths(
        knn=PROJECT_ROOT / "results" / "knn" / "knn_model.joblib",
        cnn=PROJECT_ROOT / "results" / "cnn_no_augmentation" / "best_model.pt",
        augmented=(
            PROJECT_ROOT / "week3_augmentation" / "artifacts" / "cnn_augmented.pth"
        ),
        augmented_artifacts=PROJECT_ROOT / "week3_augmentation" / "artifacts",
    )


def load_regular_test_data(
    dataset_root: Path | str,
    *,
    seed: int = 42,
    max_samples_per_class: int = 0,
    normalize: bool = True,
) -> EvaluationData:
    """Recreate the deterministic Week 2 held-out test partition."""
    dataset = ArmenianDataset.from_directory(
        dataset_root,
        preprocessor=ImagePreprocessor(normalize=normalize),
    )
    selected = balanced_indices(dataset, max_samples_per_class)
    labels = [dataset.samples[index].label for index in selected]
    split = create_stratified_split_indices(labels, random_state=seed)
    test_indices = [selected[index] for index in split.test]
    return EvaluationData(
        dataset=dataset,
        indices=test_indices,
        class_names=[
            dataset.index_to_class[index] for index in range(len(dataset.index_to_class))
        ],
    )


def balanced_indices(dataset: ArmenianDataset, maximum: int) -> list[int]:
    """Match Week 2 deterministic balanced selection, with zero meaning all."""
    if maximum < 0:
        raise ValueError("max_samples_per_class cannot be negative.")
    selected: list[int] = []
    for label in range(len(dataset.class_to_index)):
        class_indices = [
            index
            for index, sample in enumerate(dataset.samples)
            if sample.label == label
        ]
        selected.extend(class_indices if maximum == 0 else class_indices[:maximum])
    return selected


def evaluate_knn(model_path: Path, data: EvaluationData) -> dict[str, Any]:
    """Evaluate saved k-NN, aligning probability columns to estimator classes."""
    estimator = joblib.load(model_path)
    features, expected = flatten_samples(data.dataset, data.indices, normalize=False)
    predicted = estimator.predict(features)
    probabilities = None
    if hasattr(estimator, "predict_proba") and hasattr(estimator, "classes_"):
        raw_probabilities = estimator.predict_proba(features)
        probabilities = align_probabilities(
            raw_probabilities,
            np.asarray(estimator.classes_),
            len(data.class_names),
        )
    return build_evaluation_record(
        model_name="knn",
        expected=expected,
        predicted=predicted,
        probabilities=probabilities,
        data=data,
    )


def evaluate_cnn(
    model_path: Path,
    data: EvaluationData,
    *,
    model_name: str,
    device: str | None = None,
) -> dict[str, Any]:
    """Evaluate a compatible CNN state dictionary on the supplied test data."""
    runtime_device = torch.device(
        device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model = ArmenianCNN(num_classes=len(data.class_names))
    state = torch.load(model_path, map_location=runtime_device)
    if not isinstance(state, dict):
        raise ValueError("CNN checkpoint must contain a PyTorch state dictionary.")
    model.load_state_dict(state)
    model.to(runtime_device).eval()
    loader = DataLoader(Subset(data.dataset, data.indices), batch_size=64, shuffle=False)
    all_expected: list[int] = []
    all_probabilities: list[np.ndarray] = []
    with torch.no_grad():
        for images, labels in loader:
            logits = model(images.to(runtime_device))
            all_probabilities.append(torch.softmax(logits, dim=1).cpu().numpy())
            all_expected.extend(labels.tolist())
    probabilities = np.concatenate(all_probabilities)
    return build_evaluation_record(
        model_name=model_name,
        expected=np.asarray(all_expected),
        predicted=probabilities.argmax(axis=1),
        probabilities=probabilities,
        data=data,
    )


def validate_augmented_artifacts(
    artifacts_dir: Path,
    expected_mapping: dict[str, int],
) -> tuple[bool, str]:
    """Validate Melissa's contract before attempting augmented-CNN evaluation."""
    required = (
        "cnn_augmented.pth",
        "training_history.json",
        "augmentation_config.json",
        "class_mapping.json",
        "model_metadata.json",
    )
    missing = [name for name in required if not (artifacts_dir / name).is_file()]
    if missing:
        return False, f"pending: missing artifacts: {', '.join(missing)}"
    mapping = json.loads((artifacts_dir / "class_mapping.json").read_text("utf-8"))
    if mapping != expected_mapping:
        return False, "unavailable: class_mapping.json does not match Week 2 mapping"
    metadata = json.loads((artifacts_dir / "model_metadata.json").read_text("utf-8"))
    if metadata.get("num_classes") != len(expected_mapping):
        return False, "unavailable: model_metadata num_classes does not match mapping"
    return True, "available"


def build_external_dataset(
    samples_root: Path,
    class_to_index: dict[str, int],
    *,
    normalize: bool,
) -> ArmenianDataset:
    """Validate volunteer folder labels and build a never-trained-on dataset."""
    if not samples_root.is_dir():
        raise FileNotFoundError(f"Volunteer directory not found: {samples_root}")
    samples: list[DatasetSample] = []
    for class_directory in sorted(path for path in samples_root.iterdir() if path.is_dir()):
        if class_directory.name not in class_to_index:
            raise ValueError(f"Unknown volunteer class folder: {class_directory.name}")
        image_paths = sorted(
            path
            for path in class_directory.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not image_paths:
            raise ValueError(f"No supported images in: {class_directory}")
        for image_path in image_paths:
            try:
                with Image.open(image_path) as image:
                    image.verify()
            except (OSError, UnidentifiedImageError) as error:
                raise ValueError(f"Unreadable volunteer image: {image_path}") from error
            samples.append(
                DatasetSample(
                    image_path=image_path,
                    label=class_to_index[class_directory.name],
                    class_name=class_directory.name,
                    writer_id="external-volunteer",
                )
            )
    if not samples:
        raise ValueError("No volunteer image files were found.")
    return ArmenianDataset(
        samples=samples,
        class_to_index=class_to_index,
        preprocessor=ImagePreprocessor(normalize=normalize),
    )


def flatten_samples(
    dataset: ArmenianDataset,
    indices: list[int],
    *,
    normalize: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Load indexed images as flat features with the requested preprocessing."""
    original_preprocessor = dataset.preprocessor
    dataset.preprocessor = ImagePreprocessor(normalize=normalize)
    try:
        features, labels = [], []
        for index in indices:
            image, label = dataset[index]
            features.append(image.flatten().numpy())
            labels.append(label)
        return np.stack(features), np.asarray(labels)
    finally:
        dataset.preprocessor = original_preprocessor


def align_probabilities(
    probabilities: np.ndarray,
    probability_labels: np.ndarray,
    num_classes: int,
) -> np.ndarray:
    """Place each k-NN probability column in the project label-index column."""
    aligned = np.zeros((len(probabilities), num_classes), dtype=np.float32)
    for source_column, label in enumerate(probability_labels):
        if not 0 <= int(label) < num_classes:
            raise ValueError(f"k-NN probability label is outside mapping: {label}")
        aligned[:, int(label)] = probabilities[:, source_column]
    return aligned


def build_evaluation_record(
    *,
    model_name: str,
    expected: np.ndarray,
    predicted: np.ndarray,
    probabilities: np.ndarray | None,
    data: EvaluationData,
) -> dict[str, Any]:
    """Calculate all Week 3 metrics from actual predictions and probabilities."""
    precision, recall, f1_macro, _ = precision_recall_fscore_support(
        expected, predicted, average="macro", zero_division=0
    )
    _, _, f1_weighted, _ = precision_recall_fscore_support(
        expected, predicted, average="weighted", zero_division=0
    )
    per_character = {}
    for label, class_name in enumerate(data.class_names):
        mask = expected == label
        per_character[class_name] = float((predicted[mask] == label).mean()) if mask.any() else None
    top3 = None
    if probabilities is not None:
        top_indices = np.argsort(probabilities, axis=1)[:, -3:]
        top3 = float(np.mean(np.any(top_indices == expected[:, None], axis=1)))
    source_paths = [str(data.dataset.samples[index].image_path) for index in data.indices]
    return {
        "model": model_name,
        "status": "evaluated",
        "num_samples": int(len(expected)),
        "class_names": data.class_names,
        "accuracy": float(accuracy_score(expected, predicted)),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "f1_macro": float(f1_macro),
        "f1_weighted": float(f1_weighted),
        "top3_accuracy": top3,
        "per_character_accuracy": per_character,
        "expected": expected.tolist(),
        "predicted": predicted.tolist(),
        "probabilities": probabilities.tolist() if probabilities is not None else None,
        "source_paths": source_paths,
    }
