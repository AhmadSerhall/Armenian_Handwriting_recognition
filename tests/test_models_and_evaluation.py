# Ahmad Serhal and Melissa Karakouzian
"""Tests for models, dataset splitting, and evaluation metrics."""

import numpy as np
import torch

from aybloom.data import create_stratified_split_indices
from aybloom.evaluation import ModelEvaluator
from aybloom.models import ArmenianCNN, KNNClassifier


def test_cnn_returns_one_score_per_class() -> None:
    """The CNN preserves batch size and produces expected class scores."""
    model = ArmenianCNN(num_classes=3)

    scores = model(torch.zeros((2, 1, 64, 64)))

    assert tuple(scores.shape) == (2, 3)


def test_knn_fits_and_predicts_a_small_dataset() -> None:
    """The scikit-learn wrapper can fit and predict simple feature vectors."""
    classifier = KNNClassifier(n_neighbors=1).fit(
        np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float32),
        [0, 1],
    )

    assert classifier.predict(np.array([[0.1, 0.1]], dtype=np.float32)).tolist() == [0]


def test_stratified_split_keeps_partitions_disjoint() -> None:
    """Three-way stratification creates non-overlapping class-balanced indices."""
    labels = [label for label in range(2) for _ in range(10)]

    split = create_stratified_split_indices(labels, random_state=7)

    assert len(split.train) + len(split.validation) + len(split.test) == len(labels)
    assert not set(split.train).intersection(split.validation)
    assert not set(split.train).intersection(split.test)
    assert not set(split.validation).intersection(split.test)


def test_shared_evaluator_calculates_real_metrics() -> None:
    """Shared metrics return expected values for a known label sequence."""
    result = ModelEvaluator().evaluate(
        expected_labels=[0, 1, 1],
        predicted_labels=[0, 1, 0],
        class_names=["class-a", "class-b"],
    )

    assert result.accuracy == 2 / 3
    assert result.confusion_matrix == [[1, 0], [1, 1]]
