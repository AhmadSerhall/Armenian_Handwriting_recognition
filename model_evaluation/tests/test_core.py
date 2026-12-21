# Ahmad Serhal and Melissa Karakouzian
"""Unit tests owned by the Week 3 evaluation module."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core import align_probabilities, validate_augmented_artifacts


def test_align_probabilities_uses_actual_label_columns() -> None:
    """k-NN columns are placed in the original class-index order."""
    aligned = align_probabilities(
        np.array([[0.8, 0.2]], dtype=np.float32),
        np.array([2, 0]),
        num_classes=3,
    )

    assert np.allclose(aligned, [[0.2, 0.0, 0.8]])


def test_missing_augmented_artifacts_are_pending(tmp_path: Path) -> None:
    """Missing teammate artifacts produce an honest pending result."""
    available, message = validate_augmented_artifacts(tmp_path, {"class-a": 0})

    assert available is False
    assert message.startswith("pending:")
