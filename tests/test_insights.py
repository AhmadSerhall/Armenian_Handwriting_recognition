# Ahmad Serhal and Melissa Karakouzian
"""Check dashboard calculations against the saved evaluation records."""

import pytest
from demo.insights import load_runs, matrix_frame, seed_scores, validate_runs
from scripts.prepare_data import LABELS


def test_archived_metrics_and_seeds():
    runs = load_runs(LABELS, ())
    cells = matrix_frame(runs["cnn"])
    assert cells.Count.sum() == 5040
    assert cells[cells.Actual == cells.Predicted].Count.sum() == 4064
    assert all(abs(cells.groupby("Actual").Share.sum() - 1) < 1e-8)
    scores = seed_scores(runs)
    changes = scores["Mild augmentation"] - scores["Standard"]
    assert changes.mean() == pytest.approx(.00218, abs=.0001)
    assert (changes > 0).sum() == 1


def test_incompatible_training_selection():
    runs = load_runs(LABELS, ())
    runs["knn"]["selection_sha256"] = "different"
    with pytest.raises(ValueError, match="Incompatible"):
        validate_runs(runs, LABELS)
