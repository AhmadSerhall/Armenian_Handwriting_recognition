# Ahmad Serhal and Melissa Karakouzian
"""Practice scoring, recommendations and training samples."""

import numpy as np

from demo.learning import FOCUS, RANDOM, PracticeLog, training_examples


def test_round_scored_once_and_streak_resets():
    log = PracticeLog()
    assert log.record(1, "Ա", "Ա")
    assert not log.record(1, "Ա", "Բ")
    log.record(2, "Բ", "Բ")
    log.record(3, "Գ", "Ա")
    assert (log.streak, log.best, log.attempts.total(), log.matches.total()) == (0, 2, 3, 2)
    assert log.confusions == {("Գ", "Ա"): 1}


def test_challenges_and_recommendations():
    log = PracticeLog()
    letters = ["Ա", "Բ"]
    for mode in (RANDOM, FOCUS):
        assert log.challenge(mode, letters, "Ա") == "Բ"
    log.record(1, "Ա", "Բ")
    assert log.challenge(FOCUS, letters, "Ա") == "Ա"
    log.record(2, "Ա", "Ա")
    log.record(3, "Բ", "Ա")
    assert log.difficult() == ["Բ", "Ա"]


def test_examples_follow_numeric_labels(tmp_path):
    path = tmp_path / "train.npz"
    np.savez(path, labels=[1, 0], images=np.stack([np.ones((64, 64)), np.zeros((64, 64))]))
    samples = training_examples(path, 2)
    assert samples[1][0].getpixel((0, 0)) == 0
    assert samples[0][0].getpixel((0, 0)) == 255
