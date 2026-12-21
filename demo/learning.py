# Ahmad Serhal and Melissa Karakouzian
"""Session practice statistics and real examples from the training split."""

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from random import choice

import numpy as np
from PIL import Image

FREE = "Free Practice"
RANDOM = "Random Challenge"
FOCUS = "Difficult Letters"


@dataclass
class PracticeLog:
    """Count the first successful inference in each round only."""

    attempts: Counter = field(default_factory=Counter)
    matches: Counter = field(default_factory=Counter)
    confusions: Counter = field(default_factory=Counter)
    streak: int = 0
    best: int = 0
    last_round: int = -1

    def record(self, round_id: int, target: str, predicted: str) -> bool:
        if round_id <= self.last_round:
            return False
        self.last_round = round_id
        self.attempts[target] += 1
        if target == predicted:
            self.matches[target] += 1
            self.streak += 1
            self.best = max(self.best, self.streak)
        else:
            self.confusions[target, predicted] += 1
            self.streak = 0
        return True

    def ranked(self) -> list[str]:
        """Lowest match rate first, breaking ties by number of misses."""
        return sorted(self.attempts, key=lambda k: (
            self.matches[k] / self.attempts[k], self.matches[k] - self.attempts[k]
        ))

    def difficult(self) -> list[str]:
        return [k for k in self.ranked() if self.matches[k] < self.attempts[k]]

    def challenge(self, mode: str, letters: list[str], current: str) -> str:
        pool = self.difficult()[:5] if mode == FOCUS else letters
        if not pool:
            pool = letters
        return choice([k for k in pool if k != current] or pool)


def training_examples(path: Path, classes: int) -> dict[int, list[Image.Image]]:
    """Keep only twelve evenly spaced examples per label in memory."""
    with np.load(path, allow_pickle=False) as data:
        labels, images = data["labels"], data["images"]
        if images.shape != (len(labels), 64, 64) or set(labels) != set(range(classes)):
            raise ValueError("Training examples do not match the prepared classes.")
        gallery = {}
        for index in range(classes):
            rows = np.flatnonzero(labels == index)
            selected = rows[np.linspace(0, len(rows)-1, min(12, len(rows)), dtype=int)]
            gallery[index] = [
                Image.fromarray(np.uint8(255 * (1 - images[row].clip(0, 1))))
                for row in selected
            ]
        return gallery
