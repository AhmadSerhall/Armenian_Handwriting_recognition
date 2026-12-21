# Ahmad Serhal and Melissa Karakouzian
"""Utilities for inspecting the most frequent real classification mistakes."""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class ErrorPair:
    """A true-to-predicted label confusion and its observed count."""

    expected_label: int
    predicted_label: int
    count: int


class ErrorAnalyzer:
    """Summarize common error pairs without inventing qualitative explanations."""

    def analyze(
        self,
        expected_labels: Sequence[int] | np.ndarray,
        predicted_labels: Sequence[int] | np.ndarray,
        limit: int = 10,
    ) -> list[ErrorPair]:
        """Return the most common incorrect true-to-predicted label pairs."""
        if limit <= 0:
            raise ValueError("limit must be a positive integer.")
        pairs = Counter(
            (int(expected), int(predicted))
            for expected, predicted in zip(expected_labels, predicted_labels, strict=True)
            if expected != predicted
        )
        return [
            ErrorPair(expected, predicted, count)
            for (expected, predicted), count in pairs.most_common(limit)
        ]
