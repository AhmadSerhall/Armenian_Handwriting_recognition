# Ahmad Serhal and Melissa Karakouzian
"""scikit-learn k-Nearest Neighbors baseline for Aybloom."""

from collections.abc import Sequence

import numpy as np
from sklearn.neighbors import KNeighborsClassifier as SklearnKNNClassifier


class KNNClassifier:
    """Thin, typed wrapper around scikit-learn's k-NN classifier."""

    def __init__(
        self,
        n_neighbors: int = 5,
        weights: str = "distance",
        n_jobs: int | None = -1,
    ) -> None:
        if n_neighbors <= 0:
            raise ValueError("n_neighbors must be a positive integer.")
        self.n_neighbors = n_neighbors
        self.estimator = SklearnKNNClassifier(
            n_neighbors=n_neighbors,
            weights=weights,
            n_jobs=n_jobs,
        )

    def fit(
        self,
        features: np.ndarray,
        labels: Sequence[int] | np.ndarray,
    ) -> "KNNClassifier":
        """Fit the baseline on flattened image features and integer labels."""
        self.estimator.fit(self._validate_features(features), labels)
        return self

    def predict(self, features: np.ndarray) -> np.ndarray:
        """Predict labels for flattened image features."""
        return self.estimator.predict(self._validate_features(features))

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        """Return class probabilities for flattened image features."""
        return self.estimator.predict_proba(self._validate_features(features))

    @staticmethod
    def _validate_features(features: np.ndarray) -> np.ndarray:
        """Require a two-dimensional sample-by-feature NumPy array."""
        array = np.asarray(features, dtype=np.float32)
        if array.ndim != 2:
            raise ValueError("features must have shape (samples, features).")
        if len(array) == 0:
            raise ValueError("features must contain at least one sample.")
        return array
