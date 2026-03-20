"""Random Forest classifier for MNIST digit recognition."""

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from .interface import MnistClassifierInterface


class RandomForestMnistClassifier(MnistClassifierInterface):
    """MNIST classifier using scikit-learn's Random Forest.

    Flattens 28x28 images to 784-dimensional vectors before
    fitting a Random Forest ensemble.

    Args:
        n_estimators: Number of trees in the forest.
        random_state: Random seed for reproducibility.
        n_jobs: Number of parallel jobs (-1 uses all cores).
    """

    def __init__(self, n_estimators: int = 100, random_state: int = 42,
                 n_jobs: int = -1):
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            random_state=random_state,
            n_jobs=n_jobs
        )

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        """Train the Random Forest on flattened MNIST images."""
        # Flatten images: (n, 28, 28) -> (n, 784)
        X_flat = X_train.reshape(X_train.shape[0], -1)
        self.model.fit(X_flat, y_train)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict digit classes for input images."""
        X_flat = X.reshape(X.shape[0], -1)
        return self.model.predict(X_flat)
