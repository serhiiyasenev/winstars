"""Facade class that provides a unified interface for all MNIST classifiers.

Usage:
    classifier = MnistClassifier(algorithm="cnn")
    classifier.train(X_train, y_train)
    predictions = classifier.predict(X_test)
"""

import numpy as np


class MnistClassifier:
    """Facade that delegates to the appropriate MNIST classifier implementation.

    Accepts an algorithm name and routes all train/predict calls to the
    corresponding model class, ensuring identical input/output contracts
    regardless of the selected algorithm.

    Args:
        algorithm: One of "rf" (Random Forest), "nn" (Neural Network),
                   or "cnn" (Convolutional Neural Network).

    Raises:
        ValueError: If the algorithm is not one of the supported values.
    """

    ALGORITHMS = {"rf", "nn", "cnn"}

    def __init__(self, algorithm: str, **kwargs):
        if algorithm not in self.ALGORITHMS:
            raise ValueError(
                f"Unknown algorithm '{algorithm}'. "
                f"Supported algorithms: {sorted(self.ALGORITHMS)}"
            )

        # Lazy imports to avoid loading heavy frameworks unnecessarily
        if algorithm == "rf":
            from .random_forest import RandomForestMnistClassifier
            self._classifier = RandomForestMnistClassifier(**kwargs)
        elif algorithm == "nn":
            from .neural_network import NeuralNetworkMnistClassifier
            self._classifier = NeuralNetworkMnistClassifier(**kwargs)
        elif algorithm == "cnn":
            from .cnn import CNNMnistClassifier
            self._classifier = CNNMnistClassifier(**kwargs)

        self.algorithm = algorithm

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        """Train the selected model on MNIST data.

        Args:
            X_train: Training images, shape (n_samples, 28, 28), values in [0, 1].
            y_train: Training labels, shape (n_samples,), values 0-9.
        """
        self._classifier.train(X_train, y_train)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict digit classes using the selected model.

        Args:
            X: Input images, shape (n_samples, 28, 28), values in [0, 1].

        Returns:
            Predicted labels, shape (n_samples,), values 0-9.
        """
        return self._classifier.predict(X)
