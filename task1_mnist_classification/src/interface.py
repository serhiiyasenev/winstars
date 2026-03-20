"""Abstract interface for MNIST classifiers.

Defines the contract that all MNIST classification models must implement,
ensuring consistent train/predict behavior regardless of the underlying algorithm.
"""

from abc import ABC, abstractmethod
import numpy as np


class MnistClassifierInterface(ABC):
    """Abstract base class for MNIST classifiers.

    All MNIST classification models must inherit from this class
    and implement the train() and predict() methods.
    """

    @abstractmethod
    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        """Train the model on MNIST training data.

        Args:
            X_train: Training images with shape (n_samples, 28, 28),
                     pixel values in [0, 1].
            y_train: Training labels with shape (n_samples,), values 0-9.
        """
        pass

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict digit classes for input images.

        Args:
            X: Input images with shape (n_samples, 28, 28),
               pixel values in [0, 1].

        Returns:
            Predicted labels with shape (n_samples,), values 0-9.
        """
        pass
