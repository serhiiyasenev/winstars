"""MNIST data loading and preprocessing utilities."""

import numpy as np


def load_mnist():
    """Load and preprocess the MNIST dataset.

    Downloads MNIST via Keras and normalizes pixel values to [0, 1].

    Returns:
        Tuple of (X_train, y_train, X_test, y_test) where:
            X_train: shape (60000, 28, 28), float32 in [0, 1]
            y_train: shape (60000,), int labels 0-9
            X_test:  shape (10000, 28, 28), float32 in [0, 1]
            y_test:  shape (10000,), int labels 0-9
    """
    from tensorflow.keras.datasets import mnist

    (X_train, y_train), (X_test, y_test) = mnist.load_data()

    # Normalize pixel values from [0, 255] to [0, 1]
    X_train = X_train.astype(np.float32) / 255.0
    X_test = X_test.astype(np.float32) / 255.0

    return X_train, y_train, X_test, y_test
