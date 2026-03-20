"""Convolutional Neural Network classifier for MNIST digit recognition."""

import numpy as np

from .interface import MnistClassifierInterface


class CNNMnistClassifier(MnistClassifierInterface):
    """MNIST classifier using a Keras Convolutional Neural Network.

    Architecture:
        Conv2D(32, 3x3, relu) -> MaxPool(2x2) ->
        Conv2D(64, 3x3, relu) -> MaxPool(2x2) ->
        Flatten -> Dense(64, relu) -> Dropout(0.5) -> Dense(10, softmax)

    Args:
        epochs: Number of training epochs.
        batch_size: Training batch size.
        learning_rate: Adam optimizer learning rate.
        verbose: Keras training verbosity (0=silent, 1=progress, 2=one line/epoch).
    """

    def __init__(self, epochs: int = 5, batch_size: int = 64,
                 learning_rate: float = 0.001, verbose: int = 1):
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.verbose = verbose
        self.model = None

    def _build_model(self):
        """Build and compile the Keras CNN model."""
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import (Conv2D, MaxPooling2D, Flatten,
                                             Dense, Dropout)
        from tensorflow.keras.optimizers import Adam

        self.model = Sequential([
            Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
            MaxPooling2D((2, 2)),
            Conv2D(64, (3, 3), activation='relu'),
            MaxPooling2D((2, 2)),
            Flatten(),
            Dense(64, activation='relu'),
            Dropout(0.5),
            Dense(10, activation='softmax')
        ])
        self.model.compile(
            optimizer=Adam(learning_rate=self.learning_rate),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        """Train the CNN on MNIST images reshaped to (n, 28, 28, 1)."""
        self._build_model()

        # Add channel dimension: (n, 28, 28) -> (n, 28, 28, 1)
        X_cnn = X_train.reshape(-1, 28, 28, 1)

        self.history = self.model.fit(
            X_cnn, y_train,
            epochs=self.epochs,
            batch_size=self.batch_size,
            validation_split=0.1,
            verbose=self.verbose
        )

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict digit classes for input images."""
        X_cnn = X.reshape(-1, 28, 28, 1)
        predictions = self.model.predict(X_cnn, verbose=0)
        return np.argmax(predictions, axis=1)
