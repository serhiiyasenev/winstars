"""Feed-Forward Neural Network classifier for MNIST digit recognition."""

import numpy as np

from .interface import MnistClassifierInterface


class NeuralNetworkMnistClassifier(MnistClassifierInterface):
    """MNIST classifier using a Keras feed-forward (dense) neural network.

    Architecture: 784 -> 128(relu) -> Dropout(0.2) -> 64(relu) -> Dropout(0.2) -> 10(softmax)

    Args:
        epochs: Number of training epochs.
        batch_size: Training batch size.
        learning_rate: Adam optimizer learning rate.
        verbose: Keras training verbosity (0=silent, 1=progress, 2=one line/epoch).
    """

    def __init__(self, epochs: int = 10, batch_size: int = 128,
                 learning_rate: float = 0.001, verbose: int = 1):
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.verbose = verbose
        self.model = None

    def _build_model(self):
        """Build and compile the Keras Sequential model."""
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import Dense, Dropout
        from tensorflow.keras.optimizers import Adam

        self.model = Sequential([
            Dense(128, activation='relu', input_shape=(784,)),
            Dropout(0.2),
            Dense(64, activation='relu'),
            Dropout(0.2),
            Dense(10, activation='softmax')
        ])
        self.model.compile(
            optimizer=Adam(learning_rate=self.learning_rate),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        """Train the feed-forward NN on flattened MNIST images."""
        self._build_model()

        # Flatten images: (n, 28, 28) -> (n, 784)
        X_flat = X_train.reshape(X_train.shape[0], -1)

        self.history = self.model.fit(
            X_flat, y_train,
            epochs=self.epochs,
            batch_size=self.batch_size,
            validation_split=0.1,
            verbose=self.verbose
        )

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict digit classes for input images."""
        X_flat = X.reshape(X.shape[0], -1)
        predictions = self.model.predict(X_flat, verbose=0)
        return np.argmax(predictions, axis=1)
