"""Utility functions for model evaluation and visualization."""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def evaluate_model(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute classification metrics.

    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.

    Returns:
        Dictionary with 'accuracy', 'report' (str), and 'confusion_matrix'.
    """
    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'report': classification_report(y_true, y_pred),
        'confusion_matrix': confusion_matrix(y_true, y_pred)
    }


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray,
                          title: str = "Confusion Matrix"):
    """Plot a confusion matrix heatmap.

    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.
        title: Plot title.
    """
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=range(10), yticklabels=range(10))
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title(title)
    plt.tight_layout()
    plt.show()


def plot_sample_predictions(X: np.ndarray, y_true: np.ndarray,
                            y_pred: np.ndarray, n: int = 10):
    """Show sample images with true and predicted labels.

    Correct predictions are shown in green, incorrect in red.

    Args:
        X: Images with shape (n_samples, 28, 28).
        y_true: Ground truth labels.
        y_pred: Predicted labels.
        n: Number of samples to display.
    """
    fig, axes = plt.subplots(1, n, figsize=(2 * n, 2.5))
    indices = np.random.choice(len(X), n, replace=False)

    for ax, idx in zip(axes, indices):
        ax.imshow(X[idx], cmap='gray')
        color = 'green' if y_true[idx] == y_pred[idx] else 'red'
        ax.set_title(f"T:{y_true[idx]} P:{y_pred[idx]}", color=color, fontsize=10)
        ax.axis('off')

    plt.suptitle("Sample Predictions (Green=Correct, Red=Wrong)", fontsize=12)
    plt.tight_layout()
    plt.show()


def plot_training_history(history):
    """Plot training and validation loss/accuracy curves.

    Args:
        history: Keras History object returned by model.fit().
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    # Loss
    ax1.plot(history.history['loss'], label='Train Loss')
    ax1.plot(history.history['val_loss'], label='Val Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training & Validation Loss')
    ax1.legend()

    # Accuracy
    ax2.plot(history.history['accuracy'], label='Train Accuracy')
    ax2.plot(history.history['val_accuracy'], label='Val Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('Training & Validation Accuracy')
    ax2.legend()

    plt.tight_layout()
    plt.show()
