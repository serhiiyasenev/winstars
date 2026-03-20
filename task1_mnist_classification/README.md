# Task 1: MNIST Image Classification + OOP

MNIST digit classification using three models unified behind a common abstract interface and facade pattern.

## Architecture

```
MnistClassifierInterface (ABC)
├── RandomForestMnistClassifier  (sklearn)
├── NeuralNetworkMnistClassifier (Keras Dense)
└── CNNMnistClassifier           (Keras Conv2D)

MnistClassifier (facade) ← takes algorithm="rf"|"nn"|"cnn"
```

- **Interface** (`src/interface.py`): Abstract base class with `train()` and `predict()` methods.
- **Models**: Three implementations, each handling its own input reshaping internally.
- **Facade** (`src/classifier.py`): Routes to the correct model based on the `algorithm` parameter. Uses lazy imports to avoid loading TensorFlow when only Random Forest is needed.

## Setup

```bash
# Requires Python 3.10-3.12 (TensorFlow compatibility)
python -m venv venv
source venv/bin/activate        # Linux/Mac
# venv\Scripts\activate         # Windows

pip install -r requirements.txt
```

## Usage

```python
from src.data_loader import load_mnist
from src.classifier import MnistClassifier

X_train, y_train, X_test, y_test = load_mnist()

# Switch models with a single parameter change
classifier = MnistClassifier(algorithm="cnn")  # or "rf", "nn"
classifier.train(X_train, y_train)
predictions = classifier.predict(X_test)
```

## Results

### Model Accuracy Comparison

| Model | Algorithm | Accuracy | Training Time |
|-------|-----------|----------|---------------|
| Random Forest | `rf` | **97.04%** | 10.6s |
| Feed-Forward NN | `nn` | **97.88%** | 47.3s |
| CNN | `cnn` | **99.09%** | 50.6s |

![Accuracy Comparison](assets/accuracy_comparison.png)

### Confusion Matrices

![Confusion Matrices](assets/confusion_matrices.png)

### Sample Predictions

![Sample Predictions](assets/sample_predictions.png)

### Training Time

![Training Time](assets/training_time.png)

### Edge Cases

Models handle unusual inputs (blank, noise, inverted, rotated) without crashing — though predictions on out-of-distribution inputs are not meaningful.

![Edge Cases](assets/edge_cases.png)

## Demo

See `notebooks/demo.ipynb` for a full interactive walkthrough including:
- Training and evaluation of all 3 models
- Confusion matrices and training curves
- Model comparison (accuracy, training time, inference time)
- Edge cases (blank images, noise, inverted/rotated digits)
- Facade pattern demonstration

```bash
cd notebooks
jupyter notebook demo.ipynb
```

## Project Structure

```
task1_mnist_classification/
├── README.md
├── requirements.txt
├── assets/                 # Result images for README
├── src/
│   ├── __init__.py
│   ├── interface.py        # MnistClassifierInterface (ABC)
│   ├── random_forest.py    # Random Forest implementation
│   ├── neural_network.py   # Feed-Forward NN implementation
│   ├── cnn.py              # CNN implementation
│   ├── classifier.py       # MnistClassifier facade
│   ├── data_loader.py      # MNIST loading and preprocessing
│   └── utils.py            # Evaluation and visualization helpers
├── models/                 # Saved model artifacts (gitignored)
└── notebooks/
    └── demo.ipynb          # Full demonstration notebook
```
