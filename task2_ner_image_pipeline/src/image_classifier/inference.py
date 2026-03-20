"""Parametrized inference script for the animal image classification model.

Classifies a single image and returns the predicted animal class with confidence.

Usage:
    python -m src.image_classifier.inference \
        --model_path models/image_classifier/best_model.pth \
        --image_path path/to/image.jpg
"""

import argparse
import json
import os
from typing import Tuple

import torch
from PIL import Image
from torchvision import models

from .dataset import get_val_transforms
from ..config import ANIMAL_CLASSES, DEVICE


def load_image_model(model_path: str, class_to_idx_path: str = None,
                     device: str = DEVICE):
    """Load the trained image classification model.

    Args:
        model_path: Path to the saved model weights (.pth file).
        class_to_idx_path: Path to the class-to-index mapping JSON.
                           If None, infers from model_path's parent directory.
        device: Device to load the model on.

    Returns:
        Tuple of (model, idx_to_class dict, transform).
    """
    # Load class mapping
    if class_to_idx_path is None:
        model_dir = os.path.dirname(model_path)
        class_to_idx_path = os.path.join(model_dir, "class_to_idx.json")

    if os.path.exists(class_to_idx_path):
        with open(class_to_idx_path, 'r') as f:
            class_to_idx = json.load(f)
    else:
        # Default mapping based on ANIMAL_CLASSES
        class_to_idx = {name: i for i, name in enumerate(sorted(ANIMAL_CLASSES))}

    idx_to_class = {v: k for k, v in class_to_idx.items()}
    num_classes = len(class_to_idx)

    # Build model architecture and load weights
    model = models.efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = torch.nn.Sequential(
        torch.nn.Dropout(p=0.2),
        torch.nn.Linear(in_features, num_classes)
    )
    model.load_state_dict(
        torch.load(model_path, map_location=device, weights_only=True)
    )
    model.to(device)
    model.eval()

    transform = get_val_transforms()

    return model, idx_to_class, transform


def classify_image(image_path: str, model, idx_to_class: dict,
                   transform, device: str = DEVICE) -> Tuple[str, float]:
    """Classify a single image.

    Args:
        image_path: Path to the image file.
        model: Trained image classification model.
        idx_to_class: Index-to-class-name mapping.
        transform: Image preprocessing transforms.
        device: Device for inference.

    Returns:
        Tuple of (predicted_class_name, confidence_score).
    """
    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        confidence, predicted_idx = probabilities.max(1)

    predicted_class = idx_to_class[predicted_idx.item()]
    return predicted_class, confidence.item()


def parse_args():
    parser = argparse.ArgumentParser(description="Classify an animal image")
    parser.add_argument("--model_path", type=str,
                        default="models/image_classifier/best_model.pth",
                        help="Path to the trained model weights")
    parser.add_argument("--image_path", type=str, required=True,
                        help="Path to the image to classify")
    parser.add_argument("--device", type=str, default=DEVICE,
                        help="Device for inference (cuda/cpu)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    model, idx_to_class, transform = load_image_model(args.model_path, device=args.device)
    predicted_class, confidence = classify_image(
        args.image_path, model, idx_to_class, transform, args.device
    )
    print(f"Image: {args.image_path}")
    print(f"Predicted class: {predicted_class}")
    print(f"Confidence: {confidence:.4f}")
