"""Full pipeline: text + image -> boolean.

Combines NER (animal extraction from text) and image classification
(animal identification from image) to verify whether the user's text
description matches the provided image.

Usage:
    python -m src.pipeline \
        --text "There is a cow in the picture" \
        --image_path path/to/image.jpg \
        --ner_model_path models/ner \
        --image_model_path models/image_classifier/best_model.pth
"""

import argparse
import sys

from .ner.inference import load_ner_model, extract_animals
from .image_classifier.inference import load_image_model, classify_image
from .config import DEVICE, SYNONYM_TO_CLASS


def run_pipeline(
    text: str,
    image_path: str,
    ner_model_path: str = "models/ner",
    image_model_path: str = "models/image_classifier/best_model.pth",
    device: str = DEVICE,
    verbose: bool = True
) -> bool:
    """Run the full NER + image classification pipeline.

    Steps:
    1. Extract animal names from the text using NER.
    2. Classify the animal in the image.
    3. Check if any extracted animal matches the image classification.

    Args:
        text: User's text describing an animal (e.g., "There is a cow in the picture").
        image_path: Path to the image file.
        ner_model_path: Path to the trained NER model directory.
        image_model_path: Path to the trained image classifier weights.
        device: Device for inference.
        verbose: If True, print intermediate results.

    Returns:
        True if the animal mentioned in text matches the animal in the image,
        False otherwise.
    """
    # Step 1: Extract animals from text
    ner_model, tokenizer = load_ner_model(ner_model_path, device)
    extracted_animals = extract_animals(text, ner_model, tokenizer, device)

    if verbose:
        print(f"Text: \"{text}\"")
        print(f"Extracted animals: {extracted_animals}")

    if not extracted_animals:
        if verbose:
            print("No animal entities found in text. Result: False")
        return False

    # Step 2: Classify the image
    img_model, idx_to_class, transform = load_image_model(
        image_model_path, device=device
    )
    predicted_class, confidence = classify_image(
        image_path, img_model, idx_to_class, transform, device
    )

    if verbose:
        print(f"Image classified as: '{predicted_class}' (confidence: {confidence:.2%})")
        if confidence < 0.5:
            print("  Warning: Low confidence prediction!")

    # Step 3: Check for match
    # Normalize extracted animals to canonical class names
    normalized_animals = set()
    for animal in extracted_animals:
        canonical = SYNONYM_TO_CLASS.get(animal.lower(), animal.lower())
        normalized_animals.add(canonical)

    match = predicted_class in normalized_animals

    if verbose:
        print(f"Normalized text animals: {normalized_animals}")
        print(f"Result: {match}")

    return match


def parse_args():
    parser = argparse.ArgumentParser(
        description="Pipeline: verify if text description matches animal in image"
    )
    parser.add_argument("--text", type=str, required=True,
                        help="Text describing an animal")
    parser.add_argument("--image_path", type=str, required=True,
                        help="Path to the animal image")
    parser.add_argument("--ner_model_path", type=str, default="models/ner",
                        help="Path to the trained NER model")
    parser.add_argument("--image_model_path", type=str,
                        default="models/image_classifier/best_model.pth",
                        help="Path to the trained image classifier")
    parser.add_argument("--device", type=str, default=DEVICE,
                        help="Device for inference (cuda/cpu)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    result = run_pipeline(
        text=args.text,
        image_path=args.image_path,
        ner_model_path=args.ner_model_path,
        image_model_path=args.image_model_path,
        device=args.device
    )
    sys.exit(0 if result else 1)
