"""Parametrized inference script for the NER (animal entity extraction) model.

Extracts animal names from input text using a fine-tuned BERT model.

Usage:
    python -m src.ner.inference \
        --model_path models/ner \
        --text "There is a cow in the field"
"""

import argparse
from typing import List, Tuple

import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification

from ..config import NER_ID2LABEL, DEVICE, SYNONYM_TO_CLASS


def load_ner_model(model_path: str, device: str = DEVICE):
    """Load the trained NER model and tokenizer.

    Args:
        model_path: Path to the saved model directory.
        device: Device to load the model on.

    Returns:
        Tuple of (model, tokenizer).
    """
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForTokenClassification.from_pretrained(model_path)
    model.to(device)
    model.eval()
    return model, tokenizer


def extract_animals(text: str, model, tokenizer, device: str = DEVICE) -> List[str]:
    """Extract animal names from text using the NER model.

    Args:
        text: Input text to analyze.
        model: Trained NER model.
        tokenizer: Tokenizer corresponding to the model.
        device: Device for inference.

    Returns:
        List of extracted animal names (normalized to canonical class names
        when possible).
    """
    # Tokenize
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=128,
        return_offsets_mapping=True
    )
    offset_mapping = inputs.pop("offset_mapping")[0]
    inputs = {k: v.to(device) for k, v in inputs.items()}

    # Predict
    with torch.no_grad():
        outputs = model(**inputs)
    predictions = torch.argmax(outputs.logits, dim=-1)[0].cpu().numpy()

    # Extract entities by gathering tokens with B-ANIMAL/I-ANIMAL labels
    entities = []
    current_entity_tokens = []

    for idx, (pred, (start, end)) in enumerate(zip(predictions, offset_mapping)):
        if start == 0 and end == 0:
            # Special token ([CLS], [SEP], [PAD])
            continue

        label = NER_ID2LABEL.get(pred, "O")

        if label == "B-ANIMAL":
            # Save previous entity if exists
            if current_entity_tokens:
                entities.append(text[current_entity_tokens[0][0]:current_entity_tokens[-1][1]])
            current_entity_tokens = [(start.item(), end.item())]
        elif label == "I-ANIMAL" and current_entity_tokens:
            current_entity_tokens.append((start.item(), end.item()))
        else:
            if current_entity_tokens:
                entities.append(text[current_entity_tokens[0][0]:current_entity_tokens[-1][1]])
                current_entity_tokens = []

    # Don't forget the last entity
    if current_entity_tokens:
        entities.append(text[current_entity_tokens[0][0]:current_entity_tokens[-1][1]])

    # Normalize to canonical class names using synonym mapping
    normalized = []
    for entity in entities:
        entity_lower = entity.lower().strip()
        canonical = SYNONYM_TO_CLASS.get(entity_lower, entity_lower)
        normalized.append(canonical)

    return normalized


def parse_args():
    parser = argparse.ArgumentParser(description="Extract animal names from text using NER")
    parser.add_argument("--model_path", type=str, default="models/ner",
                        help="Path to the trained NER model")
    parser.add_argument("--text", type=str, required=True,
                        help="Input text to extract animals from")
    parser.add_argument("--device", type=str, default=DEVICE,
                        help="Device for inference (cuda/cpu)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    model, tokenizer = load_ner_model(args.model_path, args.device)
    animals = extract_animals(args.text, model, tokenizer, args.device)
    print(f"Input text: {args.text}")
    print(f"Extracted animals: {animals}")
