"""NER dataset generation and PyTorch Dataset for animal entity recognition.

Generates synthetic training sentences with BIO-tagged animal entities,
and provides a Dataset class for fine-tuning BERT on token classification.
"""

import json
import random
from pathlib import Path
from typing import List, Dict, Optional

import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer

from ..config import ANIMAL_CLASSES, ANIMAL_SYNONYMS, NER_LABEL2ID, NER_MAX_LENGTH

# Sentence templates where {} is replaced with an animal name.
# Multiple templates ensure the NER model generalizes to varied phrasings.
TEMPLATES = [
    "There is a {} in the picture.",
    "I can see a {} in this image.",
    "The photo shows a {}.",
    "Look at that {}!",
    "A {} is standing in the field.",
    "I think there is a {} here.",
    "The {} looks beautiful.",
    "Is that a {} in the background?",
    "I spotted a {} near the tree.",
    "The {} was resting by the river.",
    "Can you see the {}?",
    "A wild {} appeared in the garden.",
    "This picture contains a {}.",
    "There seems to be a {} in the photo.",
    "I believe this is a {}.",
    "The image features a {} in its natural habitat.",
    "A {} can be seen in the foreground.",
    "What a magnificent {}!",
    "Is this a {}?",
    "That looks like a {} to me.",
    "I see a big {} over there.",
    "The small {} is hiding behind the bush.",
    "A beautiful {} is captured in this photograph.",
    "I noticed a {} in the corner of the image.",
    "There is a young {} playing in the grass.",
    "The {} is looking directly at the camera.",
    "A friendly {} was spotted near the road.",
    "In this picture, we can observe a {}.",
    "The majestic {} stands proudly.",
    "I found a {} in the photograph.",
    "This must be a {}.",
    "The picture has a {} in it.",
    "Someone captured a {} on camera.",
    "An adorable {} sits in the meadow.",
    "The large {} dominates the scene.",
    "Do you see the {} near the water?",
    "A curious {} peeks from behind a rock.",
    "The {} grazes peacefully in the field.",
    "Here is a photo of a {}.",
    "This image depicts a {}.",
    "A lone {} wanders through the forest.",
    "The picture clearly shows a {}.",
    "I have never seen such a beautiful {}.",
    "The {} in this photo is remarkable.",
    "There appears to be a {} in the distance.",
    "I think I can spot a {} in the picture.",
    "A {} roams freely in the wild.",
    "The photograph features a stunning {}.",
    "Is there a {} in this image?",
    "The {} catches everyone's attention.",
]

# Templates with no animal (negative examples)
NEGATIVE_TEMPLATES = [
    "This is a beautiful landscape.",
    "The picture shows a sunset over the mountains.",
    "I can see a tree in the background.",
    "There is nothing interesting in this photo.",
    "The image shows a city skyline.",
    "What a wonderful day it is.",
    "This photograph captures a river flowing.",
    "I see some flowers in the garden.",
    "The sky looks very cloudy today.",
    "There is a house on the hill.",
    "The beach looks empty in this picture.",
    "I can see a car parked outside.",
    "This is a photo of a building.",
    "The forest looks very dense.",
    "What do you see in this image?",
]


def _tokenize_and_tag(sentence: str, animal: Optional[str]) -> Dict:
    """Split a sentence into tokens and assign BIO tags.

    Args:
        sentence: The full sentence text.
        animal: The animal name inserted, or None for negative examples.

    Returns:
        Dict with 'tokens' (list of words) and 'ner_tags' (list of BIO labels).
    """
    tokens = sentence.split()
    tags = ["O"] * len(tokens)

    if animal:
        animal_tokens = animal.split()
        # Find the animal tokens in the sentence
        for i in range(len(tokens)):
            # Check if the animal phrase starts at position i
            match = True
            for j, at in enumerate(animal_tokens):
                if i + j >= len(tokens):
                    match = False
                    break
                # Strip punctuation for comparison
                clean_token = tokens[i + j].strip(".,!?;:'\"()[]")
                if clean_token.lower() != at.lower():
                    match = False
                    break
            if match:
                tags[i] = "B-ANIMAL"
                for j in range(1, len(animal_tokens)):
                    tags[i + j] = "I-ANIMAL"
                break

    return {"tokens": tokens, "ner_tags": tags}


def generate_ner_training_data(
    animal_classes: List[str] = None,
    num_samples: int = 5000,
    negative_ratio: float = 0.15,
    seed: int = 42
) -> List[Dict]:
    """Generate synthetic NER training data with BIO-tagged animal entities.

    Creates sentences from templates with randomly inserted animal names,
    plus negative examples with no entities.

    Args:
        animal_classes: List of animal class names to use.
        num_samples: Total number of samples to generate.
        negative_ratio: Fraction of samples that are negative (no animals).
        seed: Random seed for reproducibility.

    Returns:
        List of dicts, each with 'tokens' and 'ner_tags' keys.
    """
    if animal_classes is None:
        animal_classes = ANIMAL_CLASSES

    random.seed(seed)
    data = []

    num_negative = int(num_samples * negative_ratio)
    num_positive = num_samples - num_negative

    # Generate positive examples (with animals)
    for _ in range(num_positive):
        animal_class = random.choice(animal_classes)
        # Pick a random synonym or the class name itself
        synonyms = ANIMAL_SYNONYMS.get(animal_class, [animal_class])
        animal_name = random.choice(synonyms)
        template = random.choice(TEMPLATES)
        sentence = template.format(animal_name)
        data.append(_tokenize_and_tag(sentence, animal_name))

    # Generate negative examples (no animals)
    for _ in range(num_negative):
        sentence = random.choice(NEGATIVE_TEMPLATES)
        data.append(_tokenize_and_tag(sentence, None))

    random.shuffle(data)
    return data


def save_ner_dataset(data: List[Dict], path: str) -> None:
    """Save NER dataset to a JSON file."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_ner_dataset(path: str) -> List[Dict]:
    """Load NER dataset from a JSON file."""
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


class NERDataset(Dataset):
    """PyTorch Dataset for NER token classification with BERT.

    Handles tokenization and BIO label alignment with BERT's
    wordpiece tokenizer, assigning -100 to non-first subtokens
    so they are ignored during loss computation.

    Args:
        data: List of dicts with 'tokens' and 'ner_tags' keys.
        tokenizer: HuggingFace tokenizer instance.
        max_length: Maximum sequence length for tokenization.
    """

    def __init__(self, data: List[Dict], tokenizer: AutoTokenizer,
                 max_length: int = NER_MAX_LENGTH):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        tokens = item["tokens"]
        ner_tags = item["ner_tags"]

        # Tokenize with word-level alignment info
        encoding = self.tokenizer(
            tokens,
            is_split_into_words=True,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        # Align labels with wordpiece tokens
        word_ids = encoding.word_ids()
        label_ids = []
        previous_word_id = None

        for word_id in word_ids:
            if word_id is None:
                # Special tokens ([CLS], [SEP], [PAD])
                label_ids.append(-100)
            elif word_id != previous_word_id:
                # First subtoken of a word: assign the word's label
                label_ids.append(NER_LABEL2ID[ner_tags[word_id]])
            else:
                # Subsequent subtokens: assign -100 (ignored in loss)
                label_ids.append(-100)
            previous_word_id = word_id

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(label_ids, dtype=torch.long)
        }
