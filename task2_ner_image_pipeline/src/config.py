"""Central configuration for the NER + Image Classification pipeline."""

import torch

# Animal classes used across the pipeline
ANIMAL_CLASSES = [
    "dog", "cat", "horse", "spider", "butterfly",
    "chicken", "sheep", "cow", "squirrel", "elephant"
]

# Animals-10 dataset has Italian folder names
ANIMALS10_FOLDER_MAP = {
    "cane": "dog",
    "cavallo": "horse",
    "elefante": "elephant",
    "farfalla": "butterfly",
    "gallina": "chicken",
    "gatto": "cat",
    "mucca": "cow",
    "pecora": "sheep",
    "ragno": "spider",
    "scoiattolo": "squirrel"
}

# Reverse mapping: English -> Italian (for dataset folder lookup)
ENGLISH_TO_ITALIAN = {v: k for k, v in ANIMALS10_FOLDER_MAP.items()}

# Synonym mapping for flexible text matching in the pipeline
ANIMAL_SYNONYMS = {
    "dog": ["dog", "dogs", "puppy", "puppies", "canine", "hound"],
    "cat": ["cat", "cats", "kitten", "kittens", "kitty", "feline"],
    "horse": ["horse", "horses", "pony", "ponies", "stallion", "mare", "foal"],
    "spider": ["spider", "spiders", "arachnid", "tarantula"],
    "butterfly": ["butterfly", "butterflies"],
    "chicken": ["chicken", "chickens", "hen", "hens", "rooster", "chick"],
    "sheep": ["sheep", "lamb", "lambs", "ewe", "ram"],
    "cow": ["cow", "cows", "cattle", "bull", "calf", "calves", "ox", "bovine"],
    "squirrel": ["squirrel", "squirrels"],
    "elephant": ["elephant", "elephants"]
}

# Build a reverse lookup: synonym -> canonical class name
SYNONYM_TO_CLASS = {}
for animal_class, synonyms in ANIMAL_SYNONYMS.items():
    for synonym in synonyms:
        SYNONYM_TO_CLASS[synonym] = animal_class

# NER model settings
NER_MODEL_NAME = "bert-base-uncased"
NER_MAX_LENGTH = 128
NER_LABELS = ["O", "B-ANIMAL", "I-ANIMAL"]
NER_LABEL2ID = {label: i for i, label in enumerate(NER_LABELS)}
NER_ID2LABEL = {i: label for i, label in enumerate(NER_LABELS)}

# Image classification settings
IMAGE_MODEL_NAME = "efficientnet_b0"
IMAGE_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Training defaults
BATCH_SIZE = 32
NUM_EPOCHS_NER = 3
NUM_EPOCHS_IMAGE = 10
LEARNING_RATE_NER = 2e-5
LEARNING_RATE_IMAGE = 1e-3

# Device
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
