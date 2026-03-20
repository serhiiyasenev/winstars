"""Dataset and data loading utilities for animal image classification.

Handles the Animals-10 dataset from Kaggle, including the Italian-to-English
folder name mapping, data augmentation, and train/val/test splitting.
"""

import os
from pathlib import Path
from typing import Tuple, Dict

from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms

from ..config import (
    ANIMALS10_FOLDER_MAP, ANIMAL_CLASSES,
    IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD, BATCH_SIZE
)


def get_train_transforms() -> transforms.Compose:
    """Data augmentation transforms for training."""
    return transforms.Compose([
        transforms.RandomResizedCrop(IMAGE_SIZE),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])


def get_val_transforms() -> transforms.Compose:
    """Deterministic transforms for validation and testing."""
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])


class AnimalDataset(Dataset):
    """PyTorch Dataset for the Animals-10 image classification dataset.

    Loads images from the folder structure, mapping Italian folder names
    to English class names.

    Args:
        data_dir: Root directory containing animal class subfolders.
        transform: Image transforms to apply.
        class_to_idx: Optional pre-defined class-to-index mapping.
    """

    def __init__(self, data_dir: str, transform: transforms.Compose = None,
                 class_to_idx: Dict[str, int] = None):
        self.data_dir = Path(data_dir)
        self.transform = transform or get_val_transforms()

        # Build class mapping
        if class_to_idx is not None:
            self.class_to_idx = class_to_idx
        else:
            self.class_to_idx = {name: i for i, name in enumerate(sorted(ANIMAL_CLASSES))}

        self.idx_to_class = {v: k for k, v in self.class_to_idx.items()}

        # Collect all image paths and labels
        self.samples = []
        self._load_samples()

    def _load_samples(self):
        """Scan the data directory and collect (image_path, label) pairs."""
        for folder_name in os.listdir(self.data_dir):
            folder_path = self.data_dir / folder_name
            if not folder_path.is_dir():
                continue

            # Map Italian folder name to English, or use as-is if already English
            english_name = ANIMALS10_FOLDER_MAP.get(folder_name.lower(), folder_name.lower())
            if english_name not in self.class_to_idx:
                continue

            label = self.class_to_idx[english_name]
            for img_file in folder_path.iterdir():
                if img_file.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.gif'}:
                    self.samples.append((str(img_file), label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception:
            # If image is corrupt, return a blank image
            image = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), (0, 0, 0))

        if self.transform:
            image = self.transform(image)

        return image, label


def get_dataloaders(
    data_dir: str,
    batch_size: int = BATCH_SIZE,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    num_workers: int = 0,
    seed: int = 42
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[str, int]]:
    """Create train, validation, and test dataloaders from the Animals-10 dataset.

    Args:
        data_dir: Root directory of the dataset.
        batch_size: Batch size for all loaders.
        train_ratio: Fraction of data for training.
        val_ratio: Fraction of data for validation (rest goes to test).
        num_workers: Number of data loading workers.
        seed: Random seed for reproducible splitting.

    Returns:
        Tuple of (train_loader, val_loader, test_loader, class_to_idx).
    """
    # Create full dataset with training transforms (we'll override for val/test)
    full_dataset = AnimalDataset(data_dir, transform=get_train_transforms())
    class_to_idx = full_dataset.class_to_idx

    # Split into train/val/test
    total = len(full_dataset)
    train_size = int(total * train_ratio)
    val_size = int(total * val_ratio)
    test_size = total - train_size - val_size

    generator = torch.Generator().manual_seed(seed)
    train_dataset, val_dataset, test_dataset = random_split(
        full_dataset, [train_size, val_size, test_size], generator=generator
    )

    # Override transforms for val and test (no augmentation)
    val_transform = get_val_transforms()

    # Create a wrapper to override transforms for validation/test subsets
    class TransformSubset(Dataset):
        def __init__(self, subset, transform):
            self.subset = subset
            self.transform = transform

        def __len__(self):
            return len(self.subset)

        def __getitem__(self, idx):
            img_path, label = self.subset.dataset.samples[self.subset.indices[idx]]
            try:
                image = Image.open(img_path).convert("RGB")
            except Exception:
                image = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), (0, 0, 0))
            image = self.transform(image)
            return image, label

    val_dataset = TransformSubset(val_dataset, val_transform)
    test_dataset = TransformSubset(test_dataset, val_transform)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )

    return train_loader, val_loader, test_loader, class_to_idx
