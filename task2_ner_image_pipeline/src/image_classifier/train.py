"""Parametrized training script for the animal image classification model.

Uses transfer learning with EfficientNet-B0 from torchvision, with a
two-phase training strategy: frozen backbone, then full fine-tuning.

Usage:
    python -m src.image_classifier.train \
        --data_dir data/animals \
        --output_dir models/image_classifier \
        --epochs 10 \
        --batch_size 32
"""

import argparse
import json
import os

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torchvision import models
from tqdm import tqdm

from .dataset import get_dataloaders
from ..config import (
    ANIMAL_CLASSES, NUM_EPOCHS_IMAGE, BATCH_SIZE,
    LEARNING_RATE_IMAGE, DEVICE
)


def build_model(num_classes: int, pretrained: bool = True) -> nn.Module:
    """Build an EfficientNet-B0 model with a custom classification head.

    Args:
        num_classes: Number of output classes.
        pretrained: Whether to use ImageNet pre-trained weights.

    Returns:
        Modified EfficientNet-B0 model.
    """
    weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = models.efficientnet_b0(weights=weights)

    # Replace the classifier head
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.2),
        nn.Linear(in_features, num_classes)
    )
    return model


def freeze_backbone(model: nn.Module) -> None:
    """Freeze all layers except the classifier head."""
    for param in model.features.parameters():
        param.requires_grad = False


def unfreeze_backbone(model: nn.Module) -> None:
    """Unfreeze all layers for full fine-tuning."""
    for param in model.features.parameters():
        param.requires_grad = True


def train_one_epoch(model, loader, criterion, optimizer, device):
    """Train for one epoch, return average loss and accuracy."""
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for images, labels in tqdm(loader, desc="Training", leave=False):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


def evaluate(model, loader, criterion, device):
    """Evaluate model, return average loss and accuracy."""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in tqdm(loader, desc="Evaluating", leave=False):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total += labels.size(0)

    return total_loss / total, correct / total


def train_image_classifier(args):
    """Main training function for the animal image classifier."""
    print(f"Device: {args.device}")
    os.makedirs(args.output_dir, exist_ok=True)

    # Load data
    print(f"Loading dataset from {args.data_dir}...")
    train_loader, val_loader, test_loader, class_to_idx = get_dataloaders(
        args.data_dir, batch_size=args.batch_size
    )
    num_classes = len(class_to_idx)
    print(f"Classes ({num_classes}): {list(class_to_idx.keys())}")
    print(f"Train batches: {len(train_loader)}, "
          f"Val batches: {len(val_loader)}, "
          f"Test batches: {len(test_loader)}")

    # Save class mapping
    mapping_path = os.path.join(args.output_dir, "class_to_idx.json")
    with open(mapping_path, 'w') as f:
        json.dump(class_to_idx, f, indent=2)

    # Build model
    model = build_model(num_classes, pretrained=True)
    model.to(args.device)
    criterion = nn.CrossEntropyLoss()

    # Phase 1: Frozen backbone
    freeze_epochs = args.epochs // 2
    finetune_epochs = args.epochs - freeze_epochs

    print(f"\n--- Phase 1: Frozen backbone ({freeze_epochs} epochs) ---")
    freeze_backbone(model)
    optimizer = Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.learning_rate
    )
    scheduler = ReduceLROnPlateau(optimizer, mode='max', patience=2, factor=0.5)

    best_val_acc = 0.0

    for epoch in range(freeze_epochs):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, args.device
        )
        val_loss, val_acc = evaluate(model, val_loader, criterion, args.device)
        scheduler.step(val_acc)

        print(f"Epoch {epoch + 1}/{args.epochs}: "
              f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f}, "
              f"val_loss={val_loss:.4f}, val_acc={val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(),
                       os.path.join(args.output_dir, "best_model.pth"))
            print(f"  -> Best model saved (val_acc={best_val_acc:.4f})")

    # Phase 2: Full fine-tuning with lower learning rate
    print(f"\n--- Phase 2: Full fine-tuning ({finetune_epochs} epochs) ---")
    unfreeze_backbone(model)
    optimizer = Adam(model.parameters(), lr=args.learning_rate * 0.1)
    scheduler = ReduceLROnPlateau(optimizer, mode='max', patience=2, factor=0.5)

    for epoch in range(finetune_epochs):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, args.device
        )
        val_loss, val_acc = evaluate(model, val_loader, criterion, args.device)
        scheduler.step(val_acc)

        global_epoch = freeze_epochs + epoch + 1
        print(f"Epoch {global_epoch}/{args.epochs}: "
              f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f}, "
              f"val_loss={val_loss:.4f}, val_acc={val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(),
                       os.path.join(args.output_dir, "best_model.pth"))
            print(f"  -> Best model saved (val_acc={best_val_acc:.4f})")

    # Final evaluation on test set
    model.load_state_dict(
        torch.load(os.path.join(args.output_dir, "best_model.pth"),
                    map_location=args.device, weights_only=True)
    )
    test_loss, test_acc = evaluate(model, test_loader, criterion, args.device)
    print(f"\nTest set: loss={test_loss:.4f}, accuracy={test_acc:.4f}")
    print(f"Best validation accuracy: {best_val_acc:.4f}")
    print(f"Model saved to: {args.output_dir}")


def parse_args():
    parser = argparse.ArgumentParser(description="Train animal image classifier")
    parser.add_argument("--data_dir", type=str, default="data/animals",
                        help="Root directory of the animal image dataset")
    parser.add_argument("--output_dir", type=str, default="models/image_classifier",
                        help="Directory to save the trained model")
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS_IMAGE,
                        help="Total number of training epochs")
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE,
                        help="Training batch size")
    parser.add_argument("--learning_rate", type=float, default=LEARNING_RATE_IMAGE,
                        help="Initial learning rate")
    parser.add_argument("--device", type=str, default=DEVICE,
                        help="Device to train on (cuda/cpu)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_image_classifier(args)
