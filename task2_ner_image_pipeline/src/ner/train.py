"""Parametrized training script for the NER (animal entity extraction) model.

Fine-tunes a BERT-based model for token classification on synthetic
animal NER data using BIO tagging.

Usage:
    python -m src.ner.train \
        --output_dir models/ner \
        --epochs 3 \
        --batch_size 16 \
        --learning_rate 2e-5
"""

import argparse
import os

import torch
from torch.utils.data import DataLoader, random_split
from torch.optim import AdamW
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    get_linear_schedule_with_warmup
)
from tqdm import tqdm

from .dataset import generate_ner_training_data, save_ner_dataset, NERDataset
from ..config import (
    NER_MODEL_NAME, NER_LABELS, NER_LABEL2ID, NER_ID2LABEL,
    NER_MAX_LENGTH, NUM_EPOCHS_NER, BATCH_SIZE, LEARNING_RATE_NER, DEVICE
)


def compute_metrics(preds, labels):
    """Compute precision, recall, and F1 for NER predictions (ignoring -100 labels)."""
    true_positives = 0
    false_positives = 0
    false_negatives = 0

    for pred_seq, label_seq in zip(preds, labels):
        for p, l in zip(pred_seq, label_seq):
            if l == -100:
                continue
            if l != 0 and p == l:   # True positive (non-O label correctly predicted)
                true_positives += 1
            elif p != 0 and l == 0:  # False positive
                false_positives += 1
            elif l != 0 and p != l:  # False negative (or wrong entity label)
                false_negatives += 1

    precision = true_positives / (true_positives + false_positives + 1e-8)
    recall = true_positives / (true_positives + false_negatives + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)

    return {"precision": precision, "recall": recall, "f1": f1}


def train_ner(args):
    """Main NER training function."""
    print(f"Device: {args.device}")
    print(f"Model: {args.model_name}")

    # Generate or load training data
    data_path = os.path.join(args.output_dir, "training_data.json")
    os.makedirs(args.output_dir, exist_ok=True)

    print("Generating synthetic NER training data...")
    data = generate_ner_training_data(num_samples=args.num_samples)
    save_ner_dataset(data, data_path)
    print(f"Generated {len(data)} samples, saved to {data_path}")

    # Initialize tokenizer and dataset
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    full_dataset = NERDataset(data, tokenizer, max_length=args.max_length)

    # Train/validation split (80/20)
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size)

    print(f"Train samples: {train_size}, Validation samples: {val_size}")

    # Initialize model
    model = AutoModelForTokenClassification.from_pretrained(
        args.model_name,
        num_labels=len(NER_LABELS),
        id2label=NER_ID2LABEL,
        label2id=NER_LABEL2ID
    )
    model.to(args.device)

    # Optimizer and scheduler
    optimizer = AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps
    )

    # Training loop
    best_f1 = 0.0
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0

        for batch in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{args.epochs}"):
            input_ids = batch["input_ids"].to(args.device)
            attention_mask = batch["attention_mask"].to(args.device)
            labels = batch["labels"].to(args.device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
            loss = outputs.loss
            total_loss += loss.item()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        avg_loss = total_loss / len(train_loader)

        # Validation
        model.eval()
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(args.device)
                attention_mask = batch["attention_mask"].to(args.device)
                labels = batch["labels"].to(args.device)

                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                preds = torch.argmax(outputs.logits, dim=-1)

                all_preds.extend(preds.cpu().numpy().tolist())
                all_labels.extend(labels.cpu().numpy().tolist())

        metrics = compute_metrics(all_preds, all_labels)
        print(f"Epoch {epoch + 1}: loss={avg_loss:.4f}, "
              f"precision={metrics['precision']:.4f}, "
              f"recall={metrics['recall']:.4f}, "
              f"F1={metrics['f1']:.4f}")

        # Save best model
        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            model.save_pretrained(args.output_dir)
            tokenizer.save_pretrained(args.output_dir)
            print(f"  -> Best model saved (F1={best_f1:.4f})")

    print(f"\nTraining complete. Best F1: {best_f1:.4f}")
    print(f"Model saved to: {args.output_dir}")


def parse_args():
    parser = argparse.ArgumentParser(description="Train NER model for animal extraction")
    parser.add_argument("--model_name", type=str, default=NER_MODEL_NAME,
                        help="Pre-trained model name from HuggingFace")
    parser.add_argument("--output_dir", type=str, default="models/ner",
                        help="Directory to save the trained model")
    parser.add_argument("--num_samples", type=int, default=5000,
                        help="Number of synthetic training samples to generate")
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS_NER,
                        help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE,
                        help="Training batch size")
    parser.add_argument("--learning_rate", type=float, default=LEARNING_RATE_NER,
                        help="Learning rate for AdamW optimizer")
    parser.add_argument("--max_length", type=int, default=NER_MAX_LENGTH,
                        help="Maximum sequence length for tokenization")
    parser.add_argument("--device", type=str, default=DEVICE,
                        help="Device to train on (cuda/cpu)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_ner(args)
