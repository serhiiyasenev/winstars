# Task 2: Named Entity Recognition + Image Classification Pipeline

An ML pipeline that combines NER (extracting animal names from text) and image classification (identifying animals in images) to verify whether a user's text description matches the provided image.

## Pipeline Flow

```
User provides: text + image
         │          │
         ▼          ▼
    ┌─────────┐ ┌──────────────────┐
    │ NER     │ │ Image Classifier │
    │ (BERT)  │ │ (EfficientNet)   │
    └────┬────┘ └────────┬─────────┘
         │               │
    ["cow"]         "cow" (95.2%)
         │               │
         └───────┬───────┘
                 ▼
          Match? → True/False
```

## Setup

```bash
# Requires Python 3.10-3.12
python -m venv venv
source venv/bin/activate        # Linux/Mac
# venv\Scripts\activate         # Windows

pip install -r requirements.txt
```

### Dataset

Download the [Animals-10 dataset](https://www.kaggle.com/datasets/alessiocorrado99/animals10) and extract it into `data/animals/`:

```
data/animals/
├── cane/        (dog)
├── cavallo/     (horse)
├── elefante/    (elephant)
├── farfalla/    (butterfly)
├── gallina/     (chicken)
├── gatto/       (cat)
├── mucca/       (cow)
├── pecora/      (sheep)
├── ragno/       (spider)
└── scoiattolo/  (squirrel)
```

Note: Folder names are in Italian — the code maps them automatically.

## Results

### NER Model Performance

The NER model was trained on 3,000 synthetic sentences (3 epochs, BERT-base-uncased).

| Metric | Score |
|--------|-------|
| Precision | **1.0000** |
| Recall | **1.0000** |
| F1-Score | **1.0000** |

### NER Inference Examples

| Input Text | Extracted Animals |
|------------|-------------------|
| "There is a cow in the picture." | `['cow']` |
| "I can see a beautiful butterfly in this image." | `['butterfly']` |
| "Look at that dog!" | `['dog']` |
| "A horse is standing in the field." | `['horse']` |
| "The picture shows a sunset over the mountains." | `(none)` |
| "I spotted an elephant near the river." | `['elephant']` |
| "Is that a cat or a dog?" | `['cat', 'dog']` |
| "The chickens were running around the farm." | `['chickens']` |
| "What a magnificent spider web." | `['spider']` |

### Image Classifier

- **Model**: EfficientNet-B0 (transfer learning from ImageNet)
- **Dataset**: Animals-10 (~26,000 images, 10 classes)
- **Training**: Two-phase — frozen backbone (5 epochs), then full fine-tuning (5 epochs)
- **Expected accuracy**: >90% on validation set

### Pipeline Example

```
Input:  text = "There is a cow in the picture"
        image = cow_photo.jpg

Step 1 — NER:   Extracted animals: ['cow']
Step 2 — Image: Predicted class: 'cow' (confidence: 95.2%)
Step 3 — Match: 'cow' ∈ {'cow'} → True

Output: True
```

## Training

### 1. Train the NER model

```bash
python -m src.ner.train \
    --output_dir models/ner \
    --num_samples 5000 \
    --epochs 3 \
    --batch_size 16 \
    --learning_rate 2e-5
```

This generates synthetic training data with BIO-tagged animal entities and fine-tunes BERT for token classification.

### 2. Train the Image Classifier

```bash
python -m src.image_classifier.train \
    --data_dir data/animals \
    --output_dir models/image_classifier \
    --epochs 10 \
    --batch_size 32 \
    --learning_rate 0.001
```

Uses EfficientNet-B0 with two-phase transfer learning (frozen backbone, then full fine-tuning).

## Inference

### Run individual models

```bash
# NER: extract animal names from text
python -m src.ner.inference \
    --model_path models/ner \
    --text "I see a beautiful horse in the meadow"

# Image classifier: identify animal in image
python -m src.image_classifier.inference \
    --model_path models/image_classifier/best_model.pth \
    --image_path path/to/image.jpg
```

### Run the full pipeline

```bash
python -m src.pipeline \
    --text "There is a cow in the picture" \
    --image_path path/to/cow_image.jpg \
    --ner_model_path models/ner \
    --image_model_path models/image_classifier/best_model.pth
```

Output:
```
Text: "There is a cow in the picture"
Extracted animals: ['cow']
Image classified as: 'cow' (confidence: 95.20%)
Normalized text animals: {'cow'}
Result: True
```

## Components

| Component | Description |
|-----------|-------------|
| `src/config.py` | Central configuration (animal classes, synonyms, hyperparameters) |
| `src/ner/dataset.py` | Synthetic NER data generation with BIO tagging |
| `src/ner/train.py` | Parametrized BERT fine-tuning for NER |
| `src/ner/inference.py` | Animal name extraction from text |
| `src/image_classifier/dataset.py` | AnimalDataset with augmentation pipeline |
| `src/image_classifier/train.py` | EfficientNet-B0 transfer learning |
| `src/image_classifier/inference.py` | Image classification inference |
| `src/pipeline.py` | Full pipeline combining NER + image classification |
| `notebooks/eda_animals.ipynb` | Exploratory data analysis of Animals-10 |

## Design Decisions

- **NER training data**: Generated synthetically from 50+ sentence templates with BIO annotation. This is practical because no standard animal NER dataset exists, and the domain is narrow (10 animal classes).
- **NER model**: BERT-base-uncased fine-tuned for token classification. Handles subword tokenization alignment carefully.
- **Image model**: EfficientNet-B0 — best accuracy/parameter ratio for transfer learning. Two-phase training (frozen, then unfrozen backbone).
- **Synonym handling**: The pipeline includes a synonym dictionary to match variations (e.g., "puppy" → "dog", "cattle" → "cow").

## Project Structure

```
task2_ner_image_pipeline/
├── README.md
├── requirements.txt
├── data/
│   ├── ner/                      # Generated NER training data
│   └── animals/                  # Animals-10 dataset (download separately)
├── src/
│   ├── __init__.py
│   ├── config.py                 # Central configuration
│   ├── ner/
│   │   ├── __init__.py
│   │   ├── dataset.py            # NER data generation and Dataset
│   │   ├── train.py              # NER training script
│   │   └── inference.py          # NER inference script
│   ├── image_classifier/
│   │   ├── __init__.py
│   │   ├── dataset.py            # Image dataset and dataloaders
│   │   ├── train.py              # Image classifier training
│   │   └── inference.py          # Image classifier inference
│   └── pipeline.py               # Full pipeline
├── models/                       # Saved models (gitignored)
└── notebooks/
    └── eda_animals.ipynb         # Exploratory data analysis
```
