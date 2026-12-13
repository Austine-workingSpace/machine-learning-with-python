# Machine Learning with Python

This repository contains five independent introductory machine-learning and Python projects. Each project has its own folder and `main.py` entry point. This root README is the central guide: project names link to their folders, and the instructions below describe their purpose, data requirements, and commands.

## Project index

| Project | Summary | Folder and entry point |
| --- | --- | --- |
| Health Costs Calculator | Predict insurance expenses with a TensorFlow regression model. | [Project folder](./linear-regression-health-costs/) · [main.py](./linear-regression-health-costs/main.py) |
| Book Recommendation Engine | Find similar books using ratings and cosine nearest neighbors. | [Project folder](./book-recommendation-knn/) · [main.py](./book-recommendation-knn/main.py) |
| Cat and Dog Image Classifier | Train a CNN to identify cat and dog images. | [Project folder](./cat-dog-image-classifier/) · [main.py](./cat-dog-image-classifier/main.py) |
| SMS Text Classifier | Classify SMS messages as ham or spam with a bidirectional LSTM. | [Project folder](./sms-text-classifier/) · [main.py](./sms-text-classifier/main.py) |
| Rock Paper Scissors | Predict opponent moves from observed patterns and transitions. | [Project folder](./rock-paper-scissors/) · [main.py](./rock-paper-scissors/main.py) |

## Setup

Python 3.9 or newer is recommended. From the repository root, create and activate a virtual environment, then install the shared dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`. TensorFlow is needed for the health-costs, cat-and-dog, and SMS projects; CPU-only TensorFlow is sufficient. The book recommender and RPS program do not require TensorFlow.

## Projects and usage

Run commands from the repository root. Dataset files are not included; provide your own files in the required formats.

### 1. Health Costs Calculator

Trains a feed-forward TensorFlow regression model to estimate health insurance expenses from numeric and categorical input features. The program splits the data into training and test sets, one-hot encodes categories, normalizes inputs, reports test error, and saves the trained model.

The CSV must include an `expenses` target column. For example, using a compatible insurance dataset:

```bash
python linear-regression-health-costs/main.py --data insurance.csv
```

Optional arguments include `--epochs` (default: `150`) and `--model-output` (default: `health_cost_model.keras`).

### 2. Book Recommendation Engine

Uses user ratings to construct a sparse book-by-user matrix and find similar titles by cosine distance. The default filtering keeps users with at least 200 ratings and books with at least 100 ratings.

Expected input columns:

- `books.csv`: `isbn`, `title`
- `ratings.csv`: `user`, `isbn`, `rating`

Example:

```bash
python book-recommendation-knn/main.py \
  --books books.csv \
  --ratings ratings.csv \
  --book "Where the Heart Is (Oprah's Book Club (Paperback))"
```

Use `--count` to select the requested number of recommendations.

### 3. Cat and Dog Image Classifier

Trains a convolutional neural network on labeled image directories. Training and validation directories must each contain one subdirectory per class, with images inside:

```text
data/
  train/
    cats/
    dogs/
  validation/
    cats/
    dogs/
  test/
    images/
```

The optional test directory contains images for prediction; its contents are loaded without labels. Example:

```bash
python cat-dog-image-classifier/main.py \
  --train-dir data/train \
  --validation-dir data/validation \
  --test-dir data/test \
  --epochs 20
```

The model is saved to `cat_dog_model.keras` by default. Image dimensions, batch size, and output path can be changed with `--height`, `--width`, `--batch-size`, and `--output`.

### 4. SMS Text Classifier

Uses a text-vectorization layer and a bidirectional LSTM to classify messages as `ham` (normal) or `spam`. Training and test CSV/TSV files must each contain `label` and `message` columns. Labels must be `ham` or `spam`.

```csv
label,message
ham,Are we still meeting this afternoon?
spam,Congratulations! Claim your prize now
```

Example training and prediction command:

```bash
python sms-text-classifier/main.py \
  --train-data train.csv \
  --test-data test.csv \
  --epochs 6 \
  --predict "Claim your free reward now"
```

The model is saved to `sms_model.keras` by default.

### 5. Rock Paper Scissors

Provides a stateful `player()` strategy that learns from an opponent's move history, predicts likely moves using repeated two-move transitions, and counters its prediction. The entry point runs a small random-opponent demonstration:

```bash
python rock-paper-scissors/main.py --rounds 100
```

## Repository notes

- Each project is self-contained in its linked folder and uses `main.py` as its entry point.
- Keep datasets and generated model files out of source control; the repository `.gitignore` excludes common data and model artifacts.
- Dependencies are listed in the root [requirements.txt](./requirements.txt).
