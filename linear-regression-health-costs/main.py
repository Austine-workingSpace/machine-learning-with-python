"""Train a TensorFlow model that predicts health insurance expenses."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def load_dataset(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}. Provide an insurance-style CSV with an 'expenses' column."
        )
    frame = pd.read_csv(path)
    if "expenses" not in frame.columns:
        raise ValueError("Dataset must contain an 'expenses' target column.")
    if frame.isna().any().any():
        raise ValueError("Dataset contains missing values; clean or fill them before training.")
    return frame


def train(data_path: Path, epochs: int, model_output: Path) -> None:
    df = load_dataset(data_path)
    train_dataset = df.sample(frac=0.8, random_state=42)
    test_dataset = df.drop(train_dataset.index)

    train_labels = train_dataset.pop("expenses")
    test_labels = test_dataset.pop("expenses")
    train_encoded = pd.get_dummies(train_dataset, dtype=float)
    test_encoded = pd.get_dummies(test_dataset, dtype=float)
    test_encoded = test_encoded.reindex(columns=train_encoded.columns, fill_value=0.0)

    x_train = train_encoded.to_numpy(dtype=np.float32)
    x_test = test_encoded.to_numpy(dtype=np.float32)
    y_train = train_labels.to_numpy(dtype=np.float32)
    y_test = test_labels.to_numpy(dtype=np.float32)

    normalizer = layers.Normalization(axis=-1)
    normalizer.adapt(x_train)
    model = keras.Sequential([
        normalizer,
        layers.Dense(128, activation="relu"),
        layers.Dense(64, activation="relu"),
        layers.Dense(32, activation="relu"),
        layers.Dense(1),
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.01),
        loss="mean_absolute_error",
        metrics=["mae", "mse"],
    )
    model.fit(
        x_train, y_train,
        validation_split=0.2,
        epochs=epochs,
        batch_size=32,
        verbose=1,
    )

    loss, mae, mse = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test MAE: {mae:.2f}")
    print(f"Test MSE: {mse:.2f}")
    model_output.parent.mkdir(parents=True, exist_ok=True)
    model.save(model_output)
    print(f"Model saved to {model_output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("insurance.csv"))
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--model-output", type=Path, default=Path("health_cost_model.keras"))
    args = parser.parse_args()
    train(args.data, args.epochs, args.model_output)


if __name__ == "__main__":
    main()
