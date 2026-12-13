"""Train a bidirectional LSTM to classify SMS messages as spam or ham."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers


def load_messages(path: Path, source_name: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{source_name} data not found: {path}")
    separator = "\t" if path.suffix.lower() in {".tsv", ".txt"} else ","
    frame = pd.read_csv(path, sep=separator)
    if not {"label", "message"}.issubset(frame.columns):
        raise ValueError(
            f"{source_name} CSV must contain 'label' and 'message' columns."
        )
    frame = frame.dropna(subset=["label", "message"]).copy()
    frame["label"] = frame["label"].astype(str).str.lower()
    if not set(frame["label"]).issubset({"ham", "spam"}):
        raise ValueError("Labels must be 'ham' or 'spam'.")
    return frame


def train(
    train_path: Path,
    test_path: Path,
    epochs: int,
    model_output: Path,
    max_tokens: int,
    sequence_length: int,
) -> tf.keras.Model:
    train_df = load_messages(train_path, "Training")
    test_df = load_messages(test_path, "Test")

    train_labels = (train_df["label"] == "spam").astype("float32").to_numpy()
    test_labels = (test_df["label"] == "spam").astype("float32").to_numpy()
    train_messages = train_df["message"].astype(str).to_numpy()
    test_messages = test_df["message"].astype(str).to_numpy()

    vectorizer = layers.TextVectorization(
        max_tokens=max_tokens,
        output_mode="int",
        output_sequence_length=sequence_length,
    )
    vectorizer.adapt(train_messages)

    model = tf.keras.Sequential([
        vectorizer,
        layers.Embedding(input_dim=max_tokens, output_dim=64, mask_zero=True),
        layers.Bidirectional(layers.LSTM(32)),
        layers.Dropout(0.5),
        layers.Dense(32, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(
        train_messages,
        train_labels,
        validation_data=(test_messages, test_labels),
        epochs=epochs,
        batch_size=64,
        verbose=1,
    )

    model_output.parent.mkdir(parents=True, exist_ok=True)
    model.save(model_output)
    print(f"Model saved to {model_output}")
    return model


def predict_message(model: tf.keras.Model, text: str) -> list:
    probability = float(
        model.predict(np.array([str(text)]), verbose=0)[0][0]
    )
    label = "spam" if probability >= 0.5 else "ham"
    return [probability, label]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-data", type=Path, required=True)
    parser.add_argument("--test-data", type=Path, required=True)
    parser.add_argument("--model-output", type=Path, default=Path("sms_model.keras"))
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--max-tokens", type=int, default=10000)
    parser.add_argument("--sequence-length", type=int, default=120)
    parser.add_argument("--predict")
    args = parser.parse_args()

    model = train(
        args.train_data,
        args.test_data,
        args.epochs,
        args.model_output,
        args.max_tokens,
        args.sequence_length,
    )
    if args.predict:
        print(predict_message(model, args.predict))


if __name__ == "__main__":
    main()
