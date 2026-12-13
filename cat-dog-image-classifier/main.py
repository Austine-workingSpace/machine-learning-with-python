"""Train and run a TensorFlow CNN that classifies cat and dog images."""

import argparse
from pathlib import Path
from typing import Optional

import tensorflow as tf


def build_model(height: int, width: int) -> tf.keras.Model:
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(height, width, 3)),
        tf.keras.layers.Conv2D(32, (3, 3), activation="relu"),
        tf.keras.layers.MaxPooling2D(2, 2),
        tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
        tf.keras.layers.MaxPooling2D(2, 2),
        tf.keras.layers.Conv2D(128, (3, 3), activation="relu"),
        tf.keras.layers.MaxPooling2D(2, 2),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(512, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train(
    train_dir: Path,
    validation_dir: Path,
    test_dir: Optional[Path],
    output: Path,
    epochs: int,
    batch_size: int,
    height: int,
    width: int,
) -> None:
    for directory in (train_dir, validation_dir):
        if not directory.is_dir():
            raise FileNotFoundError(f"Image directory not found: {directory}")

    train_generator = tf.keras.preprocessing.image.ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=40,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode="nearest",
    )
    validation_generator = tf.keras.preprocessing.image.ImageDataGenerator(
        rescale=1.0 / 255
    )
    train_data = train_generator.flow_from_directory(
        train_dir,
        target_size=(height, width),
        batch_size=batch_size,
        class_mode="binary",
    )
    validation_data = validation_generator.flow_from_directory(
        validation_dir,
        target_size=(height, width),
        batch_size=batch_size,
        class_mode="binary",
    )

    model = build_model(height, width)
    model.fit(
        train_data,
        epochs=epochs,
        validation_data=validation_data,
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    model.save(output)
    print(f"Model saved to {output}")

    if test_dir:
        if not test_dir.is_dir():
            raise FileNotFoundError(f"Test image directory not found: {test_dir}")
        test_generator = tf.keras.preprocessing.image.ImageDataGenerator(
            rescale=1.0 / 255
        )
        test_data = test_generator.flow_from_directory(
            test_dir,
            target_size=(height, width),
            batch_size=batch_size,
            class_mode=None,
            shuffle=False,
        )
        probabilities = model.predict(test_data, verbose=0).reshape(-1)
        for filename, probability in zip(test_data.filenames, probabilities):
            label = "dog" if probability >= 0.5 else "cat"
            print(f"{filename}: {label} ({probability:.3f})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--validation-dir", type=Path, required=True)
    parser.add_argument("--test-dir", type=Path)
    parser.add_argument("--output", type=Path, default=Path("cat_dog_model.keras"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--height", type=int, default=150)
    parser.add_argument("--width", type=int, default=150)
    parser_args = parser.parse_args()
    train(
        parser_args.train_dir,
        parser_args.validation_dir,
        parser_args.test_dir,
        parser_args.output,
        parser_args.epochs,
        parser_args.batch_size,
        parser_args.height,
        parser_args.width,
    )


if __name__ == "__main__":
    main()
