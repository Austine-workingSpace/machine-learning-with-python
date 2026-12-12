import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# Assume `dataset` (or `raw_dataset`) is already loaded in the notebook.
# If your notebook names it `raw_dataset`, set `df = raw_dataset.copy()`.
df = dataset.copy()

# 1. Split 80% train and 20% test
train_dataset = df.sample(frac=0.8, random_state=42)
test_dataset = df.drop(train_dataset.index)

# 2. Pop off "expenses" into train_labels and test_labels
train_labels = train_dataset.pop('expenses')
test_labels = test_dataset.pop('expenses')

# 3. Convert categorical columns to numbers and align columns
train_encoded = pd.get_dummies(train_dataset, dtype=float)
test_encoded = pd.get_dummies(test_dataset, dtype=float)
test_encoded = test_encoded.reindex(columns=train_encoded.columns, fill_value=0.0)

x_train = train_encoded.to_numpy(dtype=np.float32)
x_test = test_encoded.to_numpy(dtype=np.float32)
y_train = train_labels.to_numpy(dtype=np.float32)
y_test = test_labels.to_numpy(dtype=np.float32)

# 4. Build and compile a regression model
normalizer = layers.Normalization(axis=-1)
normalizer.adapt(x_train)

model = keras.Sequential([
    normalizer,
    layers.Dense(128, activation='relu'),
    layers.Dense(64, activation='relu'),
    layers.Dense(32, activation='relu'),
    layers.Dense(1)
])

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.01),
    loss='mean_absolute_error',
    metrics=['mae', 'mse']
)

# 5. Train the model
history = model.fit(
    x_train,
    y_train,
    validation_split=0.2,
    epochs=150,
    batch_size=32,
    verbose=0
)

# Evaluate on test set
mae, mse = model.evaluate(x_test, y_test, verbose=2)
print(f"Testing set Mean Abs Error: {mae:5.2f} expenses")