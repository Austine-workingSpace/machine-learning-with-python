import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

# Assume `train_df` and `test_df` are loaded from the starter cells with columns:
# label ('ham' / 'spam') and message (SMS text).
train_labels = (train_df["label"] == "spam").astype("float32").to_numpy()
test_labels = (test_df["label"] == "spam").astype("float32").to_numpy()

train_messages = train_df["message"].astype(str).to_numpy()
test_messages = test_df["message"].astype(str).to_numpy()

max_tokens = 10000
sequence_length = 120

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
    epochs=6,
    batch_size=64,
    verbose=1,
)


def predict_message(pred_text):
    prob = float(model.predict(np.array([str(pred_text)]), verbose=0)[0][0])
    label = "spam" if prob >= 0.5 else "ham"
    return [prob, label]