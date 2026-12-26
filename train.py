"""Train the MLP on MNIST and save it."""
import json

import tensorflow as tf
from tensorflow import keras

from data import load_mnist


# Small random changes, so the network sees digits drawn in many ways
augment = keras.Sequential([
    keras.layers.RandomRotation(0.04, fill_mode="constant"),
    keras.layers.RandomTranslation(0.08, 0.08, fill_mode="constant"),
    keras.layers.RandomZoom(0.1, fill_mode="constant"),
])


def distort(x, y):
    images = augment(tf.reshape(x, (-1, 28, 28, 1)), training=True)
    return tf.reshape(images, (-1, 784)), y


def build_model():
    model = keras.Sequential([
        keras.layers.Input(shape=(784,)),
        keras.layers.Dense(128, activation="relu"),
        keras.layers.Dense(64, activation="relu"),
        keras.layers.Dense(10, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


if __name__ == "__main__":
    keras.utils.set_random_seed(42)
    (x_train, y_train), _ = load_mnist()
    model = build_model()
    # last 10% of the training images are kept for validation (never distorted)
    n = int(len(x_train) * 0.9)
    train = (tf.data.Dataset.from_tensor_slices((x_train[:n], y_train[:n]))
             .shuffle(n).batch(128).map(distort).prefetch(tf.data.AUTOTUNE))
    stop = keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True)
    slow = keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=3)
    history = model.fit(train, validation_data=(x_train[n:], y_train[n:]),
                        epochs=60, callbacks=[stop, slow], verbose=2)
    model.save("models/digit_model.keras")
    with open("reports/history.json", "w") as f:
        json.dump({k: [float(v) for v in vals] for k, vals in history.history.items()}, f)
    print("Saved models/digit_model.keras")
