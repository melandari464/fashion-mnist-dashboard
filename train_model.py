import os
import zipfile
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras import layers, models

DATA_ZIP = os.path.join("data", "fashion-mnist_test.csv.zip")
DATA_CSV = os.path.join("data", "fashion-mnist_test.csv")
MODEL_PATH = os.path.join("models", "fashion_mnist_cnn.keras")

CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]


def load_dataset():
    if os.path.exists(DATA_ZIP):
        with zipfile.ZipFile(DATA_ZIP, "r") as z:
            csv_names = [name for name in z.namelist() if name.endswith(".csv")]
            if not csv_names:
                raise FileNotFoundError("Tidak ada file .csv di dalam ZIP.")
            with z.open(csv_names[0]) as f:
                df = pd.read_csv(f)
    elif os.path.exists(DATA_CSV):
        df = pd.read_csv(DATA_CSV)
    else:
        raise FileNotFoundError("Dataset tidak ditemukan. Letakkan fashion-mnist_test.csv.zip di folder data/.")

    y = df["label"].values.astype("int64")
    X = df.drop(columns=["label"]).values.astype("float32") / 255.0
    X = X.reshape(-1, 28, 28, 1)
    return X, y


def build_model():
    model = models.Sequential([
        layers.Input(shape=(28, 28, 1)),
        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(10, activation="softmax"),
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main():
    os.makedirs("models", exist_ok=True)
    X, y = load_dataset()

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    model = build_model()
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=3,
            restore_best_weights=True,
        )
    ]

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=15,
        batch_size=64,
        callbacks=callbacks,
    )

    loss, acc = model.evaluate(X_val, y_val, verbose=0)
    print(f"\nAkurasi validasi: {acc * 100:.2f}%")
    model.save(MODEL_PATH)
    print(f"Model disimpan ke: {MODEL_PATH}")


if __name__ == "__main__":
    main()
