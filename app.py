import os
import uuid
import zipfile
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from flask import Flask, render_template, request, redirect, url_for, flash

try:
    import tensorflow as tf
except Exception:
    tf = None

app = Flask(__name__)
app.secret_key = "ganti-secret-key-ini"

MODEL_PATH = os.path.join("models", "fashion_mnist_cnn.keras")
DATA_ZIP = os.path.join("data", "fashion-mnist_test.csv.zip")
UPLOAD_FOLDER = os.path.join("static", "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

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

model = None
if tf is not None and os.path.exists(MODEL_PATH):
    model = tf.keras.models.load_model(MODEL_PATH)


def preprocess_image(image_path):
    img = Image.open(image_path).convert("L")
    img = ImageOps.invert(img)
    img = img.resize((28, 28))
    arr = np.array(img).astype("float32") / 255.0
    arr = arr.reshape(1, 28, 28, 1)
    return arr


def predict_array(arr):
    if model is None:
        return None
    preds = model.predict(arr, verbose=0)[0]
    label_index = int(np.argmax(preds))
    confidence = float(preds[label_index]) * 100
    top3_idx = preds.argsort()[-3:][::-1]
    top3 = [(CLASS_NAMES[int(i)], float(preds[int(i)]) * 100) for i in top3_idx]
    return {
        "label": CLASS_NAMES[label_index],
        "confidence": confidence,
        "top3": top3,
    }


def load_sample_from_csv(row_index=0):
    if not os.path.exists(DATA_ZIP):
        return None
    with zipfile.ZipFile(DATA_ZIP, "r") as z:
        csv_names = [name for name in z.namelist() if name.endswith(".csv")]
        if not csv_names:
            return None
        with z.open(csv_names[0]) as f:
            df = pd.read_csv(f)
    row_index = max(0, min(row_index, len(df) - 1))
    label = int(df.iloc[row_index]["label"])
    pixels = df.iloc[row_index].drop(labels=["label"]).values.astype("uint8")
    img_arr = pixels.reshape(28, 28)
    filename = f"sample_{row_index}_{uuid.uuid4().hex[:8]}.png"
    path = os.path.join(UPLOAD_FOLDER, filename)
    Image.fromarray(img_arr).resize((280, 280)).save(path)
    pred_arr = (img_arr.astype("float32") / 255.0).reshape(1, 28, 28, 1)
    return {
        "image_url": url_for("static", filename=f"uploads/{filename}"),
        "actual_label": CLASS_NAMES[label],
        "prediction": predict_array(pred_arr),
        "row_index": row_index,
    }


@app.route("/")
def index():
    return render_template("index.html", model_ready=model is not None)


@app.route("/predict", methods=["GET", "POST"])
def predict():
    result = None
    image_url = None

    if request.method == "POST":
        if "image" not in request.files:
            flash("File gambar belum dipilih.")
            return redirect(request.url)

        file = request.files["image"]
        if file.filename == "":
            flash("File gambar belum dipilih.")
            return redirect(request.url)

        ext = os.path.splitext(file.filename)[1].lower()
        if ext not in [".png", ".jpg", ".jpeg"]:
            flash("Format file harus PNG, JPG, atau JPEG.")
            return redirect(request.url)

        filename = f"upload_{uuid.uuid4().hex}{ext}"
        path = os.path.join(UPLOAD_FOLDER, filename)
        file.save(path)
        image_url = url_for("static", filename=f"uploads/{filename}")
        arr = preprocess_image(path)
        result = predict_array(arr)

    return render_template(
        "predict.html",
        model_ready=model is not None,
        result=result,
        image_url=image_url,
    )


@app.route("/sample", methods=["GET", "POST"])
def sample():
    row_index = 0
    if request.method == "POST":
        try:
            row_index = int(request.form.get("row_index", 0))
        except ValueError:
            row_index = 0
    sample_data = load_sample_from_csv(row_index)
    return render_template(
        "sample.html",
        model_ready=model is not None,
        sample=sample_data,
    )


if __name__ == "__main__":
    app.run(debug=True)
