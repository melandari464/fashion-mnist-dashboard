# Fashion-MNIST Deep Learning Web

Project ini adalah web Flask untuk klasifikasi gambar pakaian dari dataset Fashion-MNIST CSV.

## Fitur

- Training model CNN dari file CSV.
- Prediksi gambar upload PNG/JPG/JPEG.
- Prediksi sample langsung dari baris CSV.
- Tampilan web sederhana dan responsif.

## Struktur Dataset

File dataset berada di:

```text
data/fashion-mnist_test.csv.zip
```

CSV memiliki kolom:

```text
label, pixel1, pixel2, ..., pixel784
```

Setiap data adalah gambar 28 x 28 piksel.

## Kelas Label

| Label | Kategori |
|---|---|
| 0 | T-shirt/top |
| 1 | Trouser |
| 2 | Pullover |
| 3 | Dress |
| 4 | Coat |
| 5 | Sandal |
| 6 | Shirt |
| 7 | Sneaker |
| 8 | Bag |
| 9 | Ankle boot |

## Cara Menjalankan di VS Code

### 1. Buka folder project

Buka folder `fashion_mnist_web` di VS Code.

### 2. Buat virtual environment

Windows:

```bash
python -m venv venv
venv\Scripts\activate
```

Mac/Linux:

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install library

```bash
pip install -r requirements.txt
```

Jika TensorFlow gagal terpasang, gunakan versi Python yang kompatibel dengan TensorFlow di komputer kamu. Untuk Windows, Python 3.10 atau 3.11 biasanya lebih aman.

### 4. Training model

```bash
python train_model.py
```

Setelah training selesai, model akan tersimpan di:

```text
models/fashion_mnist_cnn.keras
```

### 5. Jalankan web

```bash
python app.py
```

Buka browser:

```text
http://127.0.0.1:5000
```

## Catatan Penting

File yang kamu upload adalah `fashion-mnist_test.csv`, bukan dataset train penuh. Untuk tugas kuliah tetap bisa dipakai dengan cara membagi data menjadi train dan validasi. Namun untuk hasil model yang lebih kuat, gunakan juga dataset train Fashion-MNIST.

## Alur Sistem

1. User membuka web.
2. User upload gambar atau memilih sample CSV.
3. Gambar diproses menjadi grayscale 28 x 28.
4. Model CNN melakukan prediksi.
5. Web menampilkan kelas pakaian dan confidence.

## Hyperparameter Awal

- Optimizer: Adam
- Loss: Sparse Categorical Crossentropy
- Epoch: 15
- Batch size: 64
- Validation split: 20%
- Dropout: 0.3

