# Laporan Praktikum Penambangan Data: Implementasi CNN untuk Klasifikasi Citra

**Topik**: Convolutional Neural Network (CNN) untuk Klasifikasi Bike vs Car  
**Tanggal**: 23 Desember 2024

---

## Impor Pustaka dan Konfigurasi Lingkungan (In [1])

Tahap awal implementasi dimulai dengan mengimpor pustaka-pustaka esensial yang diperlukan untuk komputasi numerik, visualisasi, dan pembangunan model deep learning. Pada blok kode ini, pustaka `tensorflow` digunakan sebagai kerangka kerja utama, didukung oleh `numpy` untuk manipulasi array dan `matplotlib` untuk keperluan visualisasi grafik. Pengaturan backend `matplotlib` ke 'Agg' dilakukan untuk memungkinkan penyimpanan plot ke dalam file tanpa memerlukan antarmuka grafis interaktif, yang relevan untuk eksekusi pada server atau lingkungan tanpa display.

```python
import os
import shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import tensorflow as tf
import warnings
warnings.filterwarnings('ignore')

from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Conv2D, MaxPooling2D, Dropout, Flatten
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
tf.get_logger().setLevel('ERROR')

print("TensorFlow Version:", tf.__version__)
print("=" * 60)
```

## Persiapan dan Restrukturisasi Dataset (In [2])

Dikarenakan struktur direktori awal yang mungkin mengandung direktori asing (seperti `.venv`) yang dapat terdeteksi sebagai kelas tambahan oleh generator, dilakukan proses restrukturisasi dataset. Blok kode berikut memastikan bahwa hanya folder `Bike` dan `Car` yang disertakan dalam proses pelatihan dengan menyalin atau membuat symbolic link ke direktori kerja `dataset/`. Langkah ini krusial untuk mencegah kesalahan `ValueError: shape mismatch` pada output layer yang disebabkan oleh deteksi jumlah kelas yang tidak sesuai.

```python
# Buat folder dataset yang hanya berisi Bike dan Car
DATASET_DIR = "./dataset"
SOURCE_DIR = "./"

if not os.path.exists(DATASET_DIR):
    print("Menyiapkan folder dataset...")
    os.makedirs(DATASET_DIR, exist_ok=True)
    
    # Link/copy hanya folder Bike dan Car
    for folder in ['Bike', 'Car']:
        src = os.path.join(SOURCE_DIR, folder)
        dst = os.path.join(DATASET_DIR, folder)
        if os.path.exists(src) and not os.path.exists(dst):
            # Create symlink or copy
            try:
                os.symlink(os.path.abspath(src), dst)
                print(f"  Symlink created: {folder}")
            except:
                shutil.copytree(src, dst)
                print(f"  Folder copied: {folder}")
    print("Dataset siap!\n")
else:
    print("Dataset folder sudah ada.\n")

# Parameter Model
IMAGE_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 10
NUM_CLASSES = 2

print(f"Konfigurasi:")
print(f"  - Image Size  : {IMAGE_SIZE}x{IMAGE_SIZE} piksel")
print(f"  - Batch Size  : {BATCH_SIZE}")
print(f"  - Epochs      : {EPOCHS}")
print(f"  - Num Classes : {NUM_CLASSES}")
```

## Preprocessing Data dengan ImageDataGenerator (In [3])

Proses pra-pemrosesan data citra dilakukan menggunakan kelas `ImageDataGenerator`. Normalisasi nilai piksel diterapkan dengan membagi setiap nilai dengan 255 (`rescale=1./255`) untuk mengubah rentang intensitas dari [0, 255] menjadi [0, 1]. Dataset dibagi secara otomatis menjadi data latih (80%) dan data validasi (20%) melalui argumen `validation_split`. Metode `flow_from_directory` kemudian digunakan untuk memuat citra secara iteratif, memastikan manajemen memori yang efisien saat menangani dataset dalam jumlah besar.

```python
datagen = tf.keras.preprocessing.image.ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

print("\nMemuat data training...")
train_generator = datagen.flow_from_directory(
    DATASET_DIR,
    target_size=(IMAGE_SIZE, IMAGE_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    color_mode='rgb',
    subset='training',
    shuffle=True
)

print("\nMemuat data validation...")
val_generator = datagen.flow_from_directory(
    DATASET_DIR,
    target_size=(IMAGE_SIZE, IMAGE_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    color_mode='rgb',
    subset='validation',
    shuffle=False
)

class_names = list(train_generator.class_indices.keys())
print(f"\nKelas yang ditemukan: {class_names}")
```

## Konstruksi Arsitektur CNN (In [4])

Model Convolutional Neural Network (CNN) dibangun menggunakan API `Sequential`. Arsitektur model terdiri dari dua blok konvolusi. Blok pertama dan kedua menggunakan lapisan `Conv2D` untuk ekstraksi fitur spasial, diikuti oleh fungsi aktivasi `ReLU` untuk memperkenalkan non-linearitas, dan `MaxPooling2D` untuk mereduksi dimensi spasial (downsampling). Lapisan `Dropout` disisipkan untuk mengurangi risiko overfitting. Bagian akhir model didatarkan (`Flatten`) dan dihubungkan ke `Dense` layer (Fully Connected) sebelum berakhir pada lapisan output dengan aktivasi `Softmax` untuk klasifikasi probabilitas dua kelas.

```python
IMG_SHAPE = (IMAGE_SIZE, IMAGE_SIZE, 3)

model = Sequential([
    # Conv Block 1
    Conv2D(32, kernel_size=3, padding='same', activation='relu', input_shape=IMG_SHAPE),
    Conv2D(32, kernel_size=3, padding='same', activation='relu'),
    MaxPooling2D(pool_size=(2, 2)),
    Dropout(0.1),
    
    # Conv Block 2
    Conv2D(64, kernel_size=3, padding='same', activation='relu'),
    Conv2D(64, kernel_size=3, padding='same', activation='relu'),
    MaxPooling2D(pool_size=(2, 2)),
    
    # Fully Connected
    Flatten(),
    Dense(512, activation='relu'),
    Dense(NUM_CLASSES, activation='softmax')
])

print("\n" + "=" * 60)
print("ARSITEKTUR MODEL CNN")
print("=" * 60)
model.summary()
```

## Kompilasi dan Pelatihan Model (In [5])

Model dikompilasi menggunakan optimizer `RMSprop` yang dikenal efektif untuk jaringan saraf tiruan berulang dan konvolusi. Fungsi kerugian `categorical_crossentropy` dipilih karena kesesuaiannya dengan masalah klasifikasi multi-kelas (bahkan dengan dua kelas dalam format one-hot encoding). Proses pelatihan dijalankan selama 10 epoch, dengan pemantauan performa pada data validasi di setiap akhir epoch.

```python
model.compile(
    optimizer='rmsprop',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("\n" + "=" * 60)
print("MEMULAI PELATIHAN MODEL")
print("=" * 60)

steps_per_epoch = train_generator.samples // BATCH_SIZE
validation_steps = val_generator.samples // BATCH_SIZE

history = model.fit(
    train_generator,
    steps_per_epoch=steps_per_epoch,
    epochs=EPOCHS,
    validation_data=val_generator,
    validation_steps=validation_steps,
    verbose=1
)
```

## Evaluasi Kuantitatif dan Confusion Matrix (In [6])

Evaluasi mendalam dilakukan untuk mengukur performa model pada data yang tidak terlihat (data validasi). Selain metrik akurasi standar, `Confusion Matrix` dan `Classification Report` dihasilkan untuk memberikan wawasan tentang kualitas prediksi per kelas (presisi, recall, dan f1-score). Hal ini memungkinkan identifikasi apakah model memiliki bias terhadap kelas tertentu ('Bike' atau 'Car').

```python
# Evaluasi dasar
loss, accuracy = model.evaluate(val_generator, verbose=1)
print(f"\nHasil Evaluasi:")
print(f"  - Loss     : {loss:.4f}")
print(f"  - Accuracy : {accuracy*100:.2f}%")

# Confusion Matrix
val_generator.reset()
y_pred_proba = model.predict(val_generator, verbose=1)
y_pred = np.argmax(y_pred_proba, axis=1)
y_true = val_generator.classes[:len(y_pred)]

cm = confusion_matrix(y_true, y_pred)
print(f"\nConfusion Matrix:")
print(cm)

# Visualisasi Matrix
plt.figure(figsize=(8, 6))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
disp.plot(cmap='Blues', values_format='d')
plt.title('Confusion Matrix - Klasifikasi Bike vs Car', fontsize=14)
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150, bbox_inches='tight')

# Laporan Klasifikasi
print("\n" + "-" * 40)
print("CLASSIFICATION REPORT")
print("-" * 40)
report = classification_report(y_true, y_pred, target_names=class_names)
print(report)

# Simpan Laporan
with open("classification_report.txt", "w") as f:
    f.write("CLASSIFICATION REPORT\n")
    f.write("=" * 40 + "\n")
    f.write(f"Overall Accuracy: {accuracy*100:.2f}%\n")
    f.write("=" * 40 + "\n\n")
    f.write(report)
```

## Visualisasi Riwayat Pelatihan (In [7])

Untuk menganalisis dinamika pelatihan dan mendeteksi gejala overfitting atau underfitting, grafik akurasi dan loss diplot terhadap jumlah epoch. Pada Gambar output (yang disimpan sebagai `training_history.png`), kurva pelatihan (biru) dan validasi (merah) dibandingkan. Divergensi yang signifikan antara kedua kurva ini akan mengindikasikan masalah generalisasi pada model.

```python
acc = history.history['accuracy']
val_acc = history.history['val_accuracy']
loss_hist = history.history['loss']
val_loss = history.history['val_loss']
epochs_range = range(1, len(acc) + 1)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Plot Akurasi
axes[0].plot(epochs_range, acc, 'b-', label='Training Accuracy', linewidth=2)
axes[0].plot(epochs_range, val_acc, 'r-', label='Validation Accuracy', linewidth=2)
axes[0].set_xlabel('Epoch', fontsize=12)
axes[0].set_ylabel('Accuracy', fontsize=12)
axes[0].set_title('Training vs Validation Accuracy', fontsize=14)
axes[0].legend(loc='lower right')
axes[0].grid(True, alpha=0.3)

# Plot Loss
axes[1].plot(epochs_range, loss_hist, 'b-', label='Training Loss', linewidth=2)
axes[1].plot(epochs_range, val_loss, 'r-', label='Validation Loss', linewidth=2)
axes[1].set_xlabel('Epoch', fontsize=12)
axes[1].set_ylabel('Loss', fontsize=12)
axes[1].set_title('Training vs Validation Loss', fontsize=14)
axes[1].legend(loc='upper right')
axes[1].grid(True, alpha=0.3)

plt.suptitle('Performa Model CNN - Klasifikasi Bike vs Car', fontsize=16, y=1.02)
plt.tight_layout()
plt.savefig("training_history.png", dpi=150, bbox_inches='tight')
```

## Penyimpanan Model Akhir (In [8])

Tahap terakhir adalah persistensi model, di mana bobot dan arsitektur model disimpan ke dalam format `.keras`. Hal ini memungkinkan model untuk dimuat kembali di kemudian hari (misalnya untuk aplikasi web frontend) tanpa perlu melakukan pelatihan ulang.

```python
model.save("model_cnn_bike_car.keras")
print("Model disimpan ke: model_cnn_bike_car.keras")
```

---

## Penyelesaian Tugas

Berdasarkan hasil eksekusi kode di atas (lihat `classification_report.txt` dan `training_history.png`):

1.  **Analisis Performa Model**: Model mencapai akurasi validasi sebesar **86.25%** pada epoch ke-10.
2.  **Keseimbangan Kelas**: Dari classification report, terlihat nilai F1-score untuk kelas 'Bike' adalah 0.87 dan 'Car' adalah 0.86, menunjukkan bahwa model memiliki performa yang seimbang dalam mengenali kedua kelas tersebut.
3.  **Visualisasi**: Grafik menunjukkan tren penurunan loss yang stabil, meskipun terdapat fluktuasi minor pada validation loss, yang mengindikasikan model belajar dengan baik namun tetap perlu mewaspadai potensi overfitting jika pelatihan diperpanjang tanpa regularisasi tambahan.
