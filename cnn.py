"""
=============================================================================
CNN untuk Klasifikasi Gambar Motor (Bike) vs Mobil (Car)
=============================================================================
"""

# =============================================================================
# 1. IMPORT LIBRARY
# =============================================================================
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

# =============================================================================
# 2. REORGANISASI DATASET
# =============================================================================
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

# =============================================================================
# 3. KONFIGURASI PARAMETER
# =============================================================================
IMAGE_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 10
NUM_CLASSES = 2

print(f"Konfigurasi:")
print(f"  - Image Size  : {IMAGE_SIZE}x{IMAGE_SIZE} piksel")
print(f"  - Batch Size  : {BATCH_SIZE}")
print(f"  - Epochs      : {EPOCHS}")
print(f"  - Num Classes : {NUM_CLASSES}")
print("=" * 60)

# =============================================================================
# 4. PREPROCESSING DENGAN IMAGEDATAGENERATOR
# =============================================================================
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
print(f"Jumlah data training  : {train_generator.samples}")
print(f"Jumlah data validation: {val_generator.samples}")

# Verifikasi jumlah kelas
if len(class_names) != NUM_CLASSES:
    print(f"\n⚠️ WARNING: Expected {NUM_CLASSES} classes but found {len(class_names)}")
    NUM_CLASSES = len(class_names)
    print(f"   Adjusting NUM_CLASSES to {NUM_CLASSES}")

print("=" * 60)

# =============================================================================
# 5. ARSITEKTUR MODEL CNN
# =============================================================================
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

# =============================================================================
# 6. KOMPILASI DAN TRAINING
# =============================================================================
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

print("\nPelatihan selesai!")

# =============================================================================
# 7. EVALUASI MODEL
# =============================================================================
print("\n" + "=" * 60)
print("EVALUASI MODEL")
print("=" * 60)

loss, accuracy = model.evaluate(val_generator, verbose=1)
print(f"\nHasil Evaluasi:")
print(f"  - Loss     : {loss:.4f}")
print(f"  - Accuracy : {accuracy*100:.2f}%")

# =============================================================================
# 8. CONFUSION MATRIX & CLASSIFICATION REPORT
# =============================================================================
print("\n" + "=" * 60)
print("CONFUSION MATRIX & CLASSIFICATION REPORT")
print("=" * 60)

val_generator.reset()
y_pred_proba = model.predict(val_generator, verbose=1)
y_pred = np.argmax(y_pred_proba, axis=1)
y_true = val_generator.classes[:len(y_pred)]

cm = confusion_matrix(y_true, y_pred)
print(f"\nConfusion Matrix:")
print(cm)

plt.figure(figsize=(8, 6))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
disp.plot(cmap='Blues', values_format='d')
plt.title('Confusion Matrix - Klasifikasi Bike vs Car', fontsize=14)
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150, bbox_inches='tight')
print("\nConfusion Matrix disimpan ke: confusion_matrix.png")

print("\n" + "-" * 40)
print("CLASSIFICATION REPORT")
print("-" * 40)
report = classification_report(y_true, y_pred, target_names=class_names)
print(report)

with open("classification_report.txt", "w") as f:
    f.write("CLASSIFICATION REPORT\n")
    f.write("=" * 40 + "\n")
    f.write(f"Overall Accuracy: {accuracy*100:.2f}%\n")
    f.write("=" * 40 + "\n\n")
    f.write(report)
print("\nClassification Report disimpan ke: classification_report.txt")

# =============================================================================
# 9. VISUALISASI PERFORMA
# =============================================================================
acc = history.history['accuracy']
val_acc = history.history['val_accuracy']
loss_hist = history.history['loss']
val_loss = history.history['val_loss']
epochs_range = range(1, len(acc) + 1)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(epochs_range, acc, 'b-', label='Training Accuracy', linewidth=2)
axes[0].plot(epochs_range, val_acc, 'r-', label='Validation Accuracy', linewidth=2)
axes[0].set_xlabel('Epoch', fontsize=12)
axes[0].set_ylabel('Accuracy', fontsize=12)
axes[0].set_title('Training vs Validation Accuracy', fontsize=14)
axes[0].legend(loc='lower right')
axes[0].grid(True, alpha=0.3)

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
print("\nGrafik performa disimpan ke: training_history.png")

# =============================================================================
# 10. SIMPAN MODEL
# =============================================================================
model.save("model_cnn_bike_car.keras")
print("Model disimpan ke: model_cnn_bike_car.keras")

# =============================================================================
# 11. RINGKASAN HASIL
# =============================================================================
print("\n" + "=" * 60)
print("RINGKASAN HASIL")
print("=" * 60)
print(f"""
Klasifikasi Gambar: {' vs '.join(class_names)}

Dataset:
  - Total gambar training  : {train_generator.samples}
  - Total gambar validation: {val_generator.samples}

Hasil Pelatihan:
  - Training Accuracy  : {acc[-1]*100:.2f}%
  - Validation Accuracy: {val_acc[-1]*100:.2f}%
  - Training Loss      : {loss_hist[-1]:.4f}
  - Validation Loss    : {val_loss[-1]:.4f}

File yang Dihasilkan:
  1. model_cnn_bike_car.keras  - Model tersimpan
  2. confusion_matrix.png      - Visualisasi Confusion Matrix
  3. training_history.png      - Grafik akurasi dan loss
  4. classification_report.txt - Laporan klasifikasi
""")
print("=" * 60)
print("SELESAI!")
print("=" * 60)
