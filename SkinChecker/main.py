from model import path
import os
import numpy as np
from pathlib import Path
from PIL import Image
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split

# =======================
# 1. Check Dataset Path
# =======================
print("Dataset Path:", path)
print("Folders in dataset:", os.listdir(path))

# =======================
# 2. Load & Preprocess Data
# =======================
IMG_SIZE = (224, 224)
images, labels = [], []

for class_dir in os.listdir(path):
    class_path = os.path.join(path, class_dir)
    if os.path.isdir(class_path):
        for img_file in os.listdir(class_path):
            img_path = os.path.join(class_path, img_file)
            try:
                if img_file.lower().endswith((".jpg", ".jpeg", ".png")):
                    img = Image.open(img_path).convert("RGB")
                    img = img.resize(IMG_SIZE)
                    images.append(np.array(img) / 255.0)
                    labels.append(class_dir)
            except Exception as e:
                print(f"Skipping {img_path}: {e}")

images = np.array(images, dtype=np.float32)
labels = np.array(labels)

# Debug info
print(f"✅ Loaded {len(images)} images from {len(np.unique(labels))} classes")
if len(images) == 0:
    raise ValueError("❌ No images loaded. Check dataset path or image format.")

# Encode labels
label_names = np.unique(labels)
label_to_index = {name: idx for idx, name in enumerate(label_names)}
y = np.array([label_to_index[label] for label in labels])

# Train-test split
X_train, X_val, y_train, y_val = train_test_split(
    images, y, test_size=0.2, random_state=42, stratify=y
)

# =======================
# 3. Build Transfer Learning Model
# =======================
base_model = keras.applications.MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)
base_model.trainable = False

model = keras.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.3),
    layers.Dense(len(label_names), activation="softmax")
])

model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.summary()

# =======================
# 4. Train Model
# =======================
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=5,
    batch_size=32
)

# =======================
# 5. Save Model
# =======================
model.save("skin_disease_checker.h5")
print("✅ Model saved as skin_disease_checker.h5")

# =======================
# 6. Prediction Function
# =======================
def predict_disease(image_path):
    img = Image.open(image_path).convert("RGB")
    img = img.resize(IMG_SIZE)
    img_array = np.expand_dims(np.array(img) / 255.0, axis=0)
    prediction = model.predict(img_array)
    predicted_class = label_names[np.argmax(prediction)]
    confidence = np.max(prediction)
    return predicted_class, float(confidence)

# =======================
# 7. Test on One Image
# =======================
sample_class = os.listdir(path)[0]
sample_image = os.listdir(os.path.join(path, sample_class))[0]
sample_path = os.path.join(path, sample_class, sample_image)

print("Testing sample image:", sample_path)
img = Image.open(sample_path)
img.show()

predicted, conf = predict_disease(sample_path)
print(f"Predicted Disease: {predicted} (Confidence: {conf:.2f})")
