# type: ignore
import cv2
import numpy as np
import os
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
 
# ── Config ───────────────────────────────────────────────────────────────────
DATASET_DIR = "dataset"           # must contain /man and /woman subfolders
MODEL_PATH  = "model/gender_model.h5"
LABEL_PATH  = "model/labels.pkl"
IMG_SIZE    = (64, 64)
EPOCHS      = 30
BATCH_SIZE  = 32
# ─────────────────────────────────────────────────────────────────────────────
 
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
 
 
def extract_face(img_path):
    """
    Load image → detect face → return cropped & resized face.
    Falls back to the full image if no face is detected.
    """
    img = cv2.imread(img_path)
    if img is None:
        return None
 
    gray  = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
    )
 
    if len(faces) > 0:
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        face = img[y:y+h, x:x+w]
    else:
        face = img   # use whole image if no face found
 
    return cv2.resize(face, IMG_SIZE)
 
 
def load_dataset():
    """
    Scans dataset/man and dataset/woman.
    Returns numpy arrays X (images, uint8) and y (string labels).
    """
    X, y = [], []
 
    for label in ["man", "woman"]:
        folder = os.path.join(DATASET_DIR, label)
        if not os.path.exists(folder):
            print(f"[WARNING] Folder missing: {folder} — skipping")
            continue
 
        files = [
            f for f in os.listdir(folder)
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))
        ]
        print(f"[INFO] Loading {len(files)} images from '{label}/' ...")
 
        loaded = 0
        for fname in files:
            face = extract_face(os.path.join(folder, fname))
            if face is not None:
                X.append(face)
                y.append(label)
                loaded += 1
 
        print(f"[INFO]   → {loaded} faces extracted from '{label}/'")
 
    print(f"\n[INFO] Total samples: {len(X)}")
    return np.array(X), np.array(y)
 
 
def build_model(num_classes=2):
    """
    Small but effective CNN for binary Man/Woman classification.
    Works well with 500+ images per class; great with 2000+.
    """
    model = models.Sequential([
        # Block 1
        layers.Conv2D(32, (3, 3), padding="same", activation="relu",
                      input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3)),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.25),
 
        # Block 2
        layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.25),
 
        # Block 3
        layers.Conv2D(128, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.40),
 
        # Classifier head
        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.50),
        layers.Dense(num_classes, activation="softmax"),
    ])
    return model
 
 
def train():
    os.makedirs("model", exist_ok=True)
 
    # Load data
    X, y_raw = load_dataset()
    if len(X) == 0:
        print("[ERROR] No images loaded. Check your dataset/ folder.")
        return
 
    # Encode labels  (man → 0, woman → 1)
    le    = LabelEncoder()
    y_enc = le.fit_transform(y_raw)
    y_cat = tf.keras.utils.to_categorical(y_enc, num_classes=2)
 
    with open(LABEL_PATH, "wb") as f:
        pickle.dump(le, f)
    print(f"[INFO] Label encoding: {dict(zip(le.classes_, le.transform(le.classes_)))}")
 
    # Normalise
    X = X.astype("float32") / 255.0
 
    # 80 / 20 split
    X_train, X_val, y_train, y_val = train_test_split(
        X, y_cat, test_size=0.2, random_state=42, stratify=y_enc
    )
    print(f"[INFO] Train: {len(X_train)}  |  Val: {len(X_val)}")
 
    # Augmentation
    datagen = ImageDataGenerator(
        rotation_range=15,
        width_shift_range=0.10,
        height_shift_range=0.10,
        horizontal_flip=True,
        zoom_range=0.10,
        brightness_range=[0.75, 1.25],
        shear_range=0.10,
    )
    datagen.fit(X_train)
 
    # Build & compile
    model = build_model(num_classes=2)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()
 
    # Callbacks
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=8,
            restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5,
            patience=4, min_lr=1e-6, verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            MODEL_PATH, monitor="val_accuracy",
            save_best_only=True, verbose=1
        ),
    ]
 
    # Train
    print("\n[INFO] Training started — typically 5–15 minutes...\n")
    history = model.fit(
        datagen.flow(X_train, y_train, batch_size=BATCH_SIZE),
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1,
    )
 
    best_acc = max(history.history["val_accuracy"]) * 100
    print(f"\n{'=' * 50}")
    print(f"  Training complete!")
    print(f"  Best Validation Accuracy : {best_acc:.1f}%")
    print(f"  Model saved  →  {MODEL_PATH}")
    print(f"  Labels saved →  {LABEL_PATH}")
    print(f"{'=' * 50}")
    print("\nNext step:  python gender_detection.py")
 
 
if __name__ == "__main__":
    train()