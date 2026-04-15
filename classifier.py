import cv2
import numpy as np
import os
import pickle
 
# ── Paths ────────────────────────────────────────────────────────────────────
MODEL_PATH = "model/gender_model.h5"
LABEL_PATH = "model/labels.pkl"
IMG_SIZE   = (64, 64)
# ─────────────────────────────────────────────────────────────────────────────
 
# ── Load custom trained model ─────────────────────────────────────────────────
custom_model  = None
label_encoder = None
 
if os.path.exists(MODEL_PATH) and os.path.exists(LABEL_PATH):
    try:
        import tensorflow as tf
        custom_model = tf.keras.models.load_model(MODEL_PATH)
        with open(LABEL_PATH, "rb") as f:
            label_encoder = pickle.load(f)
        print(f"[classifier] Custom model loaded ✅  classes: {list(label_encoder.classes_)}")
    except Exception as e:
        print(f"[classifier] Failed to load custom model: {e}")
        print("[classifier] Falling back to DeepFace...")
else:
    print("[classifier] No trained model found — using DeepFace fallback.")
 
# ── Load DeepFace (fallback) ──────────────────────────────────────────────────
DEEPFACE_OK = False
try:
    from deepface import DeepFace
    DEEPFACE_OK = True
    if custom_model is None:
        print("[classifier] DeepFace loaded as fallback ✅")
except ImportError:
    print("[classifier] DeepFace not available either.")
# ─────────────────────────────────────────────────────────────────────────────
 
 
def classify_person(face_img):
    """
    Input : face_img — BGR numpy array
    Output: (label, confidence)   label → 'Man' | 'Woman'
    """
    if face_img is None or face_img.size == 0:
        return "Unknown", 0.0
 
    if custom_model is not None and label_encoder is not None:
        return _predict_custom(face_img)
 
    if DEEPFACE_OK:
        return _predict_deepface(face_img)
 
    return "Unknown", 0.0
 
 
def _predict_custom(face_img):
    """CNN model prediction — only rejects below 0.50 (true random guess)."""
    try:
        resized    = cv2.resize(face_img, IMG_SIZE)
        normalized = resized.astype("float32") / 255.0
        tensor     = np.expand_dims(normalized, axis=0)   # (1,64,64,3)
 
        preds = custom_model.predict(tensor, verbose=0)[0]
        idx   = int(np.argmax(preds))
        conf  = float(preds[idx])
 
        raw_label = label_encoder.classes_[idx]   # "man" or "woman"
        label     = raw_label.capitalize()         # "Man" or "Woman"
 
        # Only reject a true coin-flip
        if conf < 0.50:
            return "Detecting...", conf
 
        return label, conf
 
    except Exception as e:
        print(f"[classifier] Custom model error: {e}")
        return "Unknown", 0.0
 
 
def _predict_deepface(face_img):
    """
    DeepFace fallback.
    Always returns a label (winner-takes-all) with a slight Woman
    bias correction to counteract DeepFace's tendency to over-predict Man.
    """
    try:
        result = DeepFace.analyze(
            face_img,
            actions=["gender"],
            enforce_detection=False,
            detector_backend="opencv",
            silent=True
        )[0]
 
        man_score   = float(result["gender"]["Man"])
        woman_score = float(result["gender"]["Woman"])
 
        # Lower the bar for Woman slightly to fix DeepFace's Man-bias
        if woman_score >= 45:
            return "Woman", woman_score / 100.0
        else:
            return "Man", man_score / 100.0
 
    except Exception:
        return "Detecting...", 0.0