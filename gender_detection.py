import cv2
import numpy as np
import threading
import time
from collections import deque
from classifier import classify_person
 
# ── Config ───────────────────────────────────────────────────────────────────
CAMERA_INDEX    = 0          # Change to 1 if webcam not found
FRAME_WIDTH     = 640
FRAME_HEIGHT    = 480
ANALYZE_EVERY_N = 3          # Classify every N frames (lower = more responsive)
MIN_FACE_SIZE   = (60, 60)   # Ignore tiny faces
CONF_THRESHOLD  = 0.45       # Minimum confidence to display a label
SMOOTH_WINDOW   = 7          # Rolling vote window — higher = more stable
# ─────────────────────────────────────────────────────────────────────────────
 
# ── Colors (BGR) ─────────────────────────────────────────────────────────────
COLOR_WOMAN   = (180, 105, 255)
COLOR_MAN     = (255, 130,  50)
COLOR_DETECT  = (200, 200, 200)
COLOR_TEXT    = (255, 255, 255)
COLOR_OVERLAY = ( 20,  20,  20)
# ─────────────────────────────────────────────────────────────────────────────
 
 
class PredictionSmoother:
    """
    Stabilises noisy per-frame predictions using a rolling majority vote.
 
    How it works
    ─────────────
    • Every time the classifier fires, the raw (label, conf) is pushed into
      a fixed-size deque for that face slot.
    • get() counts Man vs Woman votes across the window and returns whichever
      wins, together with the average confidence of the winning label.
    • "Detecting..." and "Unknown" frames are simply ignored — they don't
      pollute the vote or reset the window.  This means the displayed label
      never flickers back to "Detecting..." unless the window is genuinely
      empty (face just appeared).
    """
 
    def __init__(self, window: int = SMOOTH_WINDOW):
        self.window   = window
        self._history: dict[int, deque] = {}
 
    def update(self, face_id: int, label: str, conf: float):
        if face_id not in self._history:
            self._history[face_id] = deque(maxlen=self.window)
        # Only store real predictions — skip uncertain frames
        if label in ("Man", "Woman"):
            self._history[face_id].append((label, conf))
 
    def get(self, face_id: int) -> tuple[str, float]:
        hist = self._history.get(face_id)
        if not hist:
            return "Detecting...", 0.0
 
        man_votes   = [(l, c) for l, c in hist if l == "Man"]
        woman_votes = [(l, c) for l, c in hist if l == "Woman"]
 
        if not man_votes and not woman_votes:
            return "Detecting...", 0.0
 
        # Majority vote
        if len(man_votes) >= len(woman_votes):
            winner     = "Man"
            win_confs  = [c for _, c in man_votes]
        else:
            winner     = "Woman"
            win_confs  = [c for _, c in woman_votes]
 
        avg_conf = sum(win_confs) / len(win_confs)
        return winner, avg_conf
 
    def cleanup(self, active_ids: set):
        for fid in list(self._history):
            if fid not in active_ids:
                del self._history[fid]
 
 
# ── Shared state ──────────────────────────────────────────────────────────────
lock      = threading.Lock()
smoother  = PredictionSmoother(window=SMOOTH_WINDOW)
analyzing = False
# ─────────────────────────────────────────────────────────────────────────────
 
 
def analyze_face_thread(face_img, face_id):
    global analyzing
    try:
        label, conf = classify_person(face_img)
        with lock:
            smoother.update(face_id, label, conf)
    except Exception as e:
        print(f"[detect] Thread error: {e}")
    finally:
        analyzing = False
 
 
def label_color(label):
    if label == "Woman":
        return COLOR_WOMAN
    if label == "Man":
        return COLOR_MAN
    return COLOR_DETECT
 
 
def draw_box(frame, x, y, w, h, label, conf, show_conf):
    color = label_color(label)
 
    # Main rectangle
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
 
    # Corner accents
    L, T = 18, 3
    for px, py, dx, dy in [
        (x,     y,     1,  1),
        (x + w, y,    -1,  1),
        (x,     y + h, 1, -1),
        (x + w, y + h,-1, -1),
    ]:
        cv2.line(frame, (px, py), (px + dx * L, py),         color, T)
        cv2.line(frame, (px, py), (px,          py + dy * L), color, T)
 
    # Label text
    text = label if not show_conf else f"{label}  {conf * 100:.0f}%"
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
    ly = y - 40 if y > 40 else y + h + 6
    cv2.rectangle(frame, (x, ly), (x + tw + 12, ly + th + 10), color, -1)
    cv2.putText(frame, text, (x + 6, ly + th + 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, COLOR_TEXT, 2, cv2.LINE_AA)
 
    # Confidence bar
    if show_conf and label in ("Man", "Woman"):
        by = y + h + 8
        cv2.rectangle(frame, (x, by), (x + w, by + 7), (60, 60, 60), -1)
        cv2.rectangle(frame, (x, by), (x + int(w * conf), by + 7), color, -1)
 
 
def draw_hud(frame, n_faces, fps, show_conf):
    ov = frame.copy()
    cv2.rectangle(ov, (0, 0), (240, 100), COLOR_OVERLAY, -1)
    cv2.addWeighted(ov, 0.6, frame, 0.4, 0, frame)
    cv2.putText(frame, f"FPS:   {fps:.1f}",
                (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 255, 100), 1)
    cv2.putText(frame, f"Faces: {n_faces}",
                (10, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 255, 100), 1)
    cv2.putText(frame, f"Conf:  {'ON' if show_conf else 'OFF'}  [S] toggle",
                (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)
    cv2.putText(frame, "Press Q to quit",
                (10, 92), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1)
 
 
def main():
    global analyzing
 
    print(f"[detect] Opening camera {CAMERA_INDEX}...")
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, 30)
 
    if not cap.isOpened():
        print("[ERROR] Camera not found — try CAMERA_INDEX = 1")
        return
    print("[detect] Camera opened ✅")
 
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
 
    frame_count = 0
    show_conf   = True
    fps         = 0.0
    prev_time   = time.time()
 
    print("[detect] Running — Q to quit | S to toggle confidence\n")
 
    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Cannot read frame.")
            break
 
        frame_count += 1
        display = frame.copy()
 
        # FPS
        now = time.time()
        fps = 0.9 * fps + 0.1 / max(now - prev_time, 1e-5)
        prev_time = now
 
        # Face detection
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=MIN_FACE_SIZE
        )
 
        active_ids = set()
 
        for i, (x, y, w, h) in enumerate(faces):
            active_ids.add(i)
 
            # Trigger background analysis
            if frame_count % ANALYZE_EVERY_N == 0 and not analyzing:
                crop      = frame[y:y+h, x:x+w].copy()
                analyzing = True
                threading.Thread(
                    target=analyze_face_thread,
                    args=(crop, i),
                    daemon=True
                ).start()
 
            # Read smoothed result
            with lock:
                label, conf = smoother.get(i)
 
            # Apply display confidence gate
            if label in ("Man", "Woman") and conf < CONF_THRESHOLD:
                label = "Detecting..."
 
            draw_box(display, x, y, w, h, label, conf, show_conf)
 
        # Remove history for faces that left the frame
        with lock:
            smoother.cleanup(active_ids)
 
        draw_hud(display, len(faces), fps, show_conf)
        cv2.imshow("Gender Detection — Man / Woman", display)
 
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            print("[detect] Quitting...")
            break
        elif key == ord("s"):
            show_conf = not show_conf
            print(f"[detect] Confidence: {'ON' if show_conf else 'OFF'}")
 
    cap.release()
    cv2.destroyAllWindows()
    print("[detect] Done.")
 
 
if __name__ == "__main__":
    main()