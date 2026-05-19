import cv2
import numpy as np
import mediapipe as mp
import pickle
import time
from collections import deque
from itertools import combinations
import subprocess
import sys

# ─────────────────────────────────────────────
# Settings
# ─────────────────────────────────────────────
MODEL_PATH        = "sign_model.pkl"
ENCODER_PATH      = "label_encoder.pkl"
CONFIG_PATH       = "model_config.pkl"
CONFIDENCE_THRESH = 0.15
CAMERA_INDEX      = 0
EMA_ALPHA         = 0.6

# ─────────────────────────────────────────────
# TTS Engine
# ─────────────────────────────────────────────
_current_tts_proc = None

def speak(text):
    global _current_tts_proc
    if not text:
        return
    if _current_tts_proc and _current_tts_proc.poll() is None:
        _current_tts_proc.terminate()
    tts_script = (
        "import pyttsx3\n"
        "e = pyttsx3.init()\n"
        "e.setProperty('rate', 150)\n"
        f"e.say('{text}')\n"
        "e.runAndWait()\n"
    )
    try:
        _current_tts_proc = subprocess.Popen(
            [sys.executable, "-c", tts_script],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )
    except Exception as ex:
        print(f"Audio error: {ex}")

# ─────────────────────────────────────────────
# MediaPipe
# ─────────────────────────────────────────────
mp_holistic = mp.solutions.holistic
mp_drawing  = mp.solutions.drawing_utils
mp_styles   = mp.solutions.drawing_styles

holistic = mp_holistic.Holistic(
    static_image_mode=False,
    model_complexity=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

print("=" * 60)
print("  Sign Language")
print("=" * 60)

# ─────────────────────────────────────────────
# Load model
# ─────────────────────────────────────────────
try:
    with open(MODEL_PATH,   "rb") as f: model         = pickle.load(f)
    with open(ENCODER_PATH, "rb") as f: label_encoder = pickle.load(f)
    with open(CONFIG_PATH,  "rb") as f: config        = pickle.load(f)

    HAND_DIM         = config["hand_dim"]
    POSE_DIM         = config["pose_dim"]
    FRAME_DIM        = config["frame_dim"]
    HAND_DISTS_DIM   = config["hand_dist_dim"]
    HAND_DIST_SINGLE = HAND_DISTS_DIM // 2
    TOTAL_FRAME_DIM  = config["total_frame_dim"]
    FEATURE_DIM      = config["feature_dim"]
    FRAMES_PER_VIDEO = config["frames_per_video"]

    print(f"Classes: {list(label_encoder.classes_)}\n")

except FileNotFoundError as e:
    print(f"File not found: {e}")
    exit()

# ─────────────────────────────────────────────
# Feature Extraction
# ─────────────────────────────────────────────
HAND_PAIRS = list(combinations(range(21), 2))

def compute_hand_distances(hand_flat):
    arr = np.array(hand_flat, dtype=np.float32)
    if np.all(arr == 0):
        return np.zeros(HAND_DIST_SINGLE, dtype=np.float32)
    pts   = arr.reshape(21, 3)
    dists = np.array([np.linalg.norm(pts[i] - pts[j]) for i, j in HAND_PAIRS], dtype=np.float32)
    return dists / (dists.max() + 1e-6)

def make_relative(landmarks_flat, ref_idx=0):
    arr = np.array(landmarks_flat, dtype=np.float32)
    if np.all(arr == 0):
        return arr.tolist()
    pts      = arr.reshape(-1, 3)
    pts     -= pts[ref_idx]
    max_dist = np.max(np.linalg.norm(pts, axis=1)) + 1e-6
    pts     /= max_dist
    return pts.flatten().tolist()

def get_zeros(dim):
    return [0.0] * dim

def extract_frame_vector(result):
    if result.left_hand_landmarks:
        raw      = [v for lm in result.left_hand_landmarks.landmark for v in (lm.x, lm.y, lm.z)]
        lh       = make_relative(raw)
        lh_dists = compute_hand_distances(lh)
    else:
        lh       = get_zeros(HAND_DIM)
        lh_dists = np.zeros(HAND_DIST_SINGLE, dtype=np.float32)

    if result.right_hand_landmarks:
        raw      = [v for lm in result.right_hand_landmarks.landmark for v in (lm.x, lm.y, lm.z)]
        rh       = make_relative(raw)
        rh_dists = compute_hand_distances(rh)
    else:
        rh       = get_zeros(HAND_DIM)
        rh_dists = np.zeros(HAND_DIST_SINGLE, dtype=np.float32)

    if result.pose_landmarks:
        raw  = [v for lm in result.pose_landmarks.landmark for v in (lm.x, lm.y, lm.z)]
        pose = make_relative(raw, ref_idx=0)
    else:
        pose = get_zeros(POSE_DIM)

    return lh + rh + pose + lh_dists.tolist() + rh_dists.tolist()

def aggregate(frames):
    if not frames:
        return None
    arr  = np.array(frames, dtype=np.float32)
    mean = arr.mean(axis=0)
    std  = arr.std(axis=0)
    if len(frames) >= 2:
        diff     = np.diff(arr, axis=0)
        vel_mean = diff.mean(axis=0)
        vel_std  = diff.std(axis=0)
    else:
        vel_mean = np.zeros(TOTAL_FRAME_DIM, dtype=np.float32)
        vel_std  = np.zeros(TOTAL_FRAME_DIM, dtype=np.float32)
    return np.concatenate([mean, std, vel_mean, vel_std])

def resample_to_fixed(frames_list, target=FRAMES_PER_VIDEO):
    n   = len(frames_list)
    arr = np.array(frames_list, dtype=np.float32)
    if n == target:
        return arr
    indices = np.linspace(0, n - 1, target)
    lo      = np.floor(indices).astype(int)
    hi      = np.minimum(lo + 1, n - 1)
    frac    = (indices - lo)[:, np.newaxis]
    return arr[lo] * (1 - frac) + arr[hi] * frac

def predict(frames_list):
    if len(frames_list) < 3:
        return None, 0.0

    resampled = resample_to_fixed(frames_list)
    vec       = aggregate(resampled.tolist())

    if vec is None or len(vec) != FEATURE_DIM:
        print(f"Feature dim mismatch: expected {FEATURE_DIM}, got {len(vec) if vec is not None else 'None'}")
        return None, 0.0

    proba     = model.predict_proba(vec.reshape(1, -1))[0]
    top3      = sorted(zip(label_encoder.classes_, proba), key=lambda x: -x[1])[:3]
    print(f"Top 3: {top3}")

    class_idx  = np.argmax(proba)
    confidence = float(proba[class_idx])
    label      = label_encoder.inverse_transform([class_idx])[0]
    label      = label.rstrip("0123456789")

    return label, confidence

# ─────────────────────────────────────────────
# UI Helpers
# ─────────────────────────────────────────────
def draw_rounded_rect(img, x, y, w, h, radius, color, alpha=0.65):
    overlay = img.copy()
    cv2.rectangle(overlay, (x+radius, y),   (x+w-radius, y+h), color, -1)
    cv2.rectangle(overlay, (x, y+radius),   (x+w, y+h-radius), color, -1)
    for cx, cy in [(x+radius,y+radius),(x+w-radius,y+radius),
                   (x+radius,y+h-radius),(x+w-radius,y+h-radius)]:
        cv2.circle(overlay, (cx,cy), radius, color, -1)
    cv2.addWeighted(overlay, alpha, img, 1-alpha, 0, img)

# ─────────────────────────────────────────────
# States
# ─────────────────────────────────────────────
STATE_IDLE      = "IDLE"
STATE_RECORDING = "RECORDING"
STATE_RESULT    = "RESULT"

state           = STATE_IDLE
recorded_frames = []
current_label   = "—"
current_conf    = 0.0
result_time     = 0.0
RESULT_DURATION = 3.0


# ─────────────────────────────────────────────
# Camera
# ─────────────────────────────────────────────
cap = cv2.VideoCapture(CAMERA_INDEX)
if not cap.isOpened():
    print(f"Could not open camera (index={CAMERA_INDEX})")
    exit()

cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("Camera running!")
print("   SPACE = Start/Stop recording")
print("   C     = Clear")
print("   Q     = Quit\n")

COLOR_HAND = (0, 220, 140)
COLOR_POSE = (0, 160, 255)
COLOR_NONE = (60, 60,  60)
COLOR_REC  = (0, 0, 220)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w  = frame.shape[:2]

    rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = holistic.process(rgb)

    if result.left_hand_landmarks:
        mp_drawing.draw_landmarks(frame, result.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
            mp_styles.get_default_hand_landmarks_style(),
            mp_styles.get_default_hand_connections_style())
    if result.right_hand_landmarks:
        mp_drawing.draw_landmarks(frame, result.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
            mp_styles.get_default_hand_landmarks_style(),
            mp_styles.get_default_hand_connections_style())
    if result.pose_landmarks:
        mp_drawing.draw_landmarks(frame, result.pose_landmarks, mp_holistic.POSE_CONNECTIONS,
            landmark_drawing_spec=mp_drawing.DrawingSpec(color=(0,160,255), thickness=1, circle_radius=2),
            connection_drawing_spec=mp_drawing.DrawingSpec(color=(0,100,200), thickness=1))

    has_lh   = result.left_hand_landmarks  is not None
    has_rh   = result.right_hand_landmarks is not None
    has_pose = result.pose_landmarks       is not None

    if state == STATE_RECORDING:
        vec = extract_frame_vector(result)
        recorded_frames.append(vec)

    if state == STATE_RESULT and time.time() - result_time > RESULT_DURATION:
        state = STATE_IDLE

    # ── Header ──
    draw_rounded_rect(frame, 10, 10, w-20, 95, 12, (15,15,15), alpha=0.72)
    cv2.putText(frame, f"Sign Language ",
                (25, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (255,255,255), 2)

    lh_col = COLOR_HAND if has_lh else COLOR_NONE
    cv2.circle(frame, (30, 78), 7, lh_col, -1)
    cv2.putText(frame, "L-Hand", (43, 83), cv2.FONT_HERSHEY_SIMPLEX, 0.52, lh_col, 1)

    rh_col = COLOR_HAND if has_rh else COLOR_NONE
    cv2.circle(frame, (125, 78), 7, rh_col, -1)
    cv2.putText(frame, "R-Hand", (138, 83), cv2.FONT_HERSHEY_SIMPLEX, 0.52, rh_col, 1)

    pose_col = COLOR_POSE if has_pose else COLOR_NONE
    cv2.circle(frame, (225, 78), 7, pose_col, -1)
    cv2.putText(frame, "Pose", (238, 83), cv2.FONT_HERSHEY_SIMPLEX, 0.52, pose_col, 1)

    frames_collected = len(recorded_frames)
    bar_pct   = min(frames_collected / max(FRAMES_PER_VIDEO, 1), 1.0)
    bar_w     = int((w - 40) * bar_pct)
    bar_color = COLOR_REC if state == STATE_RECORDING else (40,40,40)
    cv2.rectangle(frame, (20, 112), (w-20, 121), (40,40,40), -1)
    cv2.rectangle(frame, (20, 112), (20+bar_w, 121), bar_color, -1)
    frames_txt = f"Frames: {frames_collected}" if state == STATE_RECORDING else ""
    cv2.putText(frame, frames_txt, (w-160, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180,180,180), 1)

    box_h = 150
    draw_rounded_rect(frame, 10, h-box_h-10, w-20, box_h, 15, (10,10,10), alpha=0.78)

    if state == STATE_IDLE:
        msg    = "Press SPACE to start recording"
        tsz    = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)[0]
        cv2.putText(frame, msg, ((w-tsz[0])//2, h-box_h+55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (180,180,180), 2)

        if current_label != "—":
            prev = f"Last result: {current_label} ({current_conf:.0%})"
            tsz2 = cv2.getTextSize(prev, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 1)[0]
            cv2.putText(frame, prev, ((w-tsz2[0])//2, h-box_h+95),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (120,120,120), 1)

    elif state == STATE_RECORDING:
        if int(time.time() * 2) % 2 == 0:
            cv2.circle(frame, (w//2 - 120, h-box_h+45), 14, COLOR_REC, -1)
        cv2.putText(frame, "REC", (w//2 - 100, h-box_h+55),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, COLOR_REC, 2)

        msg  = "Make the gesture... then press SPACE again"
        tsz  = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 1)[0]
        cv2.putText(frame, msg, ((w-tsz[0])//2, h-box_h+95),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200,200,200), 1)

    elif state == STATE_RESULT:
        label_text = current_label.upper()
        fscale     = 2.6 if len(label_text) <= 8 else 1.7
        tsz        = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_DUPLEX, fscale, 3)[0]
        cv2.putText(frame, label_text,
                    ((w-tsz[0])//2, h-box_h+70),
                    cv2.FONT_HERSHEY_DUPLEX, fscale, (0,230,180), 3)

        if current_conf > 0:
            conf_bar_w = int((w-100) * current_conf)
            conf_color = (
                (0,220,100) if current_conf > 0.7 else
                (0,180,255) if current_conf > 0.5 else
                (0,100,255)
            )
            cv2.rectangle(frame, (50, h-55), (w-50, h-40), (40,40,40), -1)
            cv2.rectangle(frame, (50, h-55), (50+conf_bar_w, h-40), conf_color, -1)
            conf_txt = f"Confidence: {current_conf:.0%}"
            tsz2     = cv2.getTextSize(conf_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)[0]
            cv2.putText(frame, conf_txt, ((w-tsz2[0])//2, h-24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)

    hint = "SPACE: Record | C: Clear | Q: Quit"
    cv2.putText(frame, hint, (25, h-box_h-18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (130,130,130), 1)

    cv2.imshow("Sign Language ", frame)

    key = cv2.waitKey(1) & 0xFF

    if key in (ord("q"), 27):
        break

    elif key == ord(" "):
        if state == STATE_IDLE:
            recorded_frames = []
            state = STATE_RECORDING
            print("Recording started...")

        elif state == STATE_RECORDING:
            print(f"Recording stopped — {len(recorded_frames)} frames")
            label, conf = predict(recorded_frames)
            if label:
                current_label = label
                current_conf  = conf
                speak(label)
                print(f"Result: {label}  ({conf:.0%})")
            else:
                current_label = "?"
                current_conf  = 0.0
                print("ould not predict (too few frames?)")
            state       = STATE_RESULT
            result_time = time.time()

        elif state == STATE_RESULT:
            recorded_frames = []
            state = STATE_RECORDING
            print("Recording started (new)...")

    elif key == ord("c"):
        recorded_frames = []
        current_label   = "—"
        current_conf    = 0.0
        state           = STATE_IDLE
        print("Cleared")

cap.release()
cv2.destroyAllWindows()
print("Camera closed")
