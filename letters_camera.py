# .\env\Scripts\activate   
# python 2_camera.py


# ─────────────────────────────────────────
#  LIBRARIES
# ─────────────────────────────────────────
import cv2
import numpy as np
import tensorflow as tf
from keras import layers
import subprocess
import pickle
import os
import sys
import time
from collections import deque

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions
from mediapipe.tasks.python.core.base_options import BaseOptions


# ══════════════════════════════════════════
#  Custom Layers
# ══════════════════════════════════════════
class FuzzyLayer(layers.Layer):
    def __init__(self, output_dim, **kwargs):
        super(FuzzyLayer, self).__init__(**kwargs)
        self.output_dim = output_dim
        self.mu    = None   
        self.sigma = None   
        self.b     = None   

    def build(self, input_shape):
        input_dim = int(input_shape[-1])
        self.mu = self.add_weight(
            name='mu',
            shape=(input_dim, self.output_dim),
            initializer='random_normal',
            trainable=True
        )
        self.sigma = self.add_weight(
            name='sigma',
            shape=(input_dim, self.output_dim),
            initializer='ones',
            trainable=True
        )
        self.b = self.add_weight(
            name='b',
            shape=(input_dim, self.output_dim),
            initializer=tf.keras.initializers.Constant(2.0),
            trainable=True
        )
        super().build(input_shape)

    def call(self, x):
        x_exp = tf.expand_dims(x, axis=-1)                         
        ratio = tf.abs((x_exp - self.mu) / (self.sigma + 1e-6))
        two_b = 2.0 * tf.abs(self.b) + 1e-6
        fuzzy_out = 1.0 / (1.0 + tf.pow(ratio + 1e-6, two_b))
        return tf.reduce_mean(fuzzy_out, axis=1)

    def compute_output_shape(self, input_shape):
        return (input_shape[0], self.output_dim)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({'output_dim': self.output_dim})
        return cfg


class PositionalEncoding(layers.Layer):
    def __init__(self, seq_len, d_model, **kwargs):
        super().__init__(**kwargs)
        self.seq_len = seq_len
        self.d_model = d_model
        pe = np.zeros((seq_len, d_model))
        for pos in range(seq_len):
            for i in range(0, d_model, 2):
                pe[pos, i] = np.sin(pos / 10000 ** (2*i / d_model))
                if i+1 < d_model:
                    pe[pos, i+1] = np.cos(pos / 10000 ** (2*i / d_model))
        self.pe = tf.constant(pe[np.newaxis, :, :], dtype=tf.float32)

    def call(self, x):
        return x + self.pe

    def get_config(self):
        cfg = super().get_config()
        cfg.update({'seq_len': self.seq_len, 'd_model': self.d_model})
        return cfg


class TransformerBlock(layers.Layer):
    def __init__(self, d_model, num_heads, ff_dim, dropout_rate=0.1, **kwargs):
        super().__init__(**kwargs)
        self.attn  = layers.MultiHeadAttention(num_heads=num_heads, key_dim=d_model // num_heads)
        self.ff1   = layers.Dense(ff_dim, activation='gelu')
        self.ff2   = layers.Dense(d_model)
        self.norm1 = layers.LayerNormalization(epsilon=1e-6)
        self.norm2 = layers.LayerNormalization(epsilon=1e-6)
        self.drop1 = layers.Dropout(dropout_rate)
        self.drop2 = layers.Dropout(dropout_rate)
        self.d_model      = d_model
        self.num_heads    = num_heads
        self.ff_dim       = ff_dim
        self.dropout_rate = dropout_rate

    def call(self, x, training=False):
        attn_out = self.attn(x, x, training=training)
        attn_out = self.drop1(attn_out, training=training)
        x        = self.norm1(x + attn_out)
        ff_out   = self.ff2(self.ff1(x))
        ff_out   = self.drop2(ff_out, training=training)
        return self.norm2(x + ff_out)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({'d_model': self.d_model, 'num_heads': self.num_heads,
                    'ff_dim': self.ff_dim, 'dropout_rate': self.dropout_rate})
        return cfg


# ══════════════════════════════════════════
#  Feature Engineering
# ══════════════════════════════════════════
def normalize_landmarks(landmarks_list):
    lms   = np.array(landmarks_list).reshape(21, 3)
    wrist = lms[0].copy()
    lms   = lms - wrist
    scale = np.max(np.abs(lms))
    if scale > 0:
        lms = lms / scale
    return lms.flatten().tolist()


def compute_hand_features(lms_63):
    lms      = np.array(lms_63).reshape(21, 3)
    features = list(lms.flatten())

    TIPS = [4, 8, 12, 16, 20]
    MCP  = [2, 5, 9,  13, 17]
    PIP  = [3, 6, 10, 14, 18]

    # 1) Finger curl angles
    for i in range(5):
        tip = lms[TIPS[i]]; pip = lms[PIP[i]]; mcp = lms[MCP[i]]
        v1  = tip - pip;    v2  = mcp - pip
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 > 1e-6 and n2 > 1e-6:
            cos_a = np.clip(np.dot(v1, v2) / (n1 * n2), -1, 1)
            features.append(float(cos_a))
        else:
            features.append(0.0)

    # 2) Tip-to-tip distances
    for i in range(5):
        for j in range(i+1, 5):
            d = np.linalg.norm(lms[TIPS[i]] - lms[TIPS[j]])
            features.append(float(d))

    # 3) Tip heights
    for tip in TIPS:
        features.append(float(lms[tip][1]))

    # 4) Tip-to-palm distances
    palm_center = np.mean(lms[[0, 5, 9, 13, 17]], axis=0)
    for tip in TIPS:
        features.append(float(np.linalg.norm(lms[tip] - palm_center)))

    # 5) Thumb relative positions
    thumb_tip  = lms[4]
    index_mcp  = lms[5]
    middle_mcp = lms[9]
    features.append(float(thumb_tip[0] - index_mcp[0]))
    features.append(float(thumb_tip[1] - index_mcp[1]))
    features.append(float(thumb_tip[0] - middle_mcp[0]))

    # 6) Finger spread
    index_tip  = lms[8];  middle_tip = lms[12]
    ring_tip   = lms[16]; pinky_tip  = lms[20]
    features.append(float(np.linalg.norm(index_tip[:2]  - middle_tip[:2])))
    features.append(float(np.linalg.norm(middle_tip[:2] - ring_tip[:2])))
    features.append(float(np.linalg.norm(ring_tip[:2]   - pinky_tip[:2])))

    # 7) Thumb extension
    features.append(float(lms[4][0] - lms[2][0]))

    return np.array(features, dtype='float32')


# ══════════════════════════════════════════
#  Model Loading
# ══════════════════════════════════════════
MODEL_PATH = 'model/sign_model.h5'
ENCODER_PATH = 'model/label_encoder.pkl'
CONFIG_PATH  = 'model/config.pkl'
HAND_MODEL   = 'hand_landmarker.task'

for f in [MODEL_PATH, ENCODER_PATH, HAND_MODEL]:
    if not os.path.exists(f):
        print(f"{f} not found! Run first: python 1_extract_and_train.py")
        sys.exit(1)

print("Loading model...")
model = tf.keras.models.load_model(
    MODEL_PATH,
    custom_objects={
        'FuzzyLayer': FuzzyLayer,
        'PositionalEncoding': PositionalEncoding,
        'TransformerBlock': TransformerBlock
    },
    compile=False
)

with open(ENCODER_PATH, 'rb') as f:
    encoder = pickle.load(f)

MODEL_VERSION = 1
USE_FEATURES  = False

if os.path.exists(CONFIG_PATH):
    with open(CONFIG_PATH, 'rb') as f:
        cfg = pickle.load(f)
        MODEL_VERSION = cfg.get('version', 1)
        USE_FEATURES  = (MODEL_VERSION >= 2)

CLASSES = list(encoder.classes_)
print(f"Model loaded! Classes ({len(CLASSES)}): {CLASSES}")
print(f"   Version: {MODEL_VERSION} | Feature Engineering: {'true' if USE_FEATURES else 'false'}")


# ══════════════════════════════════════════
#  Sound
# ══════════════════════════════════════════
_current_tts_proc = None

def speak(text, rate=-3):
    global _current_tts_proc
    if not text:
        return
    if _current_tts_proc and _current_tts_proc.poll() is None:
        _current_tts_proc.terminate()
    tts_script = (
        "import win32com.client, pythoncom\n"
        "pythoncom.CoInitialize()\n"
        "s = win32com.client.Dispatch('SAPI.SpVoice')\n"
        f"s.Rate = {rate}\n"
        "s.Volume = 100\n"
        f"s.Speak('{text}')\n"
        "pythoncom.CoUninitialize()\n"
    )
    try:
        _current_tts_proc = subprocess.Popen(
            [sys.executable, "-c", tts_script],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW
        )
    except Exception as e:
        print(f"Audio error: {e}")


# ══════════════════════════════════════════
#  MediaPipe
# ══════════════════════════════════════════
options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=HAND_MODEL),
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5,
    running_mode=mp_vision.RunningMode.IMAGE
)
landmarker = HandLandmarker.create_from_options(options)


# ══════════════════════════════════════════
#  Settings
# ══════════════════════════════════════════
STABLE_THRESHOLD = 15
CONFIDENCE_MIN   = 0.70
SMOOTH_WINDOW    = 5
PRED_INTERVAL    = 0.08

pred_history  = deque(maxlen=SMOOTH_WINDOW)
last_preds    = np.zeros(len(CLASSES))

stable_letter = None
stable_count  = 0
last_added    = None
hand_was_gone = True
word_letters  = []
MAX_WORD      = 12

# ══════════════════════════════════════════
#  UI Colors
# ══════════════════════════════════════════
CLR_PANEL  = (25,  28,  45)
CLR_BORDER = (60,  65,  100)
CLR_ACCENT = (0,   210, 255)
CLR_GREEN  = (0,   230, 120)
CLR_WHITE  = (240, 240, 250)
CLR_GRAY   = (100, 105, 130)
CLR_ORANGE = (0,   165, 255)


def draw_panel(frame, x1, y1, x2, y2, alpha=0.75):
    ov = frame.copy()
    cv2.rectangle(ov, (x1, y1), (x2, y2), CLR_PANEL, -1)
    cv2.addWeighted(ov, alpha, frame, 1 - alpha, 0, frame)
    cv2.rectangle(frame, (x1, y1), (x2, y2), CLR_BORDER, 1)


def draw_bar(frame, x, y, w, h, pct, color):
    cv2.rectangle(frame, (x, y), (x+w, y+h), (40, 42, 60), -1)
    cv2.rectangle(frame, (x, y), (x+w, y+h), CLR_BORDER, 1)
    fw = int(w * min(pct, 1.0))
    if fw > 2:
        cv2.rectangle(frame, (x, y), (x+fw, y+h), color, -1)


def draw_text(frame, text, x, y, scale=0.55, color=CLR_WHITE, bold=1):
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_DUPLEX, scale, color, bold, cv2.LINE_AA)


def draw_hand(frame, hand_landmarks, w, h):
    CONN = [(0,1),(1,2),(2,3),(3,4),
            (0,5),(5,6),(6,7),(7,8),
            (0,9),(9,10),(10,11),(11,12),
            (0,13),(13,14),(14,15),(15,16),
            (0,17),(17,18),(18,19),(19,20),
            (5,9),(9,13),(13,17)]
    pts = [(int(lm.x*w), int(lm.y*h)) for lm in hand_landmarks]
    for a, b in CONN:
        cv2.line(frame, pts[a], pts[b], (0, 150, 80), 1, cv2.LINE_AA)
    for i, (px, py) in enumerate(pts):
        r = 7 if i in (4,8,12,16,20) else 4
        c = CLR_ACCENT if i in (4,8,12,16,20) else CLR_GREEN
        cv2.circle(frame, (px, py), r+2, (0,0,0), -1)
        cv2.circle(frame, (px, py), r, c, -1, cv2.LINE_AA)


# ══════════════════════════════════════════
#  Camera
# ══════════════════════════════════════════
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Cannot access the camera!")
    sys.exit(1)

cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_FPS, 30)

print("\nCamera is running!")
print("  Q=Quit | C=Clear | BACKSPACE=Delete | SPACE=Speak\n")

fps_time, fps_count, fps_display = time.time(), 0, 0.0
last_pred_time = 0
UI_W = 320

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w  = frame.shape[:2]
    CAM_W = w - UI_W
    PX    = CAM_W + 10

    fps_count += 1
    now = time.time()
    if now - fps_time >= 1.0:
        fps_display = fps_count / (now - fps_time)
        fps_count, fps_time = 0, now

    # ── MediaPipe ──
    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image  = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
    result    = landmarker.detect(mp_image)

    current_letter = None
    confidence     = 0.0
    hand_detected  = False

    if result.hand_landmarks:
        hand          = result.hand_landmarks[0]
        hand_detected = True
        draw_hand(frame, hand, w, h)

        raw = []
        for lm in hand:
            raw.extend([lm.x, lm.y, lm.z])
        normalized = normalize_landmarks(raw)

        # ── Prediction ──
        if now - last_pred_time >= PRED_INTERVAL:
            inp_vec = compute_hand_features(normalized) if USE_FEATURES else np.array(normalized, dtype='float32')
            inp     = np.array([inp_vec], dtype='float32')
            preds   = model.predict(inp, verbose=0)[0]

            pred_history.append(preds)
            last_preds     = np.mean(list(pred_history), axis=0)
            last_pred_time = now

        class_id   = int(np.argmax(last_preds))
        confidence = float(last_preds[class_id])

        if confidence >= CONFIDENCE_MIN and class_id < len(CLASSES):
            current_letter = CLASSES[class_id]

    else:
        pred_history.clear()

    # ── Stability Logic ──
    if current_letter is not None:
        if current_letter == stable_letter:
            stable_count += 1
        else:
            stable_letter = current_letter
            stable_count  = 1
    else:
        stable_count = max(0, stable_count - 1)
        if not hand_detected:
            stable_letter = None
            stable_count  = 0

    confirmed = stable_count >= STABLE_THRESHOLD and stable_letter is not None

    if confirmed:
        if (hand_was_gone or stable_letter != last_added) and len(word_letters) < MAX_WORD:
            speak(stable_letter, rate=-3)
            last_added    = stable_letter
            hand_was_gone = False
            word_letters.append(stable_letter)

    if not hand_detected:
        hand_was_gone = True

    # ══════════════════════════════════════
    #  UI
    # ══════════════════════════════════════
    draw_panel(frame, CAM_W, 0, w, h, alpha=0.88)
    cv2.line(frame, (CAM_W, 0), (CAM_W, h), CLR_BORDER, 1)

    draw_panel(frame, CAM_W+5, 5, w-5, 200, alpha=0.5)
    draw_text(frame, "DETECTED", PX, 24, 0.42, CLR_GRAY)

    if stable_letter:
        color = CLR_GREEN if confirmed else CLR_ACCENT
        (tw, _), _ = cv2.getTextSize(stable_letter, cv2.FONT_HERSHEY_DUPLEX, 4.8, 7)
        lx = CAM_W + (UI_W - tw) // 2
        cv2.putText(frame, stable_letter, (lx, 165),
                    cv2.FONT_HERSHEY_DUPLEX, 4.8, color, 7, cv2.LINE_AA)
        draw_text(frame, f"{confidence*100:.0f}%", PX, 192, 0.42, color)
    else:
        msg = "Show hand..." if not hand_detected else "Hold steady..."
        draw_text(frame, msg, PX, 110, 0.48, CLR_GRAY)

    draw_bar(frame, CAM_W+5, 202, UI_W-10, 7,
             stable_count / STABLE_THRESHOLD,
             CLR_GREEN if confirmed else CLR_ACCENT)

    # ── word ──
    word_str = "".join(word_letters)
    draw_panel(frame, CAM_W+5, 215, w-5, 300, alpha=0.5)
    draw_text(frame, "WORD", PX, 234, 0.42, CLR_GRAY)
    word_scale = max(0.65, 1.4 - max(0, len(word_str)-5) * 0.12)
    draw_text(frame, word_str if word_str else "---", PX, 290, word_scale, CLR_WHITE, 2)

    # ── Top 3 ──
    draw_panel(frame, CAM_W+5, 308, w-5, 440, alpha=0.5)
    draw_text(frame, "TOP 3", PX, 326, 0.42, CLR_GRAY)
    top3 = np.argsort(last_preds)[-3:][::-1]
    for i, idx in enumerate(top3):
        by  = 352 + i * 30
        c   = CLR_ACCENT if i == 0 else CLR_GRAY
        draw_text(frame, CLASSES[idx], PX, by, 0.6 if i == 0 else 0.48, c, 2 if i == 0 else 1)
        draw_bar(frame, PX+30, by-14, UI_W-52, 13, float(last_preds[idx]), c)
        draw_text(frame, f"{last_preds[idx]*100:.0f}%", w-45, by, 0.4, c)

    # ── Controls ──
    draw_panel(frame, CAM_W+5, 448, w-5, h-5, alpha=0.5)
    draw_text(frame, f"FPS {fps_display:.0f} | v{MODEL_VERSION}", PX, 468, 0.40, CLR_GRAY)
    draw_text(frame, "SPACE = say word", PX, 490, 0.38, CLR_GRAY)
    draw_text(frame, "C = clear | Q = quit", PX, 508, 0.38, CLR_GRAY)
    draw_text(frame, "BKSP = delete last",   PX, 526, 0.38, CLR_GRAY)

    # ── Header ──
    draw_panel(frame, 0, 0, CAM_W, 42, alpha=0.65)
    draw_text(frame, "ASL - Fuzzy Transformer v2", 14, 28, 0.7, CLR_ACCENT)

    cv2.imshow('ASL Sign Language', frame)

    key = cv2.waitKey(1) & 0xFF
    if key in (ord('q'), ord('Q')):
        break
    elif key == 8:  # BACKSPACE
        if word_letters:
            word_letters.pop()
            stable_letter = None
            stable_count  = 0
            last_added    = None
            hand_was_gone = True
    elif key in (ord('c'), ord('C')):
        word_letters.clear()
        last_added    = None
        hand_was_gone = True
        stable_letter = None
        stable_count  = 0
        pred_history.clear()
    elif key == ord(' '):
        if word_letters:
            speak("".join(word_letters), rate=0)


# ══════════════════════════════════════════
#  Exit
# ══════════════════════════════════════════
if _current_tts_proc and _current_tts_proc.poll() is None:
    _current_tts_proc.terminate()

cap.release()
landmarker.close()
cv2.destroyAllWindows()
print("Closed!")
