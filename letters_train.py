# .\env\Scripts\activate 
# python 1_extract_and_train.py


# ─────────────────────────────────────────
#  LIBRARIES
# ─────────────────────────────────────────
import os
import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
from keras import layers, models
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
import pickle
import urllib.request
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions
from mediapipe.tasks.python.core.base_options import BaseOptions

# ─────────────────────────────────────────
#  PATHES
# ─────────────────────────────────────────
TRAIN_DIR     = r"C:\Users\East-Sound\Downloads\archive (2)\ASL_Dataset\Train"
CSV_PATH      = "landmarks_v2.csv"   
MODEL_DIR     = "model"
MAX_PER_CLASS = 700              
HAND_MODEL    = "hand_landmarker.task"
MOTION_LETTERS = {'J', 'Z'}

# ─────────────────────────────────────────
#  MediaPipe
# ─────────────────────────────────────────
def download_hand_model():
    if os.path.exists(HAND_MODEL):
        print(f"{HAND_MODEL} exist")
        return
    print("Downloading hand_landmarker.task (~30MB)...")
    url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    urllib.request.urlretrieve(url, HAND_MODEL)
    print("Download complete!")


# ─────────────────────────────────────────
#  Normalize keypoints
# ─────────────────────────────────────────
def normalize_landmarks(landmarks_list):
    lms   = np.array(landmarks_list).reshape(21, 3)
    wrist = lms[0].copy()
    lms   = lms - wrist
    scale = np.max(np.abs(lms))
    if scale > 0:
        lms = lms / scale
    return lms.flatten().tolist()


# ─────────────────────────────────────────
#  Feature Engineering 
# ─────────────────────────────────────────
def compute_hand_features(lms_63):
    lms = np.array(lms_63).reshape(21, 3)

    features = list(lms.flatten())  

    TIPS = [4, 8, 12, 16, 20]
    MCP  = [2, 5, 9, 13, 17]
    PIP  = [3, 6, 10, 14, 18]

    for i in range(5):
        tip = lms[TIPS[i]]
        pip = lms[PIP[i]]
        mcp = lms[MCP[i]]
        v1  = tip - pip
        v2  = mcp - pip
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 > 1e-6 and n2 > 1e-6:
            cos_a = np.clip(np.dot(v1, v2) / (n1 * n2), -1, 1)
            features.append(float(cos_a))
        else:
            features.append(0.0)

    for i in range(5):
        for j in range(i+1, 5):
            d = np.linalg.norm(lms[TIPS[i]] - lms[TIPS[j]])
            features.append(float(d))

    for tip in TIPS:
        features.append(float(lms[tip][1]))  

    palm_center = np.mean(lms[[0, 5, 9, 13, 17]], axis=0)
    for tip in TIPS:
        features.append(float(np.linalg.norm(lms[tip] - palm_center)))

    thumb_tip   = lms[4]
    index_mcp   = lms[5]
    middle_mcp  = lms[9]
    features.append(float(thumb_tip[0] - index_mcp[0]))  
    features.append(float(thumb_tip[1] - index_mcp[1]))   
    features.append(float(thumb_tip[0] - middle_mcp[0]))  

    index_tip  = lms[8]
    middle_tip = lms[12]
    ring_tip   = lms[16]
    pinky_tip  = lms[20]
    spread_im  = float(np.linalg.norm(index_tip[:2] - middle_tip[:2]))
    spread_mr  = float(np.linalg.norm(middle_tip[:2] - ring_tip[:2]))
    spread_rp  = float(np.linalg.norm(ring_tip[:2] - pinky_tip[:2]))
    features.append(spread_im)
    features.append(spread_mr)
    features.append(spread_rp)

    thumb_extended = float(lms[4][0] - lms[2][0])
    features.append(thumb_extended)

    return np.array(features, dtype='float32')


INPUT_DIM = 63 + 5 + 10 + 5 + 5 + 3 + 3 + 1  


# ─────────────────────────────────────────
#  Augmentation on landmarks
# ─────────────────────────────────────────
def augment_landmarks(lms_63, n_aug=6, label=None):
    results = []
    lms = np.array(lms_63).reshape(21, 3)

    hard_letters = {'A', 'S', 'T', 'V', 'U', 'W', 'B', 'L', 'I', 'J', 'Z'}
    extra_noise  = 0.02 if label in hard_letters else 0.01

    for _ in range(n_aug):
        aug = lms.copy()

        angle = np.random.uniform(-20, 20) * np.pi / 180
        rot   = np.array([[np.cos(angle), -np.sin(angle)],
                           [np.sin(angle),  np.cos(angle)]])
        aug[:, :2] = aug[:, :2] @ rot.T

        angle_z = np.random.uniform(-10, 10) * np.pi / 180
        rot_z   = np.array([[np.cos(angle_z), 0, -np.sin(angle_z)],
                             [0,               1,  0],
                             [np.sin(angle_z), 0,  np.cos(angle_z)]])
        aug = aug @ rot_z.T

        aug += np.random.normal(0, extra_noise, aug.shape)

        s    = np.random.uniform(0.85, 1.15)
        aug *= s

        shear = np.random.uniform(-0.1, 0.1)
        aug[:, 0] += shear * aug[:, 1]

        wrist = aug[0].copy()
        aug   = aug - wrist
        sc    = np.max(np.abs(aug))
        if sc > 0:
            aug = aug / sc

        results.append(aug.flatten().tolist())

    return results


# ─────────────────────────────────────────
#  STEP 1: Extract keypoints
# ─────────────────────────────────────────
def extract_landmarks():
    if os.path.exists(CSV_PATH):
        print(f"{CSV_PATH} already exists, skipping extraction.")
        return

    download_hand_model()

    print("=" * 55)
    print("  STEP 1: Extract MediaPipe keypoints + Feature Engineering")
    print("=" * 55)

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=HAND_MODEL),
        num_hands=1,
        min_hand_detection_confidence=0.3,
        min_hand_presence_confidence=0.3,
        min_tracking_confidence=0.3,
        running_mode=mp_vision.RunningMode.IMAGE
    )

    dataset = []
    labels  = []

    folders = sorted(os.listdir(TRAIN_DIR))
    print(f"Available letters: {folders}\n")

    with HandLandmarker.create_from_options(options) as landmarker:
        for label in folders:
            folder_path = os.path.join(TRAIN_DIR, label)
            if not os.path.isdir(folder_path):
                continue

            count   = 0
            skipped = 0
            for img_name in os.listdir(folder_path):
                if count >= MAX_PER_CLASS:
                    break
                img_path = os.path.join(folder_path, img_name)
                image    = cv2.imread(img_path)
                if image is None:
                    continue

                detected = False
                for attempt in range(4):
                    if attempt == 0:
                        proc = image
                    elif attempt == 1:
                        proc = cv2.convertScaleAbs(image, alpha=1.5, beta=20)
                    elif attempt == 2:
                        proc = cv2.resize(image, (640, 640))
                    else:
                        g    = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                        proc = cv2.cvtColor(cv2.equalizeHist(g), cv2.COLOR_GRAY2BGR)

                    image_rgb = cv2.cvtColor(proc, cv2.COLOR_BGR2RGB)
                    mp_image  = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
                    result    = landmarker.detect(mp_image)

                    if result.hand_landmarks:
                        raw = []
                        for lm in result.hand_landmarks[0]:
                            raw.extend([lm.x, lm.y, lm.z])

                        normalized = normalize_landmarks(raw)

                        full_features = compute_hand_features(normalized)
                        dataset.append(full_features.tolist())
                        labels.append(label)
                        count += 1
                        detected = True

                        n_aug = 6 if label in {'A','S','T','V','U','W','B','L','I'} else 3
                        for aug_lms in augment_landmarks(normalized, n_aug=n_aug, label=label):
                            aug_feats = compute_hand_features(aug_lms)
                            dataset.append(aug_feats.tolist())
                            labels.append(label)
                        break

                if not detected:
                    skipped += 1

            print(f"  {label}: {count} images (+ augmented) | Skipped: {skipped}")

    if not dataset:
        print("No keypoints were extracted! Check the path.")
        exit()

    df = pd.DataFrame(dataset)
    df['label'] = labels
    df.to_csv(CSV_PATH, index=False)
    print(f"\n Saved {len(dataset)} rows to {CSV_PATH}")
    print(f"   (Each row = {INPUT_DIM} features)")


# ─────────────────────────────────────────
#  Fuzzy Layer — Generalized Bell (GBell)
# ─────────────────────────────────────────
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


# ─────────────────────────────────────────
#  Positional Encoding
# ─────────────────────────────────────────
class PositionalEncoding(layers.Layer):
    def __init__(self, seq_len, d_model, **kwargs):
        super().__init__(**kwargs)
        self.seq_len = seq_len
        self.d_model = d_model
        pe = np.zeros((seq_len, d_model))
        for pos in range(seq_len):
            for i in range(0, d_model, 2):
                pe[pos, i]   = np.sin(pos / 10000 ** (2*i / d_model))
                if i+1 < d_model:
                    pe[pos, i+1] = np.cos(pos / 10000 ** (2*i / d_model))
        self.pe = tf.constant(pe[np.newaxis, :, :], dtype=tf.float32)

    def call(self, x):
        return x + self.pe

    def get_config(self):
        cfg = super().get_config()
        cfg.update({'seq_len': self.seq_len, 'd_model': self.d_model})
        return cfg


# ─────────────────────────────────────────
#  Transformer Block
# ─────────────────────────────────────────
class TransformerBlock(layers.Layer):
    def __init__(self, d_model, num_heads, ff_dim, dropout_rate=0.1, **kwargs):
        super().__init__(**kwargs)
        self.attn  = layers.MultiHeadAttention(num_heads=num_heads, key_dim=d_model // num_heads)
        self.ff1   = layers.Dense(ff_dim,   activation='gelu')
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


# ─────────────────────────────────────────
#  Focal Loss
# ─────────────────────────────────────────
class FocalLoss(tf.keras.losses.Loss):
    def __init__(self, gamma=2.0, alpha=0.25, **kwargs):
        super().__init__(**kwargs)
        self.gamma = gamma
        self.alpha = alpha

    def call(self, y_true, y_pred):
        y_pred  = tf.clip_by_value(y_pred, 1e-7, 1 - 1e-7)
        n_cls   = tf.shape(y_pred)[-1]
        y_oh    = tf.one_hot(tf.cast(y_true, tf.int32), n_cls)
        ce      = -tf.reduce_sum(y_oh * tf.math.log(y_pred), axis=-1)
        p_t     = tf.reduce_sum(y_oh * y_pred, axis=-1)
        focal_w = self.alpha * tf.pow(1 - p_t, self.gamma)
        return tf.reduce_mean(focal_w * ce)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({'gamma': self.gamma, 'alpha': self.alpha})
        return cfg


# ─────────────────────────────────────────
#  model construction
# ─────────────────────────────────────────
def build_fuzzy_transformer(input_dim, num_classes,
                             d_model=128, num_heads=8,
                             ff_dim=256, num_blocks=4,
                             dropout_rate=0.1):
    inputs = layers.Input(shape=(input_dim,))
    x      = layers.BatchNormalization()(inputs)

    x = FuzzyLayer(21 * d_model)(x)
    x = layers.Reshape((21, d_model))(x)
    x = PositionalEncoding(seq_len=21, d_model=d_model)(x)
    x = layers.Dropout(dropout_rate)(x)

    for i in range(num_blocks):
        x = TransformerBlock(d_model=d_model, num_heads=num_heads,
                             ff_dim=ff_dim, dropout_rate=dropout_rate,
                             name=f'transformer_block_{i}')(x)

    x = layers.GlobalAveragePooling1D()(x)

    x = layers.Dense(512, activation='gelu')(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(256, activation='gelu')(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation='gelu')(x)
    x = layers.Dropout(0.2)(x)

    outputs = layers.Dense(num_classes, activation='softmax')(x)
    return models.Model(inputs, outputs, name='FuzzyTransformer_ASL_v2')


# ─────────────────────────────────────────
#  Test-Time Augmentation
# ─────────────────────────────────────────
def augment_for_tta(lms_95, n_aug=4):
    results = []
    lms_63 = lms_95[:63]
    for aug_lms in augment_landmarks(lms_63, n_aug=n_aug, label=None):
        aug_feats = compute_hand_features(aug_lms)
        results.append(aug_feats)
    return results


def predict_with_tta(model, landmarks_95, n_tta=5):
    preds = []
    inp   = np.array([landmarks_95], dtype='float32')
    preds.append(model.predict(inp, verbose=0)[0])

    for aug_feat in augment_for_tta(landmarks_95, n_aug=n_tta-1):
        inp = np.array([aug_feat], dtype='float32')
        preds.append(model.predict(inp, verbose=0)[0])

    return np.mean(preds, axis=0)


# ─────────────────────────────────────────
#  Warmup + Cosine Decay
# ─────────────────────────────────────────
class WarmupCosineDecay(tf.keras.optimizers.schedules.LearningRateSchedule):
    def __init__(self, initial_lr, warmup_steps, total_steps):
        super().__init__()
        self.initial_lr   = initial_lr
        self.warmup_steps = warmup_steps
        self.total_steps  = total_steps

    def __call__(self, step):
        step      = tf.cast(step, tf.float32)
        warmup    = self.initial_lr * (step / self.warmup_steps)
        cos_decay = self.initial_lr * 0.5 * (
            1 + tf.cos(np.pi * (step - self.warmup_steps) /
                       (self.total_steps - self.warmup_steps)))
        return tf.where(step < self.warmup_steps, warmup, cos_decay)

    def get_config(self):
        return {'initial_lr': self.initial_lr,
                'warmup_steps': self.warmup_steps,
                'total_steps': self.total_steps}


# ─────────────────────────────────────────
#  STEP 2: Training
# ─────────────────────────────────────────
def train_model():
    print("\n" + "=" * 55)
    print("  STEP 2: Training Fuzzy Transformer (IMPROVED)")
    print("=" * 55)

    model_path = f'{MODEL_DIR}/sign_model.h5'
    if os.path.exists(model_path):
        ans = input("\n Model already exists! Do you want to retrain from scratch? (y/n): ").strip().lower()
        if ans != 'y':
            df      = pd.read_csv(CSV_PATH)
            y       = df.iloc[:, -1].values
            encoder = LabelEncoder()
            encoder.fit_transform(y)
            os.makedirs(MODEL_DIR, exist_ok=True)
            with open(f'{MODEL_DIR}/label_encoder.pkl', 'wb') as f:
                pickle.dump(encoder, f)
            with open(f'{MODEL_DIR}/config.pkl', 'wb') as f:
                pickle.dump({'normalized': True, 'input_dim': INPUT_DIM, 'tta': True,
                             'version': 2}, f)
            print("Encoder and config saved — run python 2_camera.py")
            return

    df  = pd.read_csv(CSV_PATH)
    X   = df.iloc[:, :-1].values.astype('float32')
    y   = df.iloc[:, -1].values

    print(f"Number of samples: {len(X)}")
    print(f"Number of features per sample: {X.shape[1]}")

    encoder     = LabelEncoder()
    y_enc       = encoder.fit_transform(y)
    num_classes = len(encoder.classes_)
    print(f"Classes ({num_classes}): {list(encoder.classes_)}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=0.2, random_state=42, stratify=y_enc)

    class_weights = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(y_enc),
        y=y_enc
    )
    hard_boost = {'A', 'S', 'T', 'J', 'Z', 'V', 'W', 'L', 'I'}
    cw_dict = {}
    for idx, cls_name in enumerate(encoder.classes_):
        w = class_weights[idx]
        if cls_name in hard_boost:
            w *= 1.5  
        cw_dict[idx] = w
    print("\nClass Weights:")
    for idx, cls_name in enumerate(encoder.classes_):
        print(f"   {cls_name}: {cw_dict[idx]:.3f}")

    model = build_fuzzy_transformer(
        input_dim=INPUT_DIM,
        num_classes=num_classes,
        d_model=128,
        num_heads=8,
        ff_dim=256,
        num_blocks=4,      
        dropout_rate=0.1
    )
    model.summary()

    
    EPOCHS       = 120
    BATCH_SIZE   = 64  
    total_steps  = (len(X_train) // BATCH_SIZE) * EPOCHS
    warmup_steps = total_steps // 10

    lr_schedule = WarmupCosineDecay(
        initial_lr=1e-3,
        warmup_steps=warmup_steps,
        total_steps=total_steps
    )

    model.compile(
        optimizer=tf.keras.optimizers.AdamW(
            learning_rate=lr_schedule,
            weight_decay=1e-4
        ),
        loss=FocalLoss(gamma=2.5, alpha=0.25),  
        metrics=['accuracy']
    )

    os.makedirs(MODEL_DIR, exist_ok=True)

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            f'{MODEL_DIR}/sign_model.h5',
            save_best_only=True,
            monitor='val_accuracy',
            verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            patience=25,
            restore_best_weights=True,
            verbose=1
        ),
    ]

    print("\nTraining started (Fuzzy Transformer v2 - Improved)...")
    history = model.fit(
        X_train, y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_data=(X_test, y_test),
        callbacks=callbacks,
        class_weight=cw_dict,  
        verbose=1
    )

    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\nTest Accuracy: {acc*100:.2f}%")

    from sklearn.metrics import classification_report, confusion_matrix
    y_pred_all = model.predict(X_test, verbose=0)
    y_pred_cls = np.argmax(y_pred_all, axis=1)
    print("\nClassification Report (Difficult letters):")
    target_letters = [i for i, c in enumerate(encoder.classes_)
                      if c in {'A','S','T','J','Z','V','U','W','B','L','I'}]
    target_names   = [encoder.classes_[i] for i in target_letters]
    print(classification_report(
        y_test, y_pred_cls,
        labels=target_letters,
        target_names=target_names
    ))

    # training history
    history_data = {
        'accuracy':     history.history.get('accuracy', []),
        'val_accuracy': history.history.get('val_accuracy', []),
        'loss':         history.history.get('loss', []),
        'val_loss':     history.history.get('val_loss', []),
        'epochs_ran':   len(history.history.get('accuracy', [])),
        'test_accuracy': float(acc),
        'test_loss':     float(loss),
    }
    with open(f'{MODEL_DIR}/training_history.pkl', 'wb') as f:
        pickle.dump(history_data, f)
    print(f"Training history saved at: {MODEL_DIR}/training_history.pkl")

    with open(f'{MODEL_DIR}/label_encoder.pkl', 'wb') as f:
        pickle.dump(encoder, f)
    with open(f'{MODEL_DIR}/config.pkl', 'wb') as f:
        pickle.dump({'normalized': True, 'input_dim': INPUT_DIM, 'tta': True,
                     'version': 2}, f)

    print(f"\nModel saved at: {MODEL_DIR}/sign_model.h5")
    print("Done! Run: python 2_camera.py")


if __name__ == '__main__':
    extract_landmarks()
    train_model()
