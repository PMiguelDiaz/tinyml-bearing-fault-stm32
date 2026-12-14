# %% [markdown]
# # Notebook 04 — 1D CNN for Vibration Anomaly Detection
#
# **Goal:** Train a compact 1D CNN binary discriminator on raw CWRU vibration
# windows for STM32 deployment. Compare against the classical baselines from
# Notebook 03 on identical splits.
#
# **Framing.** Following the project's anomaly detection paradigm, the CNN is
# trained *primarily* on normal data with a small fault calibration set used
# only to learn a usable decision boundary — it is not a supervised multi-class
# classifier. A binary discriminator framing was chosen over a fully
# unsupervised distance-based approach for deployment tractability on the
# STM32 (single sigmoid output → clean int8 quantization, no post-processing).
# A fully unsupervised distance-based scoring approach is left as future work.
#
# **Outputs:**
# - `models/cnn_float.keras` — full-precision trained model
# - `models/cnn_int8.tflite` — quantized model for STM32 deployment
# - `results/cnn_metrics.json` — F1 / ROC-AUC / PR-AUC / per-fault rates
# - `results/cnn_*.png` — training curves, confusion matrix, ROC, PR

# %% Imports
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from tensorflow import keras
from tensorflow.keras import layers

# %% Config — must match Notebook 03 for fair comparison
# Run from the project root:  python training/04_cnn_anomaly.py
ROOT       = Path.cwd()
DATA_DIR   = ROOT / 'data'
MODEL_DIR  = ROOT / 'models'
RESULT_DIR = ROOT / 'results'
MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

NORMAL_LABEL         = 'Normal'   # confirmed string in y_labels.npy
RANDOM_STATE         = 42
TEST_NORMAL_FRACTION = 0.30       # 30% of normals held out for testing
VAL_NORMAL_FRACTION  = 0.20       # of remaining 70%, 20% → validation

# CNN-specific: how much of the fault data the CNN gets to "see" during
# training. The rest is held out for honest test evaluation. Small fraction
# preserves the "primarily on normal" framing.
CALIB_FAULT_FRACTION = 0.10       # 10% of faults → training set for boundary calibration

EPOCHS      = 30
BATCH_SIZE  = 64
LR          = 1e-3

tf.random.set_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)

print(f"Project root : {ROOT}")
print(f"Data dir     : {DATA_DIR}")
print(f"TF version   : {tf.__version__}")

# %% Load data — raw windows this time, not hand-crafted features
X_raw    = np.load(DATA_DIR / 'X_raw.npy')          # shape: (N, 1024)
y_labels = np.load(DATA_DIR / 'y_labels.npy', allow_pickle=True)

assert len(X_raw) == len(y_labels), "X_raw and y_labels length mismatch"

print(f"X_raw    : {X_raw.shape}")
print(f"y_labels : {y_labels.shape}")
print(f"Unique   : {np.unique(y_labels).tolist()}")

# %% Anomaly-oriented split
# Train : all training-set normals + small fraction of faults (calibration)
# Val   : held-out normals + half of remaining faults
# Test  : held-out normals + other half of remaining faults
is_normal = (y_labels == NORMAL_LABEL)
assert is_normal.sum() > 0, f"No samples matched label '{NORMAL_LABEL}'"

normal_idx = np.where(is_normal)[0]
fault_idx  = np.where(~is_normal)[0]

print(f"Normal samples : {len(normal_idx)}")
print(f"Fault  samples : {len(fault_idx)}")

# 1) Normals: split (train+val) vs test, then train vs val
normal_trainval_idx, normal_test_idx = train_test_split(
    normal_idx, test_size=TEST_NORMAL_FRACTION, random_state=RANDOM_STATE,
)
normal_train_idx, normal_val_idx = train_test_split(
    normal_trainval_idx, test_size=VAL_NORMAL_FRACTION, random_state=RANDOM_STATE,
)

# 2) Faults: peel off small calibration slice, then split rest 50/50 val/test
fault_calib_idx, fault_eval_idx = train_test_split(
    fault_idx, test_size=(1 - CALIB_FAULT_FRACTION), random_state=RANDOM_STATE,
    stratify=y_labels[fault_idx],
)
fault_val_idx, fault_test_idx = train_test_split(
    fault_eval_idx, test_size=0.5, random_state=RANDOM_STATE,
    stratify=y_labels[fault_eval_idx],
)

# 3) Assemble
train_idx = np.concatenate([normal_train_idx, fault_calib_idx])
val_idx   = np.concatenate([normal_val_idx,   fault_val_idx])
test_idx  = np.concatenate([normal_test_idx,  fault_test_idx])

X_train = X_raw[train_idx][..., np.newaxis]   # (N, 1024, 1) for Conv1D
X_val   = X_raw[val_idx][..., np.newaxis]
X_test  = X_raw[test_idx][..., np.newaxis]

# Binary labels (0 = normal, 1 = anomaly)
y_train = (y_labels[train_idx] != NORMAL_LABEL).astype(int)
y_val   = (y_labels[val_idx]   != NORMAL_LABEL).astype(int)
y_test  = (y_labels[test_idx]  != NORMAL_LABEL).astype(int)
y_test_str = y_labels[test_idx]                # for per-fault analysis

print(f"\nTrain : X={X_train.shape}  y_anom={y_train.sum()}/{len(y_train)}")
print(f"Val   : X={X_val.shape}    y_anom={y_val.sum()}/{len(y_val)}")
print(f"Test  : X={X_test.shape}   y_anom={y_test.sum()}/{len(y_test)}")

# %% Standardize per-window (zero mean, unit variance)
# Fit scaler stats on TRAINING NORMALS ONLY → no leakage from faults
train_normal_mask = (y_train == 0)
mu    = X_train[train_normal_mask].mean()
sigma = X_train[train_normal_mask].std()
print(f"\nTrain-normal mean: {mu:.4f}  std: {sigma:.4f}")

X_train = (X_train - mu) / sigma
X_val   = (X_val   - mu) / sigma
X_test  = (X_test  - mu) / sigma

# Save scaler stats — STM32 firmware will need these to preprocess live signal
np.savez(MODEL_DIR / 'cnn_scaler.npz', mu=mu, sigma=sigma)

# %% Class weights — normals heavily dominate, weight to counter
n_neg = (y_train == 0).sum()
n_pos = (y_train == 1).sum()
class_weight = {
    0: (n_neg + n_pos) / (2 * n_neg),
    1: (n_neg + n_pos) / (2 * n_pos),
}
print(f"Class weights: {class_weight}")

# %% Architecture — compact 1D CNN sized for STM32F446RE
def build_cnn(input_len: int = 1024) -> keras.Model:
    """Compact 1D CNN: large early kernels capture periodic fault signatures."""
    inputs = keras.Input(shape=(input_len, 1), name='vibration')
    x = layers.Conv1D(16, kernel_size=64, strides=4, padding='same')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling1D(4)(x)

    x = layers.Conv1D(32, kernel_size=16, strides=2, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling1D(4)(x)

    x = layers.Conv1D(64, kernel_size=8, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.GlobalAveragePooling1D()(x)

    x = layers.Dense(32, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation='sigmoid', name='anomaly_score')(x)

    return keras.Model(inputs, outputs, name='cnn_anomaly')

model = build_cnn(input_len=X_train.shape[1])
model.compile(
    optimizer=keras.optimizers.Adam(LR),
    loss='binary_crossentropy',
    metrics=['accuracy', keras.metrics.AUC(name='auc'),
             keras.metrics.Precision(name='precision'),
             keras.metrics.Recall(name='recall')],
)
model.summary()

# %% Train
callbacks = [
    keras.callbacks.EarlyStopping(monitor='val_auc', mode='max',
                                  patience=6, restore_best_weights=True),
    keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                                      patience=3, min_lr=1e-5),
]

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    class_weight=class_weight,
    callbacks=callbacks,
    verbose=2,
)

# %% Training curves
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(history.history['loss'],     label='train')
axes[0].plot(history.history['val_loss'], label='val')
axes[0].set_title('Loss');  axes[0].set_xlabel('epoch'); axes[0].legend(); axes[0].grid(alpha=0.3)
axes[1].plot(history.history['auc'],     label='train')
axes[1].plot(history.history['val_auc'], label='val')
axes[1].set_title('AUC');   axes[1].set_xlabel('epoch'); axes[1].legend(); axes[1].grid(alpha=0.3)
plt.tight_layout()
plt.savefig(RESULT_DIR / 'cnn_training_curves.png', dpi=150)
plt.show()

# %% Threshold selection — sweep on validation, pick best F1
val_scores = model.predict(X_val, batch_size=BATCH_SIZE, verbose=0).ravel()
prec, rec, thresh = precision_recall_curve(y_val, val_scores)
# precision_recall_curve returns thresh of length len(prec) - 1
f1s = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
best = int(np.argmax(f1s))
best_threshold = float(thresh[best])
print(f"\nBest threshold on val: {best_threshold:.4f}  "
      f"(val F1 = {f1s[best]:.4f})")

# %% Test evaluation
test_scores = model.predict(X_test, batch_size=BATCH_SIZE, verbose=0).ravel()
test_pred   = (test_scores >= best_threshold).astype(int)

f1     = f1_score(y_test, test_pred)
roc    = roc_auc_score(y_test, test_scores)
pr_auc = average_precision_score(y_test, test_scores)

print(f"\n=== Test metrics ===")
print(f"F1       : {f1:.4f}")
print(f"ROC-AUC  : {roc:.4f}")
print(f"PR-AUC   : {pr_auc:.4f}")

# %% Per-fault-type detection rates
fault_types = sorted(set(y_test_str) - {NORMAL_LABEL})
per_fault = {}
for ft in fault_types:
    mask = (y_test_str == ft)
    if mask.sum() == 0:
        continue
    detected = test_pred[mask].sum()
    per_fault[ft] = float(detected / mask.sum())
    print(f"{ft:>8s}: {detected}/{mask.sum()} = {per_fault[ft]:.3f}")

# False alarm rate on normals
normal_mask = (y_test == 0)
far = float(test_pred[normal_mask].sum() / normal_mask.sum())
print(f"\nFalse alarm rate (normal → flagged): {far:.4f}")

# %% Confusion matrix
cm = confusion_matrix(y_test, test_pred)
fig, ax = plt.subplots(figsize=(4, 4))
im = ax.imshow(cm, cmap='Blues')
ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
ax.set_xticklabels(['Normal', 'Anomaly'])
ax.set_yticklabels(['Normal', 'Anomaly'])
ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
ax.set_title('CNN — Confusion Matrix')
for i in range(2):
    for j in range(2):
        ax.text(j, i, cm[i, j], ha='center', va='center',
                color='white' if cm[i, j] > cm.max() / 2 else 'black')
plt.tight_layout()
plt.savefig(RESULT_DIR / 'cnn_confusion_matrix.png', dpi=150)
plt.show()

# %% ROC and PR curves
fpr, tpr, _ = roc_curve(y_test, test_scores)
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(fpr, tpr, label=f'AUC = {roc:.3f}')
axes[0].plot([0, 1], [0, 1], 'k--', alpha=0.4)
axes[0].set_xlabel('FPR'); axes[0].set_ylabel('TPR')
axes[0].set_title('ROC'); axes[0].legend(); axes[0].grid(alpha=0.3)

prec_t, rec_t, _ = precision_recall_curve(y_test, test_scores)
axes[1].plot(rec_t, prec_t, label=f'AP = {pr_auc:.3f}')
axes[1].set_xlabel('Recall'); axes[1].set_ylabel('Precision')
axes[1].set_title('Precision-Recall'); axes[1].legend(); axes[1].grid(alpha=0.3)
plt.tight_layout()
plt.savefig(RESULT_DIR / 'cnn_roc_pr.png', dpi=150)
plt.show()

# %% Save float model
float_path = MODEL_DIR / 'cnn_float.keras'
model.save(float_path)
float_size_kb = os.path.getsize(float_path) / 1024
print(f"\nFloat model saved: {float_path}  ({float_size_kb:.1f} KB)")

# %% Quantize to int8 TFLite for STM32 deployment
# The representative dataset is used only to estimate activation ranges.
# It MUST include fault windows as well as normals: calibrating on normals
# only collapsed the int8 output into a narrow band around the threshold
# (ROC-AUC stayed 1.0, F1 dropped to 0). See README "Calibration-set bug".
def representative_dataset():
    # Mix normals AND faults so the converter sees the full activation range
    rep_normals = X_train[y_train == 0]
    rep_faults  = X_train[y_train == 1]
    n_each = min(100, len(rep_normals), len(rep_faults))
    rng = np.random.default_rng(RANDOM_STATE)
    norm_idx = rng.choice(len(rep_normals), n_each, replace=False)
    flt_idx  = rng.choice(len(rep_faults),  n_each, replace=False)
    for i in norm_idx:
        yield [rep_normals[i:i+1].astype(np.float32)]
    for i in flt_idx:
        yield [rep_faults[i:i+1].astype(np.float32)]

converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_dataset
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type  = tf.int8
converter.inference_output_type = tf.int8
tflite_model = converter.convert()

tflite_path = MODEL_DIR / 'cnn_int8.tflite'
with open(tflite_path, 'wb') as f:
    f.write(tflite_model)
tflite_size_kb = os.path.getsize(tflite_path) / 1024
print(f"Int8 model  saved: {tflite_path}  ({tflite_size_kb:.1f} KB)")
print(f"Size reduction   : {float_size_kb / tflite_size_kb:.2f}×")

# %% Verify quantized model accuracy didn't collapse
interpreter = tf.lite.Interpreter(model_content=tflite_model)
interpreter.allocate_tensors()
in_det  = interpreter.get_input_details()[0]
out_det = interpreter.get_output_details()[0]
in_scale,  in_zp  = in_det['quantization']
out_scale, out_zp = out_det['quantization']

quant_scores = np.zeros(len(X_test))
for i in range(len(X_test)):
    x_q = np.round(X_test[i:i+1] / in_scale + in_zp).astype(np.int8)
    interpreter.set_tensor(in_det['index'], x_q)
    interpreter.invoke()
    # Widen to int32 before subtracting the zero point (int8 - int8 overflows)
    y_q = interpreter.get_tensor(out_det['index'])[0, 0].astype(np.int32)
    quant_scores[i] = (y_q - int(out_zp)) * out_scale

# Diagnostic: int8 scores should span the same range as the float scores
print(f"\n--- Quant diagnostic ---")
print(f"in_scale={in_scale}, in_zp={in_zp}")
print(f"out_scale={out_scale}, out_zp={out_zp}")
print(f"out_dtype={out_det['dtype']}")
print(f"quant_scores: min={quant_scores.min():.4f}, max={quant_scores.max():.4f}, mean={quant_scores.mean():.4f}")
# Compare to float scores on same samples
print(f"float test_scores: min={test_scores.min():.4f}, max={test_scores.max():.4f}, mean={test_scores.mean():.4f}")
# Look at first 5 normals and first 5 anomalies
normal_test_mask = (y_test == 0)
anom_test_mask = (y_test == 1)
print(f"First 5 quant scores on NORMALS: {quant_scores[normal_test_mask][:5]}")
print(f"First 5 quant scores on ANOMALIES: {quant_scores[anom_test_mask][:5]}")
print(f"First 5 float scores on NORMALS: {test_scores[normal_test_mask][:5]}")
print(f"First 5 float scores on ANOMALIES: {test_scores[anom_test_mask][:5]}")

quant_pred = (quant_scores >= best_threshold).astype(int)
quant_f1   = f1_score(y_test, quant_pred)
quant_roc  = roc_auc_score(y_test, quant_scores)
print(f"\nQuantized test F1      : {quant_f1:.4f}  (Δ = {quant_f1 - f1:+.4f})")
print(f"Quantized test ROC-AUC : {quant_roc:.4f}  (Δ = {quant_roc - roc:+.4f})")

# %% Persist all metrics
metrics = {
    'model'            : 'cnn_1d',
    'threshold'        : best_threshold,
    'float': {
        'f1'      : float(f1),
        'roc_auc' : float(roc),
        'pr_auc'  : float(pr_auc),
        'far'     : far,
        'per_fault_detection_rate': per_fault,
        'size_kb' : float_size_kb,
    },
    'int8': {
        'f1'      : float(quant_f1),
        'roc_auc' : float(quant_roc),
        'size_kb' : tflite_size_kb,
        'compression_ratio': float_size_kb / tflite_size_kb,
    },
    'training': {
        'epochs_run'  : len(history.history['loss']),
        'final_lr'    : float(model.optimizer.learning_rate.numpy()),
        'class_weight': class_weight,
    },
}
with open(RESULT_DIR / 'cnn_metrics.json', 'w') as f:
    json.dump(metrics, f, indent=2)
print(f"\nMetrics saved to {RESULT_DIR / 'cnn_metrics.json'}")
print("\nDone. Next: Notebook 05 (Autoencoder) → then STM32 deployment.")
