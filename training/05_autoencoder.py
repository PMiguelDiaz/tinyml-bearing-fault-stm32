# %% [markdown]
# # Notebook 05 — 1D Convolutional Autoencoder for Vibration Anomaly Detection
#
# **Goal:** Train a symmetric 1D convolutional autoencoder *exclusively* on normal
# CWRU vibration windows. Use per-window reconstruction error (MSE) as the
# anomaly score. Threshold on validation, evaluate on the held-out test set,
# and report metrics on the same split used by Notebooks 03 and 04.
#
# **Framing.** This is the methodologically purest model in the project. The
# autoencoder is trained ONLY on normal windows — no fault calibration, no
# binary labels in training. It learns a compact representation of healthy
# vibration and reconstructs unseen normal windows well; faulted windows
# project poorly through the bottleneck and produce large reconstruction
# errors. This contrasts with the binary discriminator framing of the CNN
# (Notebook 04), which uses a small fault calibration set, and with the
# classical methods (Notebook 03), which depend on hand-engineered features.
#
# **Role in the project:** Host-side baseline only. The CNN is the deployment
# candidate; the autoencoder is included to complete the comparison story.
# No quantization step in this notebook.
#
# **Outputs:**
# - `models/autoencoder.keras` — trained model
# - `results/ae_metrics.json` — F1 / ROC-AUC / PR-AUC / per-fault rates
# - `results/ae_*.png` — training curves, error histogram, confusion matrix, ROC, PR

# %% Imports
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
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

# %% Config — must match Notebooks 03 and 04 for fair comparison
# Run from the project root:  python training/05_autoencoder.py
ROOT       = Path.cwd()
DATA_DIR   = ROOT / 'data'
MODEL_DIR  = ROOT / 'models'
RESULT_DIR = ROOT / 'results'
MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

NORMAL_LABEL         = 'Normal'   # confirmed string in y_labels.npy
RANDOM_STATE         = 42
TEST_NORMAL_FRACTION = 0.30       # 30% of normals → test
VAL_NORMAL_FRACTION  = 0.20       # of remaining 70%, 20% → validation
# NOTE: no CALIB_FAULT_FRACTION — autoencoder never sees faults during training.

EPOCHS      = 100
BATCH_SIZE  = 32
LR          = 1e-3
LATENT_DIM  = 16

tf.random.set_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)

print(f"Project root : {ROOT}")
print(f"Data dir     : {DATA_DIR}")
print(f"TF version   : {tf.__version__}")

# %% Load data
X_raw    = np.load(DATA_DIR / 'X_raw.npy')          # shape: (N, 1024)
y_labels = np.load(DATA_DIR / 'y_labels.npy', allow_pickle=True)

assert len(X_raw) == len(y_labels), "X_raw and y_labels length mismatch"

print(f"X_raw    : {X_raw.shape}")
print(f"y_labels : {y_labels.shape}")
print(f"Unique   : {np.unique(y_labels).tolist()}")

# %% Anomaly-oriented split — normals only in training, faults split 50/50 val/test
is_normal = (y_labels == NORMAL_LABEL)
assert is_normal.sum() > 0, f"No samples matched label '{NORMAL_LABEL}'"

normal_idx = np.where(is_normal)[0]
fault_idx  = np.where(~is_normal)[0]

print(f"Normal samples : {len(normal_idx)}")
print(f"Fault  samples : {len(fault_idx)}")

# Normals: split (train+val) vs test, then train vs val
normal_trainval_idx, normal_test_idx = train_test_split(
    normal_idx, test_size=TEST_NORMAL_FRACTION, random_state=RANDOM_STATE,
)
normal_train_idx, normal_val_idx = train_test_split(
    normal_trainval_idx, test_size=VAL_NORMAL_FRACTION, random_state=RANDOM_STATE,
)

# Faults: 50/50 val/test, stratified by fault label
fault_val_idx, fault_test_idx = train_test_split(
    fault_idx, test_size=0.5, random_state=RANDOM_STATE,
    stratify=y_labels[fault_idx],
)

# Training set: NORMALS ONLY (purest anomaly detection framing)
train_idx = normal_train_idx
val_idx   = np.concatenate([normal_val_idx, fault_val_idx])
test_idx  = np.concatenate([normal_test_idx, fault_test_idx])

X_train = X_raw[train_idx][..., np.newaxis]
X_val   = X_raw[val_idx][..., np.newaxis]
X_test  = X_raw[test_idx][..., np.newaxis]

# Labels for evaluation only (autoencoder doesn't see them in training)
y_val   = (y_labels[val_idx]  != NORMAL_LABEL).astype(int)
y_test  = (y_labels[test_idx] != NORMAL_LABEL).astype(int)
y_test_str = y_labels[test_idx]

print(f"\nTrain (normal only)        : X={X_train.shape}")
print(f"Val   (normal + faults)    : X={X_val.shape}    anomalies={y_val.sum()}/{len(y_val)}")
print(f"Test  (normal + faults)    : X={X_test.shape}   anomalies={y_test.sum()}/{len(y_test)}")

# %% Standardize using training-normal statistics
mu    = X_train.mean()
sigma = X_train.std()
print(f"\nTrain-normal mean: {mu:.4f}  std: {sigma:.4f}")

X_train = (X_train - mu) / sigma
X_val   = (X_val   - mu) / sigma
X_test  = (X_test  - mu) / sigma

np.savez(MODEL_DIR / 'autoencoder_scaler.npz', mu=mu, sigma=sigma)

# %% Architecture — symmetric 1D conv autoencoder
# Encoder mirrors the Notebook 04 CNN structure for consistency.
# Decoder uses Conv1DTranspose to invert the spatial reductions.
def build_autoencoder(input_len: int = 1024, latent_dim: int = 16) -> keras.Model:
    # --- Encoder ---
    inputs = keras.Input(shape=(input_len, 1), name='vibration')
    # 1024 → 256
    x = layers.Conv1D(16, kernel_size=64, strides=4, padding='same')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    # 256 → 64
    x = layers.Conv1D(32, kernel_size=16, strides=4, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    # 64 → 16
    x = layers.Conv1D(64, kernel_size=8, strides=4, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    # Bottleneck: flatten → dense → dense back
    shape_before_flatten = x.shape[1:]   # (16, 64)
    x = layers.Flatten()(x)
    latent = layers.Dense(latent_dim, activation='relu', name='latent')(x)
    x = layers.Dense(int(np.prod(shape_before_flatten)), activation='relu')(latent)
    x = layers.Reshape(shape_before_flatten)(x)

    # --- Decoder (mirror of encoder) ---
    # 16 → 64
    x = layers.Conv1DTranspose(64, kernel_size=8, strides=4, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    # 64 → 256
    x = layers.Conv1DTranspose(32, kernel_size=16, strides=4, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    # 256 → 1024
    x = layers.Conv1DTranspose(16, kernel_size=64, strides=4, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    # Final 1×1 conv → single channel reconstruction (no activation)
    outputs = layers.Conv1D(1, kernel_size=1, padding='same', name='reconstruction')(x)

    return keras.Model(inputs, outputs, name='autoencoder')

model = build_autoencoder(input_len=X_train.shape[1], latent_dim=LATENT_DIM)
model.compile(
    optimizer=keras.optimizers.Adam(LR),
    loss='mse',
    metrics=['mae'],
)
model.summary()

# %% Train — autoencoder fits X to itself; never sees fault windows
callbacks = [
    keras.callbacks.EarlyStopping(monitor='val_loss', mode='min',
                                  patience=10, restore_best_weights=True),
    keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                                      patience=5, min_lr=1e-5),
]

# IMPORTANT: validate against training NORMALS only (not the val set, which
# contains faults). Reconstruction loss on faults is meaningfully higher and
# would confuse EarlyStopping. Carve a small slice of training normals for
# this purpose.
val_split_idx = int(0.85 * len(X_train))
X_train_fit  = X_train[:val_split_idx]
X_train_eval = X_train[val_split_idx:]

history = model.fit(
    X_train_fit, X_train_fit,
    validation_data=(X_train_eval, X_train_eval),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=callbacks,
    verbose=2,
)

# %% Training curves
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(history.history['loss'],     label='train')
axes[0].plot(history.history['val_loss'], label='val')
axes[0].set_title('Reconstruction Loss (MSE)'); axes[0].set_xlabel('epoch')
axes[0].legend(); axes[0].grid(alpha=0.3); axes[0].set_yscale('log')
axes[1].plot(history.history['mae'],     label='train')
axes[1].plot(history.history['val_mae'], label='val')
axes[1].set_title('MAE'); axes[1].set_xlabel('epoch')
axes[1].legend(); axes[1].grid(alpha=0.3)
plt.tight_layout()
plt.savefig(RESULT_DIR / 'ae_training_curves.png', dpi=150)
plt.show()

# %% Compute reconstruction error per window (anomaly score)
def reconstruction_mse(model, X):
    """Per-window MSE between input and reconstruction."""
    X_hat = model.predict(X, batch_size=BATCH_SIZE, verbose=0)
    # Mean squared error per sample, averaged across the time axis and channel
    return np.mean((X - X_hat) ** 2, axis=(1, 2))

val_scores  = reconstruction_mse(model, X_val)
test_scores = reconstruction_mse(model, X_test)

# Quick sanity check — error should be much higher for faults than normals
print(f"\nVal  normal  MSE: mean={val_scores[y_val == 0].mean():.5f}  "
      f"std={val_scores[y_val == 0].std():.5f}")
print(f"Val  fault   MSE: mean={val_scores[y_val == 1].mean():.5f}  "
      f"std={val_scores[y_val == 1].std():.5f}")

# %% Reconstruction-error histogram (val set)
fig, ax = plt.subplots(figsize=(7, 4))
bins = np.linspace(0, np.percentile(val_scores, 99), 60)
ax.hist(val_scores[y_val == 0], bins=bins, alpha=0.6, label='Normal')
ax.hist(val_scores[y_val == 1], bins=bins, alpha=0.6, label='Anomaly')
ax.set_xlabel('Reconstruction MSE'); ax.set_ylabel('Count')
ax.set_title('Validation reconstruction error by class')
ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(RESULT_DIR / 'ae_error_histogram.png', dpi=150)
plt.show()

# %% Threshold selection — sweep on validation, pick best F1
prec, rec, thresh = precision_recall_curve(y_val, val_scores)
f1s = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
best = int(np.argmax(f1s))
best_threshold = float(thresh[best])
print(f"\nBest threshold on val: {best_threshold:.6f}  "
      f"(val F1 = {f1s[best]:.4f})")

# %% Test evaluation
test_pred = (test_scores >= best_threshold).astype(int)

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
ax.imshow(cm, cmap='Blues')
ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
ax.set_xticklabels(['Normal', 'Anomaly'])
ax.set_yticklabels(['Normal', 'Anomaly'])
ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
ax.set_title('Autoencoder — Confusion Matrix')
for i in range(2):
    for j in range(2):
        ax.text(j, i, cm[i, j], ha='center', va='center',
                color='white' if cm[i, j] > cm.max() / 2 else 'black')
plt.tight_layout()
plt.savefig(RESULT_DIR / 'ae_confusion_matrix.png', dpi=150)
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
plt.savefig(RESULT_DIR / 'ae_roc_pr.png', dpi=150)
plt.show()

# %% Example reconstructions — visualize what the AE learned
n_examples = 3
fig, axes = plt.subplots(2, n_examples, figsize=(13, 5))

# First row: training-set normals (should reconstruct cleanly)
normal_examples = X_train_fit[:n_examples]
recon_normal    = model.predict(normal_examples, verbose=0)
for i in range(n_examples):
    axes[0, i].plot(normal_examples[i, :, 0], label='input', alpha=0.7)
    axes[0, i].plot(recon_normal[i, :, 0],    label='reconstruction', alpha=0.7)
    axes[0, i].set_title(f'Normal #{i+1}')
    axes[0, i].grid(alpha=0.3)
    if i == 0:
        axes[0, i].legend(loc='upper right')

# Second row: faulted test windows (should reconstruct poorly)
fault_test_mask = (y_test == 1)
fault_examples  = X_test[fault_test_mask][:n_examples]
recon_fault     = model.predict(fault_examples, verbose=0)
fault_labels    = y_test_str[fault_test_mask][:n_examples]
for i in range(n_examples):
    axes[1, i].plot(fault_examples[i, :, 0], label='input', alpha=0.7)
    axes[1, i].plot(recon_fault[i, :, 0],    label='reconstruction', alpha=0.7)
    axes[1, i].set_title(f'Fault: {fault_labels[i]}')
    axes[1, i].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(RESULT_DIR / 'ae_reconstructions.png', dpi=150)
plt.show()

# %% Save model
ae_path = MODEL_DIR / 'autoencoder.keras'
model.save(ae_path)
ae_size_kb = os.path.getsize(ae_path) / 1024
print(f"\nAutoencoder saved: {ae_path}  ({ae_size_kb:.1f} KB)")

# %% Persist all metrics
metrics = {
    'model'     : 'autoencoder_1d_conv',
    'threshold' : best_threshold,
    'latent_dim': LATENT_DIM,
    'f1'        : float(f1),
    'roc_auc'   : float(roc),
    'pr_auc'    : float(pr_auc),
    'far'       : far,
    'per_fault_detection_rate': per_fault,
    'size_kb'   : ae_size_kb,
    'training': {
        'epochs_run'   : len(history.history['loss']),
        'final_train_loss': float(history.history['loss'][-1]),
        'final_val_loss'  : float(history.history['val_loss'][-1]),
    },
}
with open(RESULT_DIR / 'ae_metrics.json', 'w') as f:
    json.dump(metrics, f, indent=2)
print(f"\nMetrics saved to {RESULT_DIR / 'ae_metrics.json'}")
print("\nDone. All host-side modeling complete (Notebooks 03/04/05).")
