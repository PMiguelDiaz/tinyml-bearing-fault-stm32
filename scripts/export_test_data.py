"""
export_test_data.py — Step 4a (v2, corrected split)

Export a held-out subset of CWRU test windows for STM32 on-device validation.

This version exactly mirrors Notebook 04's anomaly-oriented split:
    Normals:  70% (train+val) vs 30% test
              then 80% train / 20% val of the 70%
    Faults:   10% calibration (folded into training) vs 90% eval
              then 50% val / 50% test of the 90%

The test pool we sample from is the union of `normal_test_idx` and
`fault_test_idx` — windows the CNN never trained on, never validated on.
Hard assertions verify disjointness with training/calibration indices.

Inputs:
    data/X_raw.npy
    data/y_labels.npy
    models/cnn_int8.tflite
    models/cnn_scaler.npz

Outputs (written to embedded_export/):
    test_data.h               — C header with pre-quantized int8 windows
    desktop_reference.csv     — desktop inference scores
    cnn_split_indices.npz     — full notebook-04 split indices (durable record)

Run from the repository root:
    python scripts/export_test_data.py
"""

# %% Imports
from pathlib import Path
import csv

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

# %% Config — MUST match Notebook 04 verbatim
RANDOM_STATE         = 42
TEST_NORMAL_FRACTION = 0.30
VAL_NORMAL_FRACTION  = 0.20
CALIB_FAULT_FRACTION = 0.10
NORMAL_LABEL         = 'Normal'
WINDOW_SIZE          = 1024

# Sampling target: 15 normal + 4 per fault type (9 types) = 51 windows
N_NORMAL_SAMPLES = 15
N_PER_FAULT_TYPE = 4

ROOT      = Path.cwd()
DATA_DIR  = ROOT / 'data'
MODEL_DIR = ROOT / 'models'
OUT_DIR   = ROOT / 'embedded_export'
OUT_DIR.mkdir(exist_ok=True)

# %% Load data + scaler
X_raw    = np.load(DATA_DIR / 'X_raw.npy')
y_labels = np.load(DATA_DIR / 'y_labels.npy', allow_pickle=True)
scaler   = np.load(MODEL_DIR / 'cnn_scaler.npz')
mu, sigma = float(scaler['mu']), float(scaler['sigma'])

assert len(X_raw) == len(y_labels), "X_raw / y_labels length mismatch"

print(f"X_raw    : {X_raw.shape}")
print(f"y_labels : {y_labels.shape}, unique: {np.unique(y_labels).tolist()}")
print(f"Scaler   : mu={mu:.6f}, sigma={sigma:.6f}")

# %% Reproduce Notebook 04 split — COPIED VERBATIM from 04_cnn_anomaly.py
# (Keep these in sync if the notebook changes.)
is_normal = (y_labels == NORMAL_LABEL)
assert is_normal.sum() > 0, f"No samples matched label '{NORMAL_LABEL}'"

normal_idx = np.where(is_normal)[0]
fault_idx  = np.where(~is_normal)[0]

# 1) Normals: split (train+val) vs test, then train vs val
normal_trainval_idx, normal_test_idx = train_test_split(
    normal_idx, test_size=TEST_NORMAL_FRACTION, random_state=RANDOM_STATE,
)
normal_train_idx, normal_val_idx = train_test_split(
    normal_trainval_idx, test_size=VAL_NORMAL_FRACTION, random_state=RANDOM_STATE,
)

# 2) Faults: peel off calibration slice, then split rest 50/50 val/test
fault_calib_idx, fault_eval_idx = train_test_split(
    fault_idx, test_size=(1 - CALIB_FAULT_FRACTION), random_state=RANDOM_STATE,
    stratify=y_labels[fault_idx],
)
fault_val_idx, fault_test_idx = train_test_split(
    fault_eval_idx, test_size=0.5, random_state=RANDOM_STATE,
    stratify=y_labels[fault_eval_idx],
)

# 3) Assemble (for assertion checks only — we sample from test pool)
train_idx = np.concatenate([normal_train_idx, fault_calib_idx])
val_idx   = np.concatenate([normal_val_idx,   fault_val_idx])
test_idx  = np.concatenate([normal_test_idx,  fault_test_idx])

print(f"\nSplit sizes (mirroring Notebook 04):")
print(f"  Train      : {len(train_idx):4d}  "
      f"({len(normal_train_idx)} normal + {len(fault_calib_idx)} fault-calib)")
print(f"  Val        : {len(val_idx):4d}  "
      f"({len(normal_val_idx)} normal + {len(fault_val_idx)} fault)")
print(f"  Test       : {len(test_idx):4d}  "
      f"({len(normal_test_idx)} normal + {len(fault_test_idx)} fault)")

# Defensive: all sets must be disjoint
assert set(train_idx).isdisjoint(test_idx), "train/test overlap!"
assert set(train_idx).isdisjoint(val_idx),  "train/val overlap!"
assert set(val_idx).isdisjoint(test_idx),   "val/test overlap!"
print("  ok: train, val, test are mutually disjoint")

# Persist split indices for future scripts
split_path = OUT_DIR / 'cnn_split_indices.npz'
np.savez(split_path,
         normal_train_idx=normal_train_idx, normal_val_idx=normal_val_idx,
         normal_test_idx=normal_test_idx,   fault_calib_idx=fault_calib_idx,
         fault_val_idx=fault_val_idx,       fault_test_idx=fault_test_idx)
print(f"  wrote {split_path}")

# %% Sample 51 windows: 15 normal + 4 per fault type, from TEST pool only
rng = np.random.default_rng(RANDOM_STATE)

sampled_normal = rng.choice(normal_test_idx, size=N_NORMAL_SAMPLES, replace=False)

fault_test_labels = y_labels[fault_test_idx]
fault_types       = sorted(np.unique(fault_test_labels).tolist())
print(f"\nFault types in test pool ({len(fault_types)}): {fault_types}")

sampled_faults = []
for ft in fault_types:
    ft_pool = fault_test_idx[fault_test_labels == ft]
    if len(ft_pool) < N_PER_FAULT_TYPE:
        raise RuntimeError(
            f"Fault type '{ft}' has only {len(ft_pool)} test windows, "
            f"need {N_PER_FAULT_TYPE}"
        )
    sampled_faults.extend(rng.choice(ft_pool, size=N_PER_FAULT_TYPE, replace=False).tolist())

sampled_idx = np.concatenate([sampled_normal, np.array(sampled_faults)])
print(f"Sampled {len(sampled_idx)} windows "
      f"({N_NORMAL_SAMPLES} normal + {len(fault_types)} fault types x {N_PER_FAULT_TYPE})")

# Hard guarantee: no sampled window is in the CNN's training or calibration pool
sampled_set = set(int(i) for i in sampled_idx)
assert sampled_set.isdisjoint(set(int(i) for i in train_idx)), \
    "BUG: sampled window appears in CNN training set!"
assert sampled_set.isdisjoint(set(int(i) for i in val_idx)), \
    "BUG: sampled window appears in CNN validation set!"
print("ok: all sampled windows are strictly held-out (never trained, never validated)")

# %% Load TFLite model + inspect quantization params
interpreter = tf.lite.Interpreter(model_path=str(MODEL_DIR / 'cnn_int8.tflite'))
interpreter.allocate_tensors()
input_details  = interpreter.get_input_details()[0]
output_details = interpreter.get_output_details()[0]

in_scale,  in_zp  = input_details['quantization']
out_scale, out_zp = output_details['quantization']

print(f"\nModel input  : shape={list(input_details['shape'])}, "
      f"dtype={input_details['dtype'].__name__}, "
      f"scale={in_scale}, zero_point={in_zp}")
print(f"Model output : shape={list(output_details['shape'])}, "
      f"dtype={output_details['dtype'].__name__}, "
      f"scale={out_scale}, zero_point={out_zp}")

# %% Preprocess + desktop-infer each window
test_windows_int8    = np.zeros((len(sampled_idx), WINDOW_SIZE), dtype=np.int8)
desktop_scores_int8  = np.zeros(len(sampled_idx), dtype=np.int8)
desktop_scores_float = np.zeros(len(sampled_idx), dtype=np.float32)
labels_int           = np.zeros(len(sampled_idx), dtype=np.int8)
labels_str           = []

for i, src_idx in enumerate(sampled_idx):
    # 1) Standardize with train-normal stats (matches Notebook 04)
    x_std = (X_raw[src_idx] - mu) / sigma
    # 2) Quantize to int8 using the model's own input scale/zero_point
    x_int8 = np.round(x_std / in_scale + in_zp).clip(-128, 127).astype(np.int8)
    test_windows_int8[i] = x_int8
    # 3) Desktop inference on the SAME int8 input the MCU will see
    interpreter.set_tensor(input_details['index'], x_int8.reshape(1, WINDOW_SIZE, 1))
    interpreter.invoke()
    raw_out                 = int(interpreter.get_tensor(output_details['index'])[0, 0])
    desktop_scores_int8[i]  = raw_out
    desktop_scores_float[i] = (raw_out - out_zp) * out_scale
    labels_int[i]           = 0 if y_labels[src_idx] == NORMAL_LABEL else 1
    labels_str.append(str(y_labels[src_idx]))

# Sanity: score separation
norm_mask = (labels_int == 0)
flt_mask  = (labels_int == 1)
print(f"\nDesktop normal scores : min={desktop_scores_float[norm_mask].min():.4f}, "
      f"max={desktop_scores_float[norm_mask].max():.4f}, "
      f"mean={desktop_scores_float[norm_mask].mean():.4f}")
print(f"Desktop fault  scores : min={desktop_scores_float[flt_mask].min():.4f}, "
      f"max={desktop_scores_float[flt_mask].max():.4f}, "
      f"mean={desktop_scores_float[flt_mask].mean():.4f}")

# %% Write desktop_reference.csv
csv_path = OUT_DIR / 'desktop_reference.csv'
with open(csv_path, 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['window_id', 'source_idx', 'label_int', 'label_str',
                'desktop_int8', 'desktop_float'])
    for i in range(len(sampled_idx)):
        w.writerow([i, int(sampled_idx[i]), int(labels_int[i]), labels_str[i],
                    int(desktop_scores_int8[i]), f"{desktop_scores_float[i]:.6f}"])
print(f"\nWrote {csv_path}")

# %% Write test_data.h
header_path = OUT_DIR / 'test_data.h'
with open(header_path, 'w') as f:
    f.write(f"""/*
 * test_data.h
 *
 * Held-out CWRU vibration windows for on-device validation of cnn_int8.tflite
 * running under X-CUBE-AI on NUCLEO-F446RE.
 *
 * Sampled strictly from the Notebook 04 test pool (windows the CNN never
 * trained on, never validated on). 15 normal + 4 per fault type (9) = 51 windows.
 *
 * Layout:
 *   TEST_WINDOWS[N_WINDOWS][WINDOW_SIZE]  -- int8, pre-quantized
 *                                            (input scale={in_scale}, zp={in_zp})
 *   TEST_LABELS[N_WINDOWS]                -- 0 = Normal, 1 = Fault
 *   TEST_LABEL_STRINGS[N_WINDOWS]         -- human-readable label
 *   DESKTOP_INT8_SCORES[N_WINDOWS]        -- desktop interpreter reference scores
 *
 * Auto-generated by scripts/export_test_data.py. Do not hand-edit.
 */
#ifndef TEST_DATA_H
#define TEST_DATA_H

#include <stdint.h>

#define N_WINDOWS    {len(sampled_idx)}
#define WINDOW_SIZE  {WINDOW_SIZE}

/* Quantization params for runtime dequantization */
#define INPUT_SCALE   ({in_scale}f)
#define INPUT_ZP      ({int(in_zp)})
#define OUTPUT_SCALE  ({out_scale}f)
#define OUTPUT_ZP     ({int(out_zp)})

""")

    f.write("static const int8_t TEST_WINDOWS[N_WINDOWS][WINDOW_SIZE] = {\n")
    for i in range(len(sampled_idx)):
        row = ",".join(f"{int(v):4d}" for v in test_windows_int8[i])
        f.write(f"    /* {i:2d} {labels_str[i]:<28s} */ {{{row}}},\n")
    f.write("};\n\n")

    f.write("static const int8_t TEST_LABELS[N_WINDOWS] = {\n    ")
    f.write(", ".join(str(int(v)) for v in labels_int))
    f.write("\n};\n\n")

    f.write("static const char * const TEST_LABEL_STRINGS[N_WINDOWS] = {\n")
    for s in labels_str:
        f.write(f'    "{s}",\n')
    f.write("};\n\n")

    f.write("static const int8_t DESKTOP_INT8_SCORES[N_WINDOWS] = {\n    ")
    f.write(", ".join(str(int(v)) for v in desktop_scores_int8))
    f.write("\n};\n\n")

    f.write("#endif /* TEST_DATA_H */\n")

print(f"Wrote {header_path}")
print("NOTE: run scripts/compute_threshold.py next and add the printed\n"
      "      '#define ANOMALY_THRESHOLD_INT8 <value>' line below the #defines.")

# %% Summary
flash_kb = len(sampled_idx) * WINDOW_SIZE / 1024.0
print("\n" + "=" * 60)
print("Step 4a export complete")
print("=" * 60)
print(f"  Windows         : {len(sampled_idx)}")
print(f"  Window size     : {WINDOW_SIZE} int8 samples")
print(f"  TEST_WINDOWS    : {flash_kb:.1f} KB Flash")
print(f"  Output dir      : {OUT_DIR}")
print(f"  Next            : copy test_data.h to firmware/Core/Inc/")
