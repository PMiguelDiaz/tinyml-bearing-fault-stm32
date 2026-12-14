"""
compute_threshold.py
--------------------
Compute the on-device anomaly decision threshold for cnn_int8.tflite.
Strategy (Option 3): 99th percentile of int8 scores produced by the
quantized model on the *training-normal* windows from Notebook 04's split.

Inputs:
  data/X_raw.npy
  models/cnn_int8.tflite
  models/cnn_scaler.npz
  embedded_export/cnn_split_indices.npz   (from export_test_data.py)

Outputs:
  embedded_export/threshold.txt           (documentation, full stats)
  Prints the #define line to paste into test_data.h.

Run from the repository root:
  python scripts/compute_threshold.py
"""

from pathlib import Path
import numpy as np
import tensorflow as tf

ROOT       = Path.cwd()
DATA_DIR   = ROOT / "data"
MODEL_DIR  = ROOT / "models"
EXPORT_DIR = ROOT / "embedded_export"

PERCENTILE = 99.0   # Option 3: 99th-percentile of training-normal scores

# ---- load data ------------------------------------------------------------
X_raw  = np.load(DATA_DIR / "X_raw.npy")
split  = np.load(EXPORT_DIR / "cnn_split_indices.npz")
norm_train_idx = split["normal_train_idx"]
print(f"Normal training windows: {len(norm_train_idx)}")

scaler = np.load(MODEL_DIR / "cnn_scaler.npz")
mu     = float(scaler["mu"])
sigma  = float(scaler["sigma"])

# ---- load model -----------------------------------------------------------
interp = tf.lite.Interpreter(model_path=str(MODEL_DIR / "cnn_int8.tflite"))
interp.allocate_tensors()
in_d   = interp.get_input_details()[0]
out_d  = interp.get_output_details()[0]
in_scale,  in_zp  = in_d["quantization"]
out_scale, out_zp = out_d["quantization"]
print(f"Input  : scale={in_scale:.10f} zp={in_zp}")
print(f"Output : scale={out_scale:.10f} zp={out_zp}")

# ---- run inference on every training-normal window ------------------------
raws = np.empty(len(norm_train_idx), dtype=np.int8)
for i, idx in enumerate(norm_train_idx):
    x  = X_raw[idx].astype(np.float32)
    x  = (x - mu) / sigma
    xq = np.round(x / in_scale + in_zp)
    xq = np.clip(xq, -128, 127).astype(np.int8).reshape(1, 1024, 1)
    interp.set_tensor(in_d["index"], xq)
    interp.invoke()
    raws[i] = interp.get_tensor(out_d["index"]).reshape(-1)[0]

scores = (raws.astype(np.int32) - out_zp) * out_scale

# ---- pick threshold -------------------------------------------------------
p99_raw_f      = float(np.percentile(raws.astype(np.float32), PERCENTILE))
threshold_int8 = int(np.ceil(p99_raw_f))
threshold_score = (threshold_int8 - out_zp) * out_scale

# ---- write documentation --------------------------------------------------
lines = [
    "# Anomaly threshold (Option 3: percentile of normal training scores)",
    f"Strategy           : {PERCENTILE}th percentile of int8 sigmoid output",
    f"Sample size        : {len(raws)} normal training windows",
    "",
    "# Raw int8 distribution",
    f"min                : {int(raws.min())}",
    f"max                : {int(raws.max())}",
    f"mean               : {float(raws.mean()):.4f}",
    f"std                : {float(raws.std()):.4f}",
    f"p95 (raw)          : {float(np.percentile(raws, 95)):.4f}",
    f"p99 (raw)          : {p99_raw_f:.4f}",
    f"p99.5 (raw)        : {float(np.percentile(raws, 99.5)):.4f}",
    "",
    "# Dequantized float score distribution",
    f"min                : {float(scores.min()):.6f}",
    f"max                : {float(scores.max()):.6f}",
    f"mean               : {float(scores.mean()):.6f}",
    "",
    "# Selected threshold (ceil of p99 raw -> conservative on false positives)",
    f"ANOMALY_THRESHOLD_INT8  : {threshold_int8}",
    f"ANOMALY_THRESHOLD_SCORE : {threshold_score:.6f}",
    "",
    "# On-device decision rule",
    "raw_int8 >= ANOMALY_THRESHOLD_INT8  ->  ANOMALY  (else NORMAL)",
]
text = "\n".join(lines)
out_path = EXPORT_DIR / "threshold.txt"
out_path.write_text(text)

print()
print(text)
print()
print(f"Wrote {out_path}")
print()
print("Paste this line into test_data.h (alongside the other #defines):")
print(f"#define ANOMALY_THRESHOLD_INT8 {threshold_int8}")
