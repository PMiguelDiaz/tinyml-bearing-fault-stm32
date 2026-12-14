# models/

Trained model files are written here by the training scripts. They're git-ignored by default.

| File | Produced by | Notes |
|---|---|---|
| `cnn_float.keras` | `training/04_cnn_anomaly.py` | float32 1D CNN, 28,273 params, ~402.7 KB |
| `cnn_int8.tflite` | `training/04_cnn_anomaly.py` | full-int8 PTQ model, ~41.5 KB. **This is what gets deployed to the STM32** |
| `cnn_scaler.npz` | `training/04_cnn_anomaly.py` | training-normal mean/std (μ ≈ 0.0126, σ ≈ 0.0728) |
| `autoencoder.keras` | `training/05_autoencoder.py` | host-only baseline, ~1.97 MB |
| `isolation_forest.joblib`, `one_class_svm.joblib`, `scaler.joblib` | `training/03_classical_models.py` | classical baselines |

The exact `cnn_int8.tflite` that was flashed for the report was lost in a PC reset. Re-running
`04_cnn_anomaly.py` recreates it with the same architecture, split, seed and quantization recipe.
TensorFlow training isn't bit-for-bit deterministic, so the quantization scale and zero points,
and the per-window int8 scores, can differ slightly from the values baked into
`firmware/Core/Inc/test_data.h`. If you retrain, regenerate that header with
`scripts/export_test_data.py` and `scripts/compute_threshold.py` before flashing.
