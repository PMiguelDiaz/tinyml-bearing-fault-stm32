# %% [markdown]
# # Notebook 03: Classical Anomaly Detection Models
#
# Comparative study of **Isolation Forest** and **One-Class SVM** for
# vibration-based anomaly detection on the CWRU Bearing Dataset.
#
# Both models are trained **exclusively on normal data** (anomaly-detection
# paradigm), then evaluated against held-out normal samples and all fault
# conditions. These serve as host-side classical baselines against the neural
# network methods (1D CNN, Autoencoder) in later notebooks.
#
# **Inputs (from Notebook 02):**
# - `data/features.csv` — 15 time/frequency-domain features per window
# - `data/y_labels.npy` — string labels (e.g., 'Normal', 'IR007', 'B014', 'OR021')
#
# **Outputs:**
# - `models/isolation_forest.joblib`, `models/one_class_svm.joblib`, `models/scaler.joblib`
# - `models/best_params.json`
# - `results/classical_metrics.csv`
# - `results/per_fault_detection.csv`
# - `results/feature_importance.csv`
# - `results/grid_search_isolation_forest.csv`, `results/grid_search_one_class_svm.csv`
# - `results/classical_roc_pr_curves.png`, `results/feature_importance.png`

# %% Imports
from pathlib import Path
from itertools import product
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    f1_score, roc_auc_score, average_precision_score,
    confusion_matrix, precision_recall_curve, roc_curve,
)

warnings.filterwarnings('ignore')

# %% Configuration
# Auto-resolve project root so this runs from either the repo root or training/
CWD = Path.cwd()
if (CWD / 'data').exists():
    ROOT = CWD
elif (CWD.parent / 'data').exists():
    ROOT = CWD.parent
else:
    ROOT = CWD
    print(f"[warn] couldn't auto-detect project root; using {ROOT}")

DATA_DIR    = ROOT / 'data'
MODELS_DIR  = ROOT / 'models'
RESULTS_DIR = ROOT / 'results'
MODELS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

NORMAL_LABEL         = 'Normal'   # confirmed string in y_labels.npy
RANDOM_STATE         = 42
TEST_NORMAL_FRACTION = 0.30       # 30% of normals held out for testing
VAL_NORMAL_FRACTION  = 0.20       # of the remaining 70%, 20% → validation

print(f"Project root : {ROOT}")
print(f"Data dir     : {DATA_DIR}")

# %% Load data
features_df = pd.read_csv(DATA_DIR / 'features.csv')
y_labels    = np.load(DATA_DIR / 'y_labels.npy', allow_pickle=True)

# Keep only numeric columns as features; drop any label-like columns if present
feature_cols = [
    c for c in features_df.columns
    if c not in ('label', 'class', 'target', 'fault', 'condition', 'window_idx')
    and pd.api.types.is_numeric_dtype(features_df[c])
]
X = features_df[feature_cols].values
feature_names = feature_cols

assert len(X) == len(y_labels), "features.csv and y_labels.npy have different lengths"

print(f"Feature matrix X : {X.shape}")
print(f"Label vector y   : {y_labels.shape}")
print(f"Unique labels    : {np.unique(y_labels).tolist()}")
print(f"Feature count    : {len(feature_names)}")

# %% Anomaly-oriented train / validation / test split
# Train      : normal samples only (model never sees faults during training)
# Validation : held-out normal + half of faults   → hyperparameter selection
# Test       : held-out normal + other half of faults → final reporting
is_normal = (y_labels == NORMAL_LABEL)
assert is_normal.sum() > 0, f"No samples matched label '{NORMAL_LABEL}'"

normal_idx = np.where(is_normal)[0]
fault_idx  = np.where(~is_normal)[0]

print(f"Normal samples : {len(normal_idx)}")
print(f"Fault  samples : {len(fault_idx)}")

# 1) Split normals into (train+val) vs test
normal_trainval_idx, normal_test_idx = train_test_split(
    normal_idx, test_size=TEST_NORMAL_FRACTION, random_state=RANDOM_STATE,
)
# 2) Split (train+val) into train vs val
normal_train_idx, normal_val_idx = train_test_split(
    normal_trainval_idx, test_size=VAL_NORMAL_FRACTION, random_state=RANDOM_STATE,
)
# 3) Split faults 50/50 into validation vs test, stratified by fault label
fault_val_idx, fault_test_idx = train_test_split(
    fault_idx, test_size=0.5, random_state=RANDOM_STATE,
    stratify=y_labels[fault_idx],
)

X_train = X[normal_train_idx]
X_val   = X[np.concatenate([normal_val_idx,  fault_val_idx])]
X_test  = X[np.concatenate([normal_test_idx, fault_test_idx])]

# Binary labels (0 = normal, 1 = anomaly)
y_val  = np.concatenate([np.zeros(len(normal_val_idx),  dtype=int),
                         np.ones (len(fault_val_idx),   dtype=int)])
y_test = np.concatenate([np.zeros(len(normal_test_idx), dtype=int),
                         np.ones (len(fault_test_idx),  dtype=int)])
# Keep original string labels for per-fault analysis on the test set
y_test_str = np.concatenate([y_labels[normal_test_idx], y_labels[fault_test_idx]])

print(f"Train  (normal only)          : {X_train.shape}")
print(f"Val    (normal + faults)      : {X_val.shape}   anomalies={y_val.sum()}")
print(f"Test   (normal + faults)      : {X_test.shape}  anomalies={y_test.sum()}")

# %% Standardize features (fit on training normals only → no leakage)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_val_s   = scaler.transform(X_val)
X_test_s  = scaler.transform(X_test)

# %% Helper: score a fitted outlier detector on labeled data
def score_detector(model, X, y_true):
    """Return F1, ROC-AUC, PR-AUC plus predictions and anomaly scores.

    sklearn outlier detectors use:
        predict           : -1 = outlier (anomaly),  +1 = inlier (normal)
        decision_function : higher = more normal  → we negate for an anomaly score
    """
    y_pred = (model.predict(X) == -1).astype(int)   # 1 = anomaly
    scores = -model.decision_function(X)            # higher = more anomalous
    return {
        'f1'     : f1_score(y_true, y_pred, zero_division=0),
        'roc_auc': roc_auc_score(y_true, scores),
        'pr_auc' : average_precision_score(y_true, scores),
        'y_pred' : y_pred,
        'scores' : scores,
    }

# %% Isolation Forest — grid search (selection metric: F1 on validation)
if_grid = {
    'n_estimators' : [100, 200, 400],
    'max_samples'  : ['auto', 256, 512],
    'contamination': [0.05, 0.10, 0.15],
    'max_features' : [1.0, 0.8],
}

if_rows = []
best_if, best_if_f1, best_if_params = None, -1.0, None

for n_est, max_samp, cont, max_feat in product(
    if_grid['n_estimators'], if_grid['max_samples'],
    if_grid['contamination'], if_grid['max_features'],
):
    params = dict(
        n_estimators=n_est, max_samples=max_samp,
        contamination=cont, max_features=max_feat,
        random_state=RANDOM_STATE, n_jobs=-1,
    )
    m = score_detector(IsolationForest(**params).fit(X_train_s), X_val_s, y_val)
    if_rows.append({**params,
                    'f1': m['f1'], 'roc_auc': m['roc_auc'], 'pr_auc': m['pr_auc']})
    if m['f1'] > best_if_f1:
        best_if_f1, best_if_params = m['f1'], params

# Refit the winning config so we have a clean model object
best_if = IsolationForest(**best_if_params).fit(X_train_s)

if_results_df = (pd.DataFrame(if_rows)
                 .sort_values('f1', ascending=False)
                 .reset_index(drop=True))
if_results_df.to_csv(RESULTS_DIR / 'grid_search_isolation_forest.csv', index=False)
print("\n--- Isolation Forest grid search (top 5 by val F1) ---")
print(if_results_df.head().to_string(index=False))
print("Best IF params:", best_if_params)

# %% One-Class SVM — grid search
ocsvm_grid = {
    'nu'    : [0.01, 0.05, 0.10, 0.20],
    'gamma' : ['scale', 'auto', 0.01, 0.10],
    'kernel': ['rbf'],
}

ocsvm_rows = []
best_ocsvm, best_ocsvm_f1, best_ocsvm_params = None, -1.0, None

for nu, gamma, kernel in product(ocsvm_grid['nu'], ocsvm_grid['gamma'], ocsvm_grid['kernel']):
    params = dict(nu=nu, gamma=gamma, kernel=kernel)
    m = score_detector(OneClassSVM(**params).fit(X_train_s), X_val_s, y_val)
    ocsvm_rows.append({**params,
                       'f1': m['f1'], 'roc_auc': m['roc_auc'], 'pr_auc': m['pr_auc']})
    if m['f1'] > best_ocsvm_f1:
        best_ocsvm_f1, best_ocsvm_params = m['f1'], params

best_ocsvm = OneClassSVM(**best_ocsvm_params).fit(X_train_s)

ocsvm_results_df = (pd.DataFrame(ocsvm_rows)
                    .sort_values('f1', ascending=False)
                    .reset_index(drop=True))
ocsvm_results_df.to_csv(RESULTS_DIR / 'grid_search_one_class_svm.csv', index=False)
print("\n--- One-Class SVM grid search (top 5 by val F1) ---")
print(ocsvm_results_df.head().to_string(index=False))
print("Best OC-SVM params:", best_ocsvm_params)

# %% Final evaluation on the held-out test set
def evaluate_on_test(model, name):
    m = score_detector(model, X_test_s, y_test)
    print(f"\n--- {name} (test set) ---")
    print(f"F1      : {m['f1']:.4f}")
    print(f"ROC-AUC : {m['roc_auc']:.4f}")
    print(f"PR-AUC  : {m['pr_auc']:.4f}")
    cm = confusion_matrix(y_test, m['y_pred'])
    print("Confusion matrix (rows=true, cols=pred; 0=normal, 1=anomaly):")
    print(cm)
    return m

if_test    = evaluate_on_test(best_if,    "Isolation Forest")
ocsvm_test = evaluate_on_test(best_ocsvm, "One-Class SVM")

metrics_df = pd.DataFrame([
    {'model': 'IsolationForest', 'f1': if_test['f1'],
     'roc_auc': if_test['roc_auc'], 'pr_auc': if_test['pr_auc']},
    {'model': 'OneClassSVM',     'f1': ocsvm_test['f1'],
     'roc_auc': ocsvm_test['roc_auc'], 'pr_auc': ocsvm_test['pr_auc']},
])
metrics_df.to_csv(RESULTS_DIR / 'classical_metrics.csv', index=False)
print("\nOverall test metrics:")
print(metrics_df.to_string(index=False))

# %% Per-fault-type detection rates (recall per fault label; FPR on Normal)
def per_fault_detection(y_true_str, y_pred_binary, model_name):
    rows = []
    for lbl in np.unique(y_true_str):
        mask = (y_true_str == lbl)
        n = int(mask.sum())
        if lbl == NORMAL_LABEL:
            rows.append({'model': model_name, 'label': lbl, 'n_samples': n,
                         'detection_rate': np.nan,
                         'false_positive_rate': float(y_pred_binary[mask].mean())})
        else:
            rows.append({'model': model_name, 'label': lbl, 'n_samples': n,
                         'detection_rate': float(y_pred_binary[mask].mean()),
                         'false_positive_rate': np.nan})
    return pd.DataFrame(rows)

per_fault = pd.concat([
    per_fault_detection(y_test_str, if_test['y_pred'],    'IsolationForest'),
    per_fault_detection(y_test_str, ocsvm_test['y_pred'], 'OneClassSVM'),
], ignore_index=True)
per_fault.to_csv(RESULTS_DIR / 'per_fault_detection.csv', index=False)
print("\nPer-fault detection rates:")
print(per_fault.to_string(index=False))

# %% ROC and PR curves on the test set
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for m, name in [(if_test, 'IsolationForest'), (ocsvm_test, 'OneClassSVM')]:
    fpr, tpr, _ = roc_curve(y_test, m['scores'])
    prec, rec, _ = precision_recall_curve(y_test, m['scores'])
    axes[0].plot(fpr, tpr,  label=f"{name} (AUC={m['roc_auc']:.3f})")
    axes[1].plot(rec, prec, label=f"{name} (AP={m['pr_auc']:.3f})")
axes[0].plot([0, 1], [0, 1], 'k--', alpha=0.4)
axes[0].set(xlabel='False Positive Rate', ylabel='True Positive Rate', title='ROC Curve')
axes[0].legend()
axes[1].set(xlabel='Recall', ylabel='Precision', title='Precision-Recall Curve')
axes[1].legend()
plt.tight_layout()
plt.savefig(RESULTS_DIR / 'classical_roc_pr_curves.png', dpi=120)
plt.show()

# %% Feature importance (permutation-based, Isolation Forest)
# For each feature, we shuffle its values and measure the drop in ROC-AUC on
# the validation set. Larger drop = more important feature.
def permutation_importance_if(model, X, y, feature_names, n_repeats=5, seed=RANDOM_STATE):
    rng = np.random.RandomState(seed)
    baseline = roc_auc_score(y, -model.decision_function(X))
    rows = []
    for j, fname in enumerate(feature_names):
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            rng.shuffle(Xp[:, j])
            shuffled_auc = roc_auc_score(y, -model.decision_function(Xp))
            drops.append(baseline - shuffled_auc)
        rows.append({'feature': fname,
                     'importance_mean': float(np.mean(drops)),
                     'importance_std' : float(np.std(drops))})
    return pd.DataFrame(rows).sort_values('importance_mean', ascending=False).reset_index(drop=True)

feat_imp = permutation_importance_if(best_if, X_val_s, y_val, feature_names)
feat_imp.to_csv(RESULTS_DIR / 'feature_importance.csv', index=False)
print("\nTop 10 features by permutation importance (Isolation Forest):")
print(feat_imp.head(10).to_string(index=False))

plt.figure(figsize=(8, max(4, 0.35 * len(feature_names))))
plt.barh(feat_imp['feature'][::-1], feat_imp['importance_mean'][::-1],
         xerr=feat_imp['importance_std'][::-1])
plt.xlabel('Mean drop in ROC-AUC when shuffled')
plt.title('Isolation Forest — Permutation Feature Importance')
plt.tight_layout()
plt.savefig(RESULTS_DIR / 'feature_importance.png', dpi=120)
plt.show()

# %% Persist models, scaler, and best hyperparameters
joblib.dump(best_if,    MODELS_DIR / 'isolation_forest.joblib')
joblib.dump(best_ocsvm, MODELS_DIR / 'one_class_svm.joblib')
joblib.dump(scaler,     MODELS_DIR / 'scaler.joblib')

with open(MODELS_DIR / 'best_params.json', 'w') as f:
    json.dump(
        {'isolation_forest': best_if_params, 'one_class_svm': best_ocsvm_params},
        f, indent=2, default=str,
    )

print(f"\n✔ Models saved to  : {MODELS_DIR}")
print(f"✔ Results saved to : {RESULTS_DIR}")
