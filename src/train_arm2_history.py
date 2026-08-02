"""
Phase 1 -- Arm 1 (naive baseline) + Arm 2 (history-only XGBoost)
Saves metrics to models/metrics.json and model to models/arm2_history_only.pkl
"""

import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import (roc_auc_score, log_loss, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

ROOT   = Path(__file__).resolve().parent.parent
DATA   = ROOT / "data"
MODELS = ROOT / "models"
MODELS.mkdir(parents=True, exist_ok=True)

# ── Load data ─────────────────────────────────────────────────────────────────
train = pd.read_csv(DATA / "train.csv", low_memory=False)
test  = pd.read_csv(DATA / "test.csv",  low_memory=False)
meta  = json.loads((DATA / "meta.json").read_text())

TARGET  = meta["target"]
H_FEATS = meta["history_features"]

print(f"Train: {len(train):,}   Test: {len(test):,}")
print(f"History features: {H_FEATS}")

X_train_h = train[H_FEATS].fillna(0)
y_train   = train[TARGET]
X_test_h  = test[H_FEATS].fillna(0)
y_test    = test[TARGET]

# ── ARM 1: Majority-class / base-rate baseline ────────────────────────────────
print("\n=== ARM 1: Naive Baseline ===")
pos_rate = float(y_train.mean())
print(f"  Training positive rate: {pos_rate:.4f}")

# Always predict the positive-class probability = training base rate
y_pred_arm1_proba = np.full(len(y_test), pos_rate)
arm1_auc  = roc_auc_score(y_test, y_pred_arm1_proba)
arm1_loss = log_loss(y_test, y_pred_arm1_proba)

# Hard threshold at 0.5
y_pred_arm1_hard = (y_pred_arm1_proba >= 0.5).astype(int)
arm1_f1   = f1_score(y_test, y_pred_arm1_hard, zero_division=0)

print(f"  AUC:      {arm1_auc:.4f}")
print(f"  LogLoss:  {arm1_loss:.4f}")
print(f"  F1:       {arm1_f1:.4f}")

# ── ARM 2: XGBoost on history features ───────────────────────────────────────
print("\n=== ARM 2: History-Only XGBoost ===")

# Determine positive weight for class balance
scale_pos = float((y_train == 0).sum()) / float((y_train == 1).sum() + 1e-9)
print(f"  scale_pos_weight: {scale_pos:.2f}")

model_arm2 = XGBClassifier(
    n_estimators=400,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos,
    eval_metric="logloss",
    use_label_encoder=False,
    random_state=42,
    n_jobs=-1,
    verbosity=0,
)

# ── Cross-validation (time-aware -- 5-fold stratified on train) ───────────────
CV_FOLDS = 5
skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=False)

cv_aucs, cv_losses = [], []
for fold, (tr_idx, val_idx) in enumerate(skf.split(X_train_h, y_train)):
    X_tr, X_val = X_train_h.iloc[tr_idx], X_train_h.iloc[val_idx]
    y_tr, y_val = y_train.iloc[tr_idx], y_train.iloc[val_idx]
    m = XGBClassifier(
        n_estimators=400, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        scale_pos_weight=float((y_tr==0).sum())/(float((y_tr==1).sum())+1e-9),
        eval_metric="logloss", use_label_encoder=False,
        random_state=42, n_jobs=-1, verbosity=0,
    )
    m.fit(X_tr, y_tr)
    proba = m.predict_proba(X_val)[:, 1]
    cv_aucs.append(roc_auc_score(y_val, proba))
    cv_losses.append(log_loss(y_val, proba))
    print(f"  Fold {fold+1}: AUC={cv_aucs[-1]:.4f}  LogLoss={cv_losses[-1]:.4f}")

print(f"  CV AUC:     {np.mean(cv_aucs):.4f} +/- {np.std(cv_aucs):.4f}")
print(f"  CV LogLoss: {np.mean(cv_losses):.4f} +/- {np.std(cv_losses):.4f}")

# ── Final fit on full train -> evaluate on held-out test ──────────────────────
model_arm2.fit(X_train_h, y_train)
proba_arm2 = model_arm2.predict_proba(X_test_h)[:, 1]
arm2_auc   = roc_auc_score(y_test, proba_arm2)
arm2_loss  = log_loss(y_test, proba_arm2)
arm2_f1    = f1_score(y_test, (proba_arm2 >= 0.5).astype(int), zero_division=0)

print(f"\n  Test AUC:     {arm2_auc:.4f}")
print(f"  Test LogLoss: {arm2_loss:.4f}")
print(f"  Test F1:      {arm2_f1:.4f}")

# ── Feature importance ────────────────────────────────────────────────────────
fi = pd.DataFrame({
    "feature": H_FEATS,
    "importance": model_arm2.feature_importances_,
}).sort_values("importance", ascending=False)
print(f"\n  Top-10 features:\n{fi.head(10).to_string(index=False)}")
fi.to_csv(MODELS / "arm2_feature_importance.csv", index=False)

# ── Save model + metrics ──────────────────────────────────────────────────────
joblib.dump(model_arm2, MODELS / "arm2_history_only.pkl")

metrics = {
    "arm1": {
        "pos_rate_baseline": pos_rate,
        "auc": arm1_auc, "log_loss": arm1_loss, "f1": arm1_f1,
    },
    "arm2": {
        "cv_auc_mean": float(np.mean(cv_aucs)),
        "cv_auc_std":  float(np.std(cv_aucs)),
        "cv_loss_mean": float(np.mean(cv_losses)),
        "cv_loss_std":  float(np.std(cv_losses)),
        "cv_auc_folds": cv_aucs,
        "cv_loss_folds": cv_losses,
        "test_auc": arm2_auc,
        "test_log_loss": arm2_loss,
        "test_f1": arm2_f1,
    },
    "arm2_proba": proba_arm2.tolist(),   # for Phase 3 bootstrap
    "arm1_proba": y_pred_arm1_proba.tolist(),
    "y_test": y_test.tolist(),
}
with open(MODELS / "metrics_arm1_arm2.json", "w") as f:
    json.dump(metrics, f, indent=2)

print("\nPhase 1 done.")
print(f"   Model saved : models/arm2_history_only.pkl")
print(f"   Metrics saved: models/metrics_arm1_arm2.json")
print(f"\n  ARM1 AUC: {arm1_auc:.4f}")
print(f"  ARM2 AUC: {arm2_auc:.4f}  (Delta vs ARM1: {arm2_auc - arm1_auc:+.4f})")
