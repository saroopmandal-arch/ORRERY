"""
Phase 2 -- Arm 3: History + Planetary Features XGBoost
Identical CV structure to Arm 2 for clean comparison.
"""

import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score, log_loss, f1_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

ROOT   = Path(__file__).resolve().parent.parent
DATA   = ROOT / "data"
MODELS = ROOT / "models"
MODELS.mkdir(parents=True, exist_ok=True)

# ── Load ──────────────────────────────────────────────────────────────────────
train = pd.read_csv(DATA / "train.csv", low_memory=False)
test  = pd.read_csv(DATA / "test.csv",  low_memory=False)
meta  = json.loads((DATA / "meta.json").read_text())

TARGET    = meta["target"]
H_FEATS   = meta["history_features"]
P_FEATS   = meta["planet_features"]
ALL_FEATS = meta["all_features"]

print(f"Train: {len(train):,}   Test: {len(test):,}")
print(f"History features: {len(H_FEATS)}  Planet features: {len(P_FEATS)}")
print(f"Total ARM3 features: {len(ALL_FEATS)}")

X_train_all = train[ALL_FEATS].fillna(0)
y_train     = train[TARGET]
X_test_all  = test[ALL_FEATS].fillna(0)
y_test      = test[TARGET]

# ── ARM 3: XGBoost on history + planet features ───────────────────────────────
print("\n=== ARM 3: History + Planets XGBoost ===")

scale_pos = float((y_train == 0).sum()) / float((y_train == 1).sum() + 1e-9)

CV_FOLDS = 5
skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=False)

cv_aucs, cv_losses = [], []
for fold, (tr_idx, val_idx) in enumerate(skf.split(X_train_all, y_train)):
    X_tr, X_val = X_train_all.iloc[tr_idx], X_train_all.iloc[val_idx]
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

# ── Final fit ─────────────────────────────────────────────────────────────────
model_arm3 = XGBClassifier(
    n_estimators=400, max_depth=6, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8,
    scale_pos_weight=scale_pos,
    eval_metric="logloss", use_label_encoder=False,
    random_state=42, n_jobs=-1, verbosity=0,
)
model_arm3.fit(X_train_all, y_train)
proba_arm3 = model_arm3.predict_proba(X_test_all)[:, 1]
arm3_auc   = roc_auc_score(y_test, proba_arm3)
arm3_loss  = log_loss(y_test, proba_arm3)
arm3_f1    = f1_score(y_test, (proba_arm3 >= 0.5).astype(int), zero_division=0)

print(f"\n  Test AUC:     {arm3_auc:.4f}")
print(f"  Test LogLoss: {arm3_loss:.4f}")
print(f"  Test F1:      {arm3_f1:.4f}")

# ── Feature importance ────────────────────────────────────────────────────────
fi = pd.DataFrame({
    "feature": ALL_FEATS,
    "importance": model_arm3.feature_importances_,
}).sort_values("importance", ascending=False)
print(f"\n  Top-15 features:\n{fi.head(15).to_string(index=False)}")
fi.to_csv(MODELS / "arm3_feature_importance.csv", index=False)

# ── Save ──────────────────────────────────────────────────────────────────────
joblib.dump(model_arm3, MODELS / "arm3_history_plus_planets.pkl")

arm3_metrics = {
    "cv_auc_mean": float(np.mean(cv_aucs)),
    "cv_auc_std":  float(np.std(cv_aucs)),
    "cv_loss_mean": float(np.mean(cv_losses)),
    "cv_loss_std":  float(np.std(cv_losses)),
    "cv_auc_folds": cv_aucs,
    "cv_loss_folds": cv_losses,
    "test_auc": arm3_auc,
    "test_log_loss": arm3_loss,
    "test_f1": arm3_f1,
    "arm3_proba": proba_arm3.tolist(),
}

# Merge with arm1/arm2 metrics file
metrics_path = MODELS / "metrics_arm1_arm2.json"
if metrics_path.exists():
    with open(metrics_path) as f:
        all_metrics = json.load(f)
else:
    all_metrics = {}

all_metrics["arm3"] = arm3_metrics

with open(MODELS / "metrics_all.json", "w") as f:
    json.dump(all_metrics, f, indent=2)

print("\nPhase 2 done.")
print(f"   Model saved : models/arm3_history_plus_planets.pkl")
print(f"   Metrics saved: models/metrics_all.json")
print(f"\n  ARM3 AUC: {arm3_auc:.4f}")

# Load arm2 for comparison
if (MODELS / "metrics_arm1_arm2.json").exists():
    with open(MODELS / "metrics_arm1_arm2.json") as f:
        prev = json.load(f)
    arm2_auc = prev["arm2"]["test_auc"]
    print(f"  ARM2 AUC: {arm2_auc:.4f}")
    print(f"  Delta ARM3-ARM2: {arm3_auc - arm2_auc:+.4f}")
