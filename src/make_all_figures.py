"""
ORRERY -- Full Visualization Suite
Generates ALL proof-of-work graphs for the research project.
Run: python src/make_all_figures.py
"""

import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
from pathlib import Path
from sklearn.metrics import (
    roc_auc_score, log_loss, f1_score,
    roc_curve, precision_recall_curve,
    confusion_matrix, ConfusionMatrixDisplay,
    average_precision_score,
)
from sklearn.calibration import calibration_curve

ROOT    = Path(__file__).resolve().parent.parent
MODELS  = ROOT / "models"
DATA    = ROOT / "data"
FIGURES = ROOT / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

# ── Style ─────────────────────────────────────────────────────────────────────
BG       = "#0d1117"
PANEL    = "#161b22"
C1       = "#5c6370"   # Arm 1
C2       = "#58a6ff"   # Arm 2
C3       = "#f0883e"   # Arm 3
CRED     = "#ff6b6b"
CGREEN   = "#3fb950"
CGOLD    = "#e3b341"
WHITE    = "#e6edf3"
GREY     = "#8b949e"

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor":   PANEL,
    "axes.edgecolor":   "#30363d",
    "axes.labelcolor":  WHITE,
    "xtick.color":      GREY,
    "ytick.color":      GREY,
    "text.color":       WHITE,
    "grid.color":       "#21262d",
    "grid.alpha":       1.0,
    "font.family":      "DejaVu Sans",
    "legend.facecolor": "#161b22",
    "legend.edgecolor": "#30363d",
})

def save(fig, name, dpi=150):
    path = FIGURES / name
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"  Saved: figures/{name}")

# ── Load everything ───────────────────────────────────────────────────────────
print("Loading data and models...")
train = pd.read_csv(DATA / "train.csv", low_memory=False)
test  = pd.read_csv(DATA / "test.csv",  low_memory=False)
meta  = json.loads((DATA / "meta.json").read_text())
with open(MODELS / "metrics_all.json") as f:
    m = json.load(f)

TARGET    = meta["target"]
H_FEATS   = meta["history_features"]
P_FEATS   = meta["planet_features"]
ALL_FEATS = meta["all_features"]

arm1 = m["arm1"]
arm2 = m["arm2"]
arm3 = m["arm3"]

y_test   = np.array(m["y_test"])
p_arm1   = np.array(m["arm1_proba"])
p_arm2   = np.array(m["arm2_proba"])
p_arm3   = np.array(m["arm3"]["arm3_proba"])

model2 = joblib.load(MODELS / "arm2_history_only.pkl")
model3 = joblib.load(MODELS / "arm3_history_plus_planets.pkl")
fi2    = pd.read_csv(MODELS / "arm2_feature_importance.csv")
fi3    = pd.read_csv(MODELS / "arm3_feature_importance.csv")

stats  = json.loads((MODELS / "stats_report.json").read_text())
print("  Done.")

# ─────────────────────────────────────────────────────────────────────────────
# FIG 1 -- MASTER DASHBOARD (2x3 grid)
# ─────────────────────────────────────────────────────────────────────────────
print("\n[1/10] Master Dashboard...")
fig = plt.figure(figsize=(18, 11), facecolor=BG)
gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

# 1a -- AUC bar
ax = fig.add_subplot(gs[0, 0])
arms_labels = ["ARM 1\nNaive", "ARM 2\nHistory", "ARM 3\nPlanets"]
aucs = [arm1["auc"], arm2["test_auc"], arm3["test_auc"]]
bars = ax.bar(arms_labels, aucs, color=[C1, C2, C3], width=0.5)
for bar, val in zip(bars, aucs):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
            f"{val:.4f}", ha="center", va="bottom", fontsize=10, fontweight="bold", color=WHITE)
ax.set_ylim(0.3, 1.0)
ax.set_ylabel("ROC-AUC")
ax.set_title("ROC-AUC by Arm", fontweight="bold")
ax.yaxis.grid(True)
ax.set_axisbelow(True)

# 1b -- ROC curves
ax = fig.add_subplot(gs[0, 1])
for label, proba, color in [("Arm 1", p_arm1, C1), ("Arm 2", p_arm2, C2), ("Arm 3", p_arm3, C3)]:
    fpr, tpr, _ = roc_curve(y_test, proba)
    auc = roc_auc_score(y_test, proba)
    ax.plot(fpr, tpr, color=color, lw=2, label=f"{label} (AUC={auc:.4f})")
ax.plot([0,1],[0,1],"--", color=GREY, alpha=0.5, label="Random")
ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curves -- All 3 Arms", fontweight="bold")
ax.legend(fontsize=8)
ax.grid(True)

# 1c -- Precision-Recall curves
ax = fig.add_subplot(gs[0, 2])
for label, proba, color in [("Arm 2", p_arm2, C2), ("Arm 3", p_arm3, C3)]:
    prec, rec, _ = precision_recall_curve(y_test, proba)
    ap = average_precision_score(y_test, proba)
    ax.plot(rec, prec, color=color, lw=2, label=f"{label} (AP={ap:.4f})")
base_pr = y_test.mean()
ax.axhline(base_pr, color=C1, linestyle="--", alpha=0.7, label=f"Baseline={base_pr:.3f}")
ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
ax.set_title("Precision-Recall Curves", fontweight="bold")
ax.legend(fontsize=8)
ax.grid(True)

# 1d -- CV fold AUC comparison
ax = fig.add_subplot(gs[1, 0])
folds = np.arange(1, 6)
ax.plot(folds, arm2["cv_auc_folds"], "o-", color=C2, lw=2, label="Arm 2")
ax.plot(folds, arm3["cv_auc_folds"], "s-", color=C3, lw=2, label="Arm 3")
ax.axhline(np.mean(arm2["cv_auc_folds"]), color=C2, linestyle="--", alpha=0.5)
ax.axhline(np.mean(arm3["cv_auc_folds"]), color=C3, linestyle="--", alpha=0.5)
ax.set_xlabel("CV Fold"); ax.set_ylabel("AUC")
ax.set_title("Cross-Validation AUC per Fold", fontweight="bold")
ax.set_xticks(folds)
ax.legend(fontsize=9)
ax.grid(True)

# 1e -- Feature importance (top 10, arm 3)
ax = fig.add_subplot(gs[1, 1])
top = fi3.sort_values("importance", ascending=False).head(10)
planet_set = set(P_FEATS)
bar_colors = [C3 if f in planet_set else C2 for f in top["feature"]]
ax.barh(range(len(top)), top["importance"].values[::-1], color=bar_colors[::-1], alpha=0.9)
ax.set_yticks(range(len(top)))
ax.set_yticklabels(top["feature"].values[::-1], fontsize=8)
ax.set_title("Top-10 Features (Arm 3)", fontweight="bold")
ax.set_xlabel("Importance")
ax.grid(True, axis="x")
legend_patches = [mpatches.Patch(color=C2, label="History"), mpatches.Patch(color=C3, label="Planet")]
ax.legend(handles=legend_patches, fontsize=8)

# 1f -- Stats summary text box
ax = fig.add_subplot(gs[1, 2])
ax.axis("off")
delta = stats["arm3_vs_arm2_delta"]
boot  = stats["bootstrap"]
perm  = stats["permutation"]
sig_boot = "SIGNIFICANT" if boot["p_value_one_sided"] < 0.05 else "NOT SIGNIFICANT"
sig_perm = "SIGNIFICANT" if perm["p_value"] < 0.05 else "NOT SIGNIFICANT"
summary = (
    f"STATISTICAL SUMMARY\n"
    f"{'─'*30}\n\n"
    f"ARM 1 AUC:   {arm1['auc']:.4f}\n"
    f"ARM 2 AUC:   {arm2['test_auc']:.4f}\n"
    f"ARM 3 AUC:   {arm3['test_auc']:.4f}\n\n"
    f"Delta ARM2-ARM1: +{arm2['test_auc']-arm1['auc']:.4f}\n"
    f"Delta ARM3-ARM2: {delta:+.4f}\n\n"
    f"Bootstrap 95% CI:\n"
    f"  [{boot['ci_95_lo']:+.4f}, {boot['ci_95_hi']:+.4f}]\n"
    f"  p = {boot['p_value_one_sided']:.4f}  {sig_boot}\n\n"
    f"Permutation test:\n"
    f"  p = {perm['p_value']:.4f}  {sig_perm}\n\n"
    f"Train: 41,400 rows (1900-2014)\n"
    f"Test:  2,520 rows (2015-2021)"
)
ax.text(0.05, 0.95, summary, transform=ax.transAxes,
        fontsize=9, va="top", ha="left", color=WHITE,
        fontfamily="monospace",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#1c2128", edgecolor="#30363d"))

fig.suptitle("ORRERY -- 3-Arm Experiment: Master Dashboard", fontsize=16,
             fontweight="bold", color=WHITE, y=0.99)
save(fig, "00_master_dashboard.png", dpi=130)

# ─────────────────────────────────────────────────────────────────────────────
# FIG 2 -- ROC CURVES (large, detailed)
# ─────────────────────────────────────────────────────────────────────────────
print("[2/10] ROC Curves (detailed)...")
fig, axes = plt.subplots(1, 2, figsize=(14, 6), facecolor=BG)

for ax, (arm_label, proba, color, arm_data) in zip(
    axes,
    [("Arm 2 -- History Only", p_arm2, C2, arm2),
     ("Arm 3 -- History + Planets", p_arm3, C3, arm3)]
):
    fpr, tpr, thresholds = roc_curve(y_test, proba)
    auc = roc_auc_score(y_test, proba)

    # Shade under curve
    ax.fill_between(fpr, tpr, alpha=0.15, color=color)
    ax.plot(fpr, tpr, color=color, lw=2.5, label=f"AUC = {auc:.4f}")
    ax.plot([0,1],[0,1],"--", color=GREY, alpha=0.5, lw=1, label="Random (AUC=0.5)")

    # Mark best threshold (Youden's J)
    j = tpr - fpr
    best_idx = np.argmax(j)
    ax.scatter(fpr[best_idx], tpr[best_idx], color=CRED, s=80, zorder=5,
               label=f"Best threshold={thresholds[best_idx]:.3f}")
    ax.annotate(f"({fpr[best_idx]:.2f}, {tpr[best_idx]:.2f})",
                (fpr[best_idx], tpr[best_idx]), textcoords="offset points",
                xytext=(10,-15), color=CRED, fontsize=8)

    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate", fontsize=11)
    ax.set_title(arm_label, fontsize=12, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.05)

fig.suptitle("ORRERY -- ROC Curves with Optimal Thresholds", fontsize=14,
             fontweight="bold", y=1.01)
save(fig, "01_roc_curves_detailed.png")

# ─────────────────────────────────────────────────────────────────────────────
# FIG 3 -- PRECISION-RECALL CURVES
# ─────────────────────────────────────────────────────────────────────────────
print("[3/10] Precision-Recall Curves...")
fig, ax = plt.subplots(figsize=(9, 6), facecolor=BG)

for arm_label, proba, color in [
    ("Arm 1 -- Naive", p_arm1, C1),
    ("Arm 2 -- History Only", p_arm2, C2),
    ("Arm 3 -- History + Planets", p_arm3, C3),
]:
    prec, rec, _ = precision_recall_curve(y_test, proba)
    ap = average_precision_score(y_test, proba)
    ax.plot(rec, prec, color=color, lw=2.5, label=f"{arm_label}  AP={ap:.4f}")
    ax.fill_between(rec, prec, alpha=0.08, color=color)

base_pr = y_test.mean()
ax.axhline(base_pr, color=GREY, linestyle="--", alpha=0.6, label=f"No-skill baseline = {base_pr:.3f}")

ax.set_xlabel("Recall", fontsize=12)
ax.set_ylabel("Precision", fontsize=12)
ax.set_title("ORRERY -- Precision-Recall Curves (All Arms)", fontsize=13, fontweight="bold")
ax.legend(fontsize=10)
ax.grid(True)
ax.set_xlim(0, 1.05)
ax.set_ylim(0, 1.05)
save(fig, "02_precision_recall.png")

# ─────────────────────────────────────────────────────────────────────────────
# FIG 4 -- CONFUSION MATRICES
# ─────────────────────────────────────────────────────────────────────────────
print("[4/10] Confusion Matrices...")
fig, axes = plt.subplots(1, 3, figsize=(15, 5), facecolor=BG)

for ax, (arm_label, proba, color) in zip(
    axes,
    [("Arm 1 -- Naive", p_arm1, C1),
     ("Arm 2 -- History", p_arm2, C2),
     ("Arm 3 -- Planets", p_arm3, C3)]
):
    y_pred = (proba >= 0.5).astype(int)
    cm = confusion_matrix(y_test, y_pred)
    # Custom colormap
    cmap = LinearSegmentedColormap.from_list("orrery", [PANEL, color])
    im = ax.imshow(cm, cmap=cmap, aspect="auto")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    fontsize=16, fontweight="bold",
                    color="white" if cm[i,j] > cm.max()*0.5 else GREY)
    ax.set_xticks([0,1]); ax.set_yticks([0,1])
    ax.set_xticklabels(["Pred 0","Pred 1"]); ax.set_yticklabels(["True 0","True 1"])
    ax.set_title(arm_label, fontsize=11, fontweight="bold")
    f1 = f1_score(y_test, y_pred, zero_division=0)
    prec_s = (cm[1,1]/(cm[0,1]+cm[1,1]+1e-9))
    rec_s  = (cm[1,1]/(cm[1,0]+cm[1,1]+1e-9))
    ax.set_xlabel(f"F1={f1:.3f}  P={prec_s:.3f}  R={rec_s:.3f}", fontsize=9)

fig.suptitle("ORRERY -- Confusion Matrices at 0.5 Threshold", fontsize=13, fontweight="bold")
save(fig, "03_confusion_matrices.png")

# ─────────────────────────────────────────────────────────────────────────────
# FIG 5 -- CALIBRATION (large)
# ─────────────────────────────────────────────────────────────────────────────
print("[5/10] Calibration curves...")
fig, axes = plt.subplots(1, 2, figsize=(13, 6), facecolor=BG)

# Left: calibration curves
ax = axes[0]
for arm_label, proba, color in [
    ("Arm 2 -- History", p_arm2, C2),
    ("Arm 3 -- Planets", p_arm3, C3),
]:
    frac_pos, mean_pred = calibration_curve(y_test, proba, n_bins=10, strategy="uniform")
    ax.plot(mean_pred, frac_pos, "o-", color=color, lw=2, markersize=7, label=arm_label)
    ax.fill_between(mean_pred, frac_pos, mean_pred, alpha=0.1, color=color)

ax.plot([0,1],[0,1],"--", color=WHITE, alpha=0.4, label="Perfect calibration")
ax.set_xlabel("Mean Predicted Probability", fontsize=11)
ax.set_ylabel("Fraction of Positives", fontsize=11)
ax.set_title("Calibration Curves", fontsize=12, fontweight="bold")
ax.legend(fontsize=10)
ax.grid(True)

# Right: prediction distribution
ax = axes[1]
bins = np.linspace(0, 1, 30)
ax.hist(p_arm2[y_test==0], bins=bins, alpha=0.6, color=C2, label="Arm2 Negative class", density=True)
ax.hist(p_arm2[y_test==1], bins=bins, alpha=0.6, color=CGREEN, label="Arm2 Positive class", density=True)
ax.hist(p_arm3[y_test==0], bins=bins, alpha=0.4, color=C3, label="Arm3 Negative class", density=True, linestyle="--")
ax.hist(p_arm3[y_test==1], bins=bins, alpha=0.4, color=CGOLD, label="Arm3 Positive class", density=True, linestyle="--")
ax.set_xlabel("Predicted Probability", fontsize=11)
ax.set_ylabel("Density", fontsize=11)
ax.set_title("Prediction Score Distribution\n(Positive vs Negative class)", fontsize=12, fontweight="bold")
ax.legend(fontsize=8)
ax.grid(True)

fig.suptitle("ORRERY -- Calibration & Score Distributions", fontsize=13, fontweight="bold")
save(fig, "04_calibration_scores.png")

# ─────────────────────────────────────────────────────────────────────────────
# FIG 6 -- FEATURE IMPORTANCE (full comparison, all features)
# ─────────────────────────────────────────────────────────────────────────────
print("[6/10] Feature importance comparison...")
fig, axes = plt.subplots(1, 2, figsize=(16, 8), facecolor=BG)
planet_set = set(P_FEATS)

for ax, (fi_df, label, color, arm_color) in zip(
    axes,
    [(fi2, "Arm 2 -- History Only", C2, C2),
     (fi3, "Arm 3 -- History + Planets", C3, C3)]
):
    top = fi_df.sort_values("importance", ascending=True).tail(15)
    colors = [C3 if f in planet_set else C2 for f in top["feature"]]
    bars = ax.barh(range(len(top)), top["importance"].values, color=colors, alpha=0.9, height=0.7)
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(top["feature"].values, fontsize=9)
    ax.set_title(label, fontsize=12, fontweight="bold")
    ax.set_xlabel("Feature Importance (XGBoost gain)", fontsize=10)

    # Value labels
    for i, (bar, val) in enumerate(zip(bars, top["importance"].values)):
        ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2,
                f"{val:.3f}", va="center", fontsize=7, color=GREY)
    ax.grid(True, axis="x")

legend_patches = [
    mpatches.Patch(color=C2, label="History Feature"),
    mpatches.Patch(color=C3, label="Planet Feature"),
]
axes[1].legend(handles=legend_patches, loc="lower right", fontsize=10)
fig.suptitle("ORRERY -- Feature Importance (Top 15 per Arm)\nOrange = Planetary Features",
             fontsize=13, fontweight="bold")
save(fig, "05_feature_importance_full.png")

# ─────────────────────────────────────────────────────────────────────────────
# FIG 7 -- PLANETARY FEATURE CONTRIBUTION DEEP DIVE
# ─────────────────────────────────────────────────────────────────────────────
print("[7/10] Planetary feature deep dive...")
# Get only planet features from arm3 importance
fi3_planet = fi3[fi3["feature"].isin(planet_set)].sort_values("importance", ascending=False)
fi2_planet = fi2[fi2["feature"].isin(planet_set)].sort_values("importance", ascending=False)

fig, axes = plt.subplots(1, 2, figsize=(14, 7), facecolor=BG)

# Left: All planet importances in Arm 3
ax = axes[0]
colors_p = [C3 if "sign" in f else CGOLD if "retrograde" in f else CRED
            for f in fi3_planet["feature"]]
bars = ax.barh(range(len(fi3_planet)), fi3_planet["importance"].values[::-1],
               color=colors_p[::-1], alpha=0.9)
ax.set_yticks(range(len(fi3_planet)))
ax.set_yticklabels(fi3_planet["feature"].values[::-1], fontsize=9)
ax.set_title("All Planetary Feature Importances\n(Arm 3)", fontsize=11, fontweight="bold")
ax.set_xlabel("Importance")
ax.grid(True, axis="x")
legend_patches = [
    mpatches.Patch(color=C3, label="Sign position"),
    mpatches.Patch(color=CGOLD, label="Retrograde flag"),
    mpatches.Patch(color=CRED, label="Aspect"),
]
ax.legend(handles=legend_patches, fontsize=9)

# Right: Planet importance rank in arm2 vs arm3
ax = axes[1]
merged = pd.merge(fi2.rename(columns={"importance":"arm2"}),
                  fi3.rename(columns={"importance":"arm3"}), on="feature", how="inner")
merged = merged[merged["feature"].isin(planet_set)].sort_values("arm3", ascending=False)
x = np.arange(len(merged))
width = 0.35
ax.bar(x - width/2, merged["arm2"].values, width, label="Arm 2 (no planets)", color=C2, alpha=0.8)
ax.bar(x + width/2, merged["arm3"].values, width, label="Arm 3 (with planets)", color=C3, alpha=0.8)
ax.set_xticks(x)
ax.set_xticklabels(merged["feature"].values, rotation=45, ha="right", fontsize=8)
ax.set_ylabel("Feature Importance")
ax.set_title("Planet Feature Importance:\nArm 2 (residual) vs Arm 3 (active)", fontsize=11, fontweight="bold")
ax.legend(fontsize=9)
ax.grid(True, axis="y")

fig.suptitle("ORRERY -- Planetary Feature Analysis", fontsize=13, fontweight="bold")
save(fig, "06_planetary_features_deep_dive.png")

# ─────────────────────────────────────────────────────────────────────────────
# FIG 8 -- BOOTSTRAP DISTRIBUTION (large)
# ─────────────────────────────────────────────────────────────────────────────
print("[8/10] Bootstrap distribution (re-running)...")
N_BOOT = 10_000
rng = np.random.default_rng(42)
n   = len(y_test)
boot_deltas = []
for _ in range(N_BOOT):
    idx = rng.integers(0, n, size=n)
    yt  = y_test[idx]
    if yt.sum() == 0 or yt.sum() == n:
        continue
    d = roc_auc_score(yt, p_arm3[idx]) - roc_auc_score(yt, p_arm2[idx])
    boot_deltas.append(d)
boot_deltas = np.array(boot_deltas)
obs_delta   = stats["arm3_vs_arm2_delta"]
ci_lo       = np.percentile(boot_deltas, 2.5)
ci_hi       = np.percentile(boot_deltas, 97.5)
p_boot      = float((boot_deltas <= 0).mean())

fig, axes = plt.subplots(1, 2, figsize=(14, 6), facecolor=BG)

ax = axes[0]
ax.hist(boot_deltas, bins=100, color=C3, alpha=0.8, edgecolor="none")
ax.axvline(obs_delta, color=CRED, lw=2.5, label=f"Observed Delta = {obs_delta:+.4f}")
ax.axvline(0, color=WHITE, lw=1.5, linestyle="--", alpha=0.7, label="Zero (no effect)")
ax.axvspan(ci_lo, ci_hi, alpha=0.15, color=CGOLD, label=f"95% CI [{ci_lo:+.4f}, {ci_hi:+.4f}]")
ax.set_xlabel("Bootstrap Delta AUC (Arm3 − Arm2)", fontsize=11)
ax.set_ylabel("Count", fontsize=11)
ax.set_title(f"Bootstrap Distribution\np={p_boot:.4f} (one-sided)", fontsize=12, fontweight="bold")
ax.legend(fontsize=9)
ax.grid(True)

# Cumulative distribution
ax = axes[1]
sorted_d = np.sort(boot_deltas)
ax.plot(sorted_d, np.linspace(0,1,len(sorted_d)), color=C3, lw=2.5)
ax.axvline(0, color=WHITE, lw=1.5, linestyle="--", alpha=0.7)
ax.axvline(obs_delta, color=CRED, lw=2.5, label=f"Observed Delta = {obs_delta:+.4f}")
ax.axhline(0.5, color=GREY, lw=1, linestyle=":", alpha=0.5)
ax.fill_betweenx([0,1], ci_lo, ci_hi, alpha=0.15, color=CGOLD)
ax.set_xlabel("Delta AUC (Arm3 − Arm2)", fontsize=11)
ax.set_ylabel("Cumulative Probability", fontsize=11)
ax.set_title("CDF of Bootstrap Delta AUC\n(fraction below zero = p-value)", fontsize=12, fontweight="bold")
ax.legend(fontsize=9)
ax.grid(True)

fig.suptitle("ORRERY -- Statistical Test: Does Planetary Data Add Signal?", fontsize=13, fontweight="bold")
save(fig, "07_bootstrap_stats.png")

# ─────────────────────────────────────────────────────────────────────────────
# FIG 9 -- PREDICTION ERROR ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────
print("[9/10] Error analysis...")
test_df = pd.read_csv(DATA / "test.csv", low_memory=False)
test_df["p_arm2"] = p_arm2
test_df["p_arm3"] = p_arm3
test_df["delta"]  = p_arm3 - p_arm2
test_df["label"]  = y_test

fig, axes = plt.subplots(2, 2, figsize=(14, 10), facecolor=BG)

# 9a -- Arm3-Arm2 delta by event class
ax = axes[0,0]
ec_delta = test_df.groupby("event_class")["delta"].mean().sort_values(ascending=False)
ec_counts = test_df.groupby("event_class")["delta"].count()
top_classes = ec_delta[ec_counts > 5].head(15)
colors_ec = [C3 if v > 0 else CRED for v in top_classes.values]
ax.barh(range(len(top_classes)), top_classes.values[::-1], color=colors_ec[::-1], alpha=0.85)
ax.set_yticks(range(len(top_classes)))
ax.set_yticklabels([str(x) for x in top_classes.index[::-1]], fontsize=8)
ax.axvline(0, color=WHITE, lw=1, linestyle="--", alpha=0.5)
ax.set_xlabel("Mean Delta Prob (Arm3 - Arm2)")
ax.set_title("Arm3 vs Arm2: Prob Delta by Event Class\n(positive = planets helped)", fontsize=10, fontweight="bold")
ax.grid(True, axis="x")

# 9b -- Arm2 vs Arm3 scatter (per prediction)
ax = axes[0,1]
mask_pos = y_test == 1
mask_neg = y_test == 0
ax.scatter(p_arm2[mask_neg], p_arm3[mask_neg], c=C2, alpha=0.3, s=6, label="True Neg")
ax.scatter(p_arm2[mask_pos], p_arm3[mask_pos], c=C3, alpha=0.4, s=6, label="True Pos")
ax.plot([0,1],[0,1],"--", color=WHITE, alpha=0.4, lw=1)
ax.set_xlabel("Arm 2 Predicted Prob")
ax.set_ylabel("Arm 3 Predicted Prob")
ax.set_title("Arm 2 vs Arm 3 Predictions\n(above diagonal = ARM3 more confident)", fontsize=10, fontweight="bold")
ax.legend(fontsize=9)
ax.grid(True)

# 9c -- Residual plot (predicted vs actual)
ax = axes[1,0]
bins = np.linspace(0, 1, 15)
bin_centers = (bins[:-1] + bins[1:]) / 2
for proba, color, label in [(p_arm2, C2, "Arm 2"), (p_arm3, C3, "Arm 3")]:
    bin_idx = np.digitize(proba, bins) - 1
    bin_idx = np.clip(bin_idx, 0, len(bins)-2)
    means = [y_test[bin_idx==i].mean() if (bin_idx==i).sum()>0 else np.nan for i in range(len(bins)-1)]
    ax.plot(bin_centers, means, "o-", color=color, lw=2, label=label, markersize=6)
ax.plot([0,1],[0,1],"--", color=WHITE, alpha=0.4, lw=1, label="Perfect")
ax.set_xlabel("Mean Predicted Probability (binned)")
ax.set_ylabel("Observed Positive Rate")
ax.set_title("Reliability Diagram (Calibration)\nBinned actual vs predicted", fontsize=10, fontweight="bold")
ax.legend(fontsize=9)
ax.grid(True)

# 9d -- Horizon day breakdown
ax = axes[1,1]
hz_auc2, hz_auc3, hz_labels = [], [], []
for hz in sorted(test_df["horizon_days"].unique()):
    mask = test_df["horizon_days"] == hz
    if mask.sum() < 10:
        continue
    yt = y_test[mask.values]
    if yt.sum() == 0 or yt.sum() == mask.sum():
        continue
    hz_auc2.append(roc_auc_score(yt, p_arm2[mask.values]))
    hz_auc3.append(roc_auc_score(yt, p_arm3[mask.values]))
    hz_labels.append(f"{int(hz)}d")
x = np.arange(len(hz_labels))
ax.bar(x - 0.2, hz_auc2, 0.4, color=C2, label="Arm 2", alpha=0.9)
ax.bar(x + 0.2, hz_auc3, 0.4, color=C3, label="Arm 3", alpha=0.9)
ax.set_xticks(x); ax.set_xticklabels(hz_labels, fontsize=10)
ax.set_ylabel("AUC")
ax.set_title("AUC by Forecast Horizon\n(30d / 90d / 365d)", fontsize=10, fontweight="bold")
ax.legend(fontsize=10)
ax.grid(True, axis="y")
ax.set_ylim(0.5, 1.0)

fig.suptitle("ORRERY -- Prediction Error & Subgroup Analysis", fontsize=13, fontweight="bold")
save(fig, "08_error_analysis.png")

# ─────────────────────────────────────────────────────────────────────────────
# FIG 10 -- TIMELINE: AUC over time
# ─────────────────────────────────────────────────────────────────────────────
print("[10/10] AUC over time (train set rolling)...")
# Rolling AUC by year on TRAIN set
train_df = pd.read_csv(DATA / "train.csv", low_memory=False)
train_df["as_of_date"] = pd.to_datetime(train_df["as_of_date"], errors="coerce")
train_df["year"] = train_df["as_of_date"].dt.year

model2_tr = joblib.load(MODELS / "arm2_history_only.pkl")
model3_tr = joblib.load(MODELS / "arm3_history_plus_planets.pkl")

years = sorted(train_df["year"].unique())
# Evaluate on rolling 5-year windows
window = 10
roll_years, roll_auc2, roll_auc3 = [], [], []
for yr in years:
    if yr < years[0] + window:
        continue
    mask = (train_df["year"] > yr - window) & (train_df["year"] <= yr)
    sub  = train_df[mask]
    if sub[TARGET].sum() < 5 or (len(sub) - sub[TARGET].sum()) < 5:
        continue
    Xh = sub[H_FEATS].fillna(0)
    Xa = sub[ALL_FEATS].fillna(0)
    yt = sub[TARGET]
    try:
        roll_auc2.append(roc_auc_score(yt, model2_tr.predict_proba(Xh)[:,1]))
        roll_auc3.append(roc_auc_score(yt, model3_tr.predict_proba(Xa)[:,1]))
        roll_years.append(yr)
    except Exception:
        pass

fig, axes = plt.subplots(2, 1, figsize=(13, 9), facecolor=BG)

ax = axes[0]
ax.plot(roll_years, roll_auc2, color=C2, lw=2.5, label="Arm 2 -- History Only", marker="o", markersize=4)
ax.plot(roll_years, roll_auc3, color=C3, lw=2.5, label="Arm 3 -- Hist + Planets", marker="s", markersize=4)
ax.fill_between(roll_years, roll_auc2, roll_auc3,
                where=[a3>a2 for a2,a3 in zip(roll_auc2,roll_auc3)],
                alpha=0.2, color=C3, label="ARM3 > ARM2")
ax.fill_between(roll_years, roll_auc2, roll_auc3,
                where=[a3<=a2 for a2,a3 in zip(roll_auc2,roll_auc3)],
                alpha=0.2, color=CRED, label="ARM2 > ARM3")
ax.set_ylabel("ROC-AUC")
ax.set_title(f"Rolling {window}-Year AUC over Training History", fontsize=12, fontweight="bold")
ax.legend(fontsize=10)
ax.grid(True)
ax.set_ylim(0.3, 1.05)

# Delta over time
ax = axes[1]
deltas = [a3-a2 for a2,a3 in zip(roll_auc2,roll_auc3)]
ax.bar(roll_years, deltas, color=[C3 if d>0 else CRED for d in deltas], alpha=0.8, width=0.9)
ax.axhline(0, color=WHITE, lw=1.5, linestyle="--", alpha=0.7)
ax.set_xlabel("Year (end of rolling window)")
ax.set_ylabel("Delta AUC (Arm3 − Arm2)")
ax.set_title("Planet Signal Delta Over Time\n(positive = planets add value that year)", fontsize=12, fontweight="bold")
ax.grid(True, axis="y")

fig.suptitle("ORRERY -- Historical Accuracy Timeline", fontsize=13, fontweight="bold", y=1.01)
save(fig, "09_accuracy_timeline.png")

# ─────────────────────────────────────────────────────────────────────────────
# SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("ALL FIGURES SAVED")
print("="*60)
figs = list(FIGURES.glob("*.png"))
for f in sorted(figs):
    size_kb = f.stat().st_size // 1024
    print(f"  {f.name:<45} {size_kb:>4} KB")
print(f"\nTotal: {len(figs)} figures in figures/")
