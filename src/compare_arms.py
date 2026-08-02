"""
Phase 3 -- Statistical comparison across arms + figure generation
Bootstrap permutation test on Arm2 vs Arm3 AUC delta.
Outputs figures/metric_by_arm.png, feature_importance_comparison.png, calibration.png
"""

import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_auc_score

ROOT    = Path(__file__).resolve().parent.parent
MODELS  = ROOT / "models"
FIGURES = ROOT / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

# ── Load all metrics ──────────────────────────────────────────────────────────
with open(MODELS / "metrics_all.json") as f:
    m = json.load(f)

arm1 = m["arm1"]
arm2 = m["arm2"]
arm3 = m["arm3"]
y_test      = np.array(m["y_test"])
p_arm1      = np.array(m["arm1_proba"])
p_arm2      = np.array(m["arm2_proba"])
p_arm3      = np.array(m["arm3"]["arm3_proba"])

# ── Bootstrap AUC delta: Arm3 - Arm2 ─────────────────────────────────────────
print("Running bootstrap test on Arm3-Arm2 AUC delta ...")
N_BOOT = 10_000
rng    = np.random.default_rng(42)
n      = len(y_test)

boot_deltas = []
for _ in range(N_BOOT):
    idx = rng.integers(0, n, size=n)
    yt  = y_test[idx]
    if yt.sum() == 0 or yt.sum() == n:
        continue
    d = roc_auc_score(yt, p_arm3[idx]) - roc_auc_score(yt, p_arm2[idx])
    boot_deltas.append(d)

boot_deltas = np.array(boot_deltas)
delta_mean  = boot_deltas.mean()
delta_ci_lo = np.percentile(boot_deltas, 2.5)
delta_ci_hi = np.percentile(boot_deltas, 97.5)
# One-sided p-value: fraction of bootstraps where delta <= 0
p_value = float((boot_deltas <= 0).mean())

print(f"  Arm3-Arm2 AUC delta: {delta_mean:+.4f}  "
      f"95% CI [{delta_ci_lo:+.4f}, {delta_ci_hi:+.4f}]  p={p_value:.4f}")

# ── Permutation test (Arm3-Arm2) ──────────────────────────────────────────────
print("Running permutation test ...")
N_PERM    = 5_000
obs_delta = arm3["test_auc"] - arm2["test_auc"]
perm_deltas = []
for _ in range(N_PERM):
    perm = rng.permutation(np.concatenate([p_arm2, p_arm3]))
    p2p  = perm[:n]
    p3p  = perm[n:]
    if y_test.sum() == 0 or y_test.sum() == n:
        continue
    perm_deltas.append(roc_auc_score(y_test, p3p) - roc_auc_score(y_test, p2p))

perm_deltas = np.array(perm_deltas)
perm_p      = float((perm_deltas >= obs_delta).mean())
print(f"  Permutation p-value: {perm_p:.4f}")

# ── Write stats report ────────────────────────────────────────────────────────
report = {
    "arm1_test_auc": arm1["auc"],
    "arm2_test_auc": arm2["test_auc"],
    "arm3_test_auc": arm3["test_auc"],
    "arm2_vs_arm1_delta": arm2["test_auc"] - arm1["auc"],
    "arm3_vs_arm2_delta": arm3["test_auc"] - arm2["test_auc"],
    "bootstrap": {
        "delta_mean": float(delta_mean),
        "ci_95_lo": float(delta_ci_lo),
        "ci_95_hi": float(delta_ci_hi),
        "p_value_one_sided": p_value,
    },
    "permutation": {
        "observed_delta": float(obs_delta),
        "p_value": perm_p,
        "n_permutations": N_PERM,
    },
}
with open(MODELS / "stats_report.json", "w") as f:
    json.dump(report, f, indent=2)
print(json.dumps(report, indent=2))

# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 1 -- Metric by arm (bar chart with error bars)
# ═══════════════════════════════════════════════════════════════════════════════
DARK_BG  = "#0d1117"
C_ARM1   = "#5c6370"
C_ARM2   = "#56b4e9"
C_ARM3   = "#e69f00"
C_ACCENT = "#ff6b6b"

fig, ax = plt.subplots(figsize=(10, 6), facecolor=DARK_BG)
ax.set_facecolor(DARK_BG)

arms  = ["Arm 1\n(Naive Baseline)", "Arm 2\n(History Only)", "Arm 3\n(History + Planets)"]
aucs  = [arm1["auc"], arm2["test_auc"], arm3["test_auc"]]
errs  = [0,
         arm2["cv_auc_std"],
         arm3["cv_auc_std"]]
colors = [C_ARM1, C_ARM2, C_ARM3]

bars = ax.bar(arms, aucs, color=colors, width=0.5,
              capsize=8, zorder=3,
              yerr=errs, error_kw=dict(ecolor="#ffffff", elinewidth=2, capthick=2))

# Value labels on bars
for bar, val in zip(bars, aucs):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.004,
            f"{val:.4f}", ha="center", va="bottom", color="white",
            fontsize=11, fontweight="bold")

# Annotate delta between arm2 and arm3
x2 = bars[1].get_x() + bars[1].get_width()/2
x3 = bars[2].get_x() + bars[2].get_width()/2
y_top = max(aucs) + 0.03
ax.annotate("", xy=(x3, y_top), xytext=(x2, y_top),
            arrowprops=dict(arrowstyle="<->", color=C_ACCENT, lw=2))
delta_txt = f"Delta = {obs_delta:+.4f}  p={perm_p:.3f}"
ax.text((x2+x3)/2, y_top + 0.003, delta_txt,
        ha="center", va="bottom", color=C_ACCENT, fontsize=10, fontweight="bold")

ax.set_ylim(max(0, min(aucs) - 0.05), max(aucs) + 0.07)
ax.set_ylabel("ROC-AUC (test set)", color="white", fontsize=12)
ax.set_title("ORRERY -- 3-Arm Predictive Experiment\nROC-AUC by Model Arm",
             color="white", fontsize=14, fontweight="bold", pad=15)
ax.tick_params(colors="white")
ax.spines[["top","right"]].set_visible(False)
ax.spines[["left","bottom"]].set_color("#444")
ax.yaxis.grid(True, color="#2a2a2a", zorder=0)
ax.set_axisbelow(True)

# CI annotation
ci_txt = (f"Bootstrap 95% CI on Delta(Arm3-Arm2): [{delta_ci_lo:+.4f}, {delta_ci_hi:+.4f}]\n"
          f"Bootstrap p={p_value:.4f}  |  Permutation p={perm_p:.4f}")
fig.text(0.5, 0.01, ci_txt, ha="center", color="#888", fontsize=9)

plt.tight_layout(rect=[0, 0.06, 1, 1])
fig.savefig(FIGURES / "metric_by_arm.png", dpi=150, bbox_inches="tight",
            facecolor=DARK_BG)
plt.close()
print("Saved figures/metric_by_arm.png")

# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 2 -- Feature importance comparison Arm2 vs Arm3
# ═══════════════════════════════════════════════════════════════════════════════
fi2 = pd.read_csv(MODELS / "arm2_feature_importance.csv")
fi3 = pd.read_csv(MODELS / "arm3_feature_importance.csv")

# Merge on feature name
merged = pd.merge(fi2.rename(columns={"importance":"arm2"}),
                  fi3.rename(columns={"importance":"arm3"}),
                  on="feature", how="outer").fillna(0)

# Flag planet features
planet_feats_set = set(json.loads((ROOT/"data/meta.json").read_text())["planet_features"])
merged["is_planet"] = merged["feature"].isin(planet_feats_set)

# Sort by arm3 importance, top 20
merged = merged.sort_values("arm3", ascending=False).head(20)

fig, axes = plt.subplots(1, 2, figsize=(14, 7), facecolor=DARK_BG)
for ax in axes:
    ax.set_facecolor(DARK_BG)

y = np.arange(len(merged))[::-1]
colors_arm2 = [C_ARM3 if p else C_ARM2 for p in merged["is_planet"]]
colors_arm3 = [C_ARM3 if p else C_ARM2 for p in merged["is_planet"]]

# Arm 2
ax = axes[0]
ax.barh(y, merged["arm2"].values, color=C_ARM2, alpha=0.9)
ax.set_yticks(y)
ax.set_yticklabels(merged["feature"].values, color="white", fontsize=8)
ax.set_title("Arm 2 -- History Only", color="white", fontsize=11, fontweight="bold")
ax.set_xlabel("Importance", color="white")
ax.tick_params(colors="white")
ax.spines[["top","right"]].set_color("#333")
ax.spines[["left","bottom"]].set_color("#444")
ax.xaxis.grid(True, color="#2a2a2a")

# Arm 3
ax = axes[1]
bar_colors = [C_ARM3 if p else C_ARM2 for p in merged["is_planet"]]
ax.barh(y, merged["arm3"].values, color=bar_colors, alpha=0.9)
ax.set_yticks(y)
ax.set_yticklabels(merged["feature"].values, color="white", fontsize=8)
ax.set_title("Arm 3 -- History + Planets", color="white", fontsize=11, fontweight="bold")
ax.set_xlabel("Importance", color="white")
ax.tick_params(colors="white")
ax.spines[["top","right"]].set_color("#333")
ax.spines[["left","bottom"]].set_color("#444")
ax.xaxis.grid(True, color="#2a2a2a")

legend_patches = [
    mpatches.Patch(color=C_ARM2, label="History Feature"),
    mpatches.Patch(color=C_ARM3, label="Planet Feature"),
]
axes[1].legend(handles=legend_patches, loc="lower right",
               facecolor="#1a1a2e", labelcolor="white", fontsize=9)

fig.suptitle("ORRERY -- Feature Importance: Arm 2 vs Arm 3\n(Orange = planetary feature)",
             color="white", fontsize=13, fontweight="bold")
plt.tight_layout()
fig.savefig(FIGURES / "feature_importance_comparison.png", dpi=150,
            bbox_inches="tight", facecolor=DARK_BG)
plt.close()
print("Saved figures/feature_importance_comparison.png")

# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 3 -- Calibration curves
# ═══════════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(8, 6), facecolor=DARK_BG)
ax.set_facecolor(DARK_BG)

for label, proba, color in [
    ("Arm 2 History", p_arm2, C_ARM2),
    ("Arm 3 Planets", p_arm3, C_ARM3),
]:
    frac_pos, mean_pred = calibration_curve(y_test, proba, n_bins=10,
                                             strategy="uniform")
    ax.plot(mean_pred, frac_pos, "o-", color=color, label=label, lw=2, markersize=6)

ax.plot([0,1],[0,1], "w--", alpha=0.4, label="Perfect calibration")
ax.set_xlabel("Mean Predicted Probability", color="white", fontsize=11)
ax.set_ylabel("Fraction of Positives", color="white", fontsize=11)
ax.set_title("ORRERY -- Calibration Curves\n(Arm 2 vs Arm 3)",
             color="white", fontsize=13, fontweight="bold")
ax.legend(facecolor="#1a1a2e", labelcolor="white", fontsize=10)
ax.tick_params(colors="white")
ax.spines[["top","right"]].set_color("#333")
ax.spines[["left","bottom"]].set_color("#444")
ax.grid(color="#2a2a2a")

plt.tight_layout()
fig.savefig(FIGURES / "calibration.png", dpi=150, bbox_inches="tight",
            facecolor=DARK_BG)
plt.close()
print("Saved figures/calibration.png")

# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 4 -- Bootstrap delta distribution
# ═══════════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(9, 5), facecolor=DARK_BG)
ax.set_facecolor(DARK_BG)

ax.hist(boot_deltas, bins=80, color=C_ARM3, alpha=0.8, edgecolor="none")
ax.axvline(obs_delta, color=C_ACCENT, lw=2, label=f"Observed Delta = {obs_delta:+.4f}")
ax.axvline(0, color="white", lw=1, linestyle="--", alpha=0.6, label="Zero (no effect)")
ax.axvline(delta_ci_lo, color="#aaa", lw=1, linestyle=":", alpha=0.7, label="95% CI")
ax.axvline(delta_ci_hi, color="#aaa", lw=1, linestyle=":")

ax.set_xlabel("Bootstrap Delta AUC (Arm3 − Arm2)", color="white", fontsize=11)
ax.set_ylabel("Count", color="white", fontsize=11)
ax.set_title(f"ORRERY -- Bootstrap Distribution of Arm3−Arm2 AUC Delta\n"
             f"p={p_value:.4f}  |  95% CI [{delta_ci_lo:+.4f}, {delta_ci_hi:+.4f}]",
             color="white", fontsize=12, fontweight="bold")
ax.legend(facecolor="#1a1a2e", labelcolor="white", fontsize=10)
ax.tick_params(colors="white")
ax.spines[["top","right"]].set_color("#333")
ax.spines[["left","bottom"]].set_color("#444")
ax.grid(color="#2a2a2a")

plt.tight_layout()
fig.savefig(FIGURES / "bootstrap_delta.png", dpi=150, bbox_inches="tight",
            facecolor=DARK_BG)
plt.close()
print("Saved figures/bootstrap_delta.png")

print(f"\nPhase 3 complete -- all figures saved to figures/")
print(f"\n{'='*60}")
print(f"FINAL RESULTS")
print(f"{'='*60}")
print(f"ARM 1 (Naive)           AUC = {arm1['auc']:.4f}")
print(f"ARM 2 (History)         AUC = {arm2['test_auc']:.4f}")
print(f"ARM 3 (Hist+Planets)    AUC = {arm3['test_auc']:.4f}")
print(f"")
print(f"Delta ARM2 vs ARM1: {arm2['test_auc']-arm1['auc']:+.4f}")
print(f"Delta ARM3 vs ARM2: {obs_delta:+.4f}")
print(f"Bootstrap p:    {p_value:.4f}  {'[SIGNIFICANT]' if p_value < 0.05 else '[NOT SIGNIFICANT]'}")
print(f"Permutation p:  {perm_p:.4f}  {'[SIGNIFICANT]' if perm_p < 0.05 else '[NOT SIGNIFICANT]'}")

print(f"{'='*60}")
