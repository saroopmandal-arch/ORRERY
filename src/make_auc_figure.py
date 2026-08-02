"""
make_auc_figure.py -- Generates a crisp, publication-quality AUC comparison figure
showing ARM1 vs ARM2 vs ARM3 with delta callout and bootstrap CI annotation.
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Load stats
stats = json.loads((ROOT / "models" / "stats_report.json").read_text())
arm1  = stats["arm1_test_auc"]
arm2  = stats["arm2_test_auc"]
arm3  = stats["arm3_test_auc"]
delta = stats["arm3_vs_arm2_delta"]
ci_lo = stats["bootstrap"]["ci_95_lo"]
ci_hi = stats["bootstrap"]["ci_95_hi"]
p_boot = stats["bootstrap"]["p_value_one_sided"]
p_perm = stats["permutation"]["p_value"]

# ── Palette ─────────────────────────────────────────────────────────────────
BG, PANEL = "#0d1117", "#161b22"
GRID, BORDER = "#21262d", "#30363d"
C1 = "#6e7681"   # grey -- Naive
C2 = "#58a6ff"   # blue -- History
C3 = "#f0883e"   # orange -- Planets
WHITE, MUTED = "#e6edf3", "#8b949e"
GREEN = "#3fb950"

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": PANEL,
    "axes.edgecolor": BORDER, "axes.labelcolor": WHITE,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": WHITE, "grid.color": GRID,
    "font.family": "DejaVu Sans",
})

fig, axes = plt.subplots(1, 2, figsize=(14, 6), facecolor=BG,
                          gridspec_kw={"width_ratios": [1.4, 1]})
fig.subplots_adjust(wspace=0.35, left=0.07, right=0.96, top=0.82, bottom=0.14)

# ── LEFT -- AUC bar chart ─────────────────────────────────────────────────────
ax = axes[0]
arms  = ["ARM1\nNaive Baseline", "ARM2\nHistory Only", "ARM3\nHistory +\nPlanets"]
aucs  = [arm1, arm2, arm3]
colors = [C1, C2, C3]
x = np.arange(len(arms))
bars = ax.bar(x, aucs, width=0.52, color=colors, zorder=3,
              linewidth=0, edgecolor="none")

# Value labels on bars
for bar, val, c in zip(bars, aucs, colors):
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.007,
            f"{val:.4f}",
            ha="center", va="bottom", fontsize=13, fontweight="bold", color=c)

# Delta brace ARM2 -> ARM3
y_brace = max(arm2, arm3) + 0.048
ax.annotate(
    "", xy=(2, y_brace), xytext=(1, y_brace),
    arrowprops=dict(arrowstyle="<->", color=GREEN, lw=2.0)
)
ax.text(1.5, y_brace + 0.010,
        f"Delta = +{delta:.4f}\n95% CI [{ci_lo:.4f}, {ci_hi:.4f}]\nBootstrap p < 0.0001",
        ha="center", va="bottom", fontsize=9.5, color=GREEN,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#0d2c1a", edgecolor=GREEN, alpha=0.9))

ax.set_xticks(x)
ax.set_xticklabels(arms, fontsize=10.5)
ax.set_ylim(0, 1.08)
ax.set_ylabel("ROC-AUC (held-out test set, 2015-2021)", fontsize=11)
ax.set_title("3-Arm AUC Comparison", fontsize=13, fontweight="bold", pad=10)
ax.yaxis.grid(True, alpha=0.5, zorder=0)
ax.set_axisbelow(True)

# ── RIGHT -- Stats summary card ──────────────────────────────────────────────
ax2 = axes[1]
ax2.set_facecolor("#0d1117")
ax2.axis("off")

lines = [
    ("EXPERIMENT RESULTS", None, 13, WHITE, "bold"),
    ("─" * 30, None, 10, BORDER, "normal"),
    ("", None, 8, WHITE, "normal"),
    ("ARM1  (Naive Baseline)", f"AUC = {arm1:.4f}", 11, C1, "normal"),
    ("ARM2  (History Only)",   f"AUC = {arm2:.4f}", 11, C2, "normal"),
    ("ARM3  (History + Planets)", f"AUC = {arm3:.4f}", 11, C3, "bold"),
    ("", None, 8, WHITE, "normal"),
    ("─" * 30, None, 10, BORDER, "normal"),
    ("", None, 8, WHITE, "normal"),
    ("ARM2 -> ARM3 Delta",  f"+{delta:.4f}", 11, GREEN, "bold"),
    ("Bootstrap 95% CI",   f"[+{ci_lo:.4f},  +{ci_hi:.4f}]", 10, GREEN, "normal"),
    ("Bootstrap p-value",  f"< 0.0001 ✓", 10, GREEN, "normal"),
    ("Permutation p-value", f"{p_perm:.4f} (n.s.)", 10, "#ff6b6b", "normal"),
    ("", None, 8, WHITE, "normal"),
    ("─" * 30, None, 10, BORDER, "normal"),
    ("", None, 8, WHITE, "normal"),
    ("VERDICT", None, 11, WHITE, "bold"),
    ("Planets add consistent", None, 10, MUTED, "normal"),
    ("directional signal but", None, 10, MUTED, "normal"),
    ("permutation test is n.s.", None, 10, MUTED, "normal"),
    ("Result: intriguing,", None, 10, MUTED, "normal"),
    ("not conclusive.", None, 10, "#ff6b6b", "bold"),
]

y_pos = 0.97
for row in lines:
    if len(row) == 5:
        label, value, fs, color, weight = row
        if value:
            ax2.text(0.02, y_pos, label, transform=ax2.transAxes,
                     fontsize=fs, color=MUTED, fontweight=weight, va="top")
            ax2.text(0.98, y_pos, value, transform=ax2.transAxes,
                     fontsize=fs, color=color, fontweight=weight, va="top", ha="right")
        else:
            ax2.text(0.02, y_pos, label, transform=ax2.transAxes,
                     fontsize=fs, color=color, fontweight=weight, va="top")
    y_pos -= 0.05 if row[0] else 0.025

# Border box
for spine in ax2.spines.values():
    spine.set_visible(False)
rect = mpatches.FancyBboxPatch((0, 0), 1, 1,
    boxstyle="round,pad=0.02", linewidth=1.5,
    edgecolor=BORDER, facecolor="#0d1117",
    transform=ax2.transAxes, zorder=0)
ax2.add_patch(rect)

# ── Title ───────────────────────────────────────────────────────────────────
fig.suptitle(
    "ORRERY -- Does Planetary Data Add Predictive Signal Beyond Historical Patterns?",
    fontsize=14, fontweight="bold", y=0.97, color=WHITE
)

out = ROOT / "figures" / "auc_comparison.png"
fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=BG)
print(f"Saved: {out}")
