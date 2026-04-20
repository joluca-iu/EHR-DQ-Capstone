"""
poster_eda_figure.py — Two-panel motivating EDA figure for poster
=================================================================
Left panel:  Observed A1c rate by race (raw, unadjusted)
Right panel: Charlson score by race

Together these show that racial groups differ on BOTH dimensions
simultaneously, motivating the peer-relative approach.

Output: outputs/poster/eda_motivation.png
"""

import matplotlib
matplotlib.use("Agg")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os

os.makedirs("outputs/poster", exist_ok=True)

# ── Load data ─────────────────────────────────────────────────────────────────
df = pd.read_csv("interim/knn_df_unstandardized.csv", low_memory=False)

race_cols = [c for c in df.columns if "race_concept_name" in c]

def get_race(row):
    for c in race_cols:
        if row[c] == 1:
            return c.replace("race_concept_name_", "")
    return "Unknown"

df["race"] = df.apply(get_race, axis=1)

GROUP_ORDER = ["White", "Black or\nAfr. American", "Other Race", "Unknown"]
GROUP_MAP = {
    "White":                     "White",
    "Black or African American": "Black or\nAfr. American",
    "Other Race":                "Other Race",
    "Unknown":                   "Unknown",
}
df["race_group"] = df["race"].map(GROUP_MAP)
df = df[df["race_group"].notna()].copy()

# ── Colors ────────────────────────────────────────────────────────────────────
COLORS = {
    "White":                "#4393c3",
    "Black or\nAfr. American": "#1a9850",
    "Other Race":            "#d73027",
    "Unknown":               "#e6550d",
}
color_list = [COLORS[g] for g in GROUP_ORDER]

# ── Stats ─────────────────────────────────────────────────────────────────────
a1c_stats   = df.groupby("race_group")["a1c_per_year"].mean().reindex(GROUP_ORDER)
chars_mean  = df.groupby("race_group")["charlson_score"].mean().reindex(GROUP_ORDER)
chars_se    = df.groupby("race_group")["charlson_score"].sem().reindex(GROUP_ORDER)
a1c_se      = df.groupby("race_group")["a1c_per_year"].sem().reindex(GROUP_ORDER)
ns          = df.groupby("race_group")["race_group"].count().reindex(GROUP_ORDER)

# ── Style ─────────────────────────────────────────────────────────────────────
BG   = "#f9f9f9"
GRAY = "#888888"

plt.rcParams.update({
    "figure.facecolor":    BG,
    "axes.facecolor":      BG,
    "axes.edgecolor":      "#cccccc",
    "axes.grid":           True,
    "grid.color":          "#e0e0e0",
    "grid.linestyle":      "--",
    "grid.linewidth":      0.6,
    "font.family":         "DejaVu Sans",
    "axes.titlesize":      13,
    "axes.titleweight":    "bold",
    "axes.labelsize":      11,
    "xtick.labelsize":     10,
    "ytick.labelsize":     10,
})

# ── Figure ────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), facecolor=BG)
fig.subplots_adjust(wspace=0.35)

x = np.arange(len(GROUP_ORDER))
bar_w = 0.55

# ── Left panel: Observed A1c rate ────────────────────────────────────────────
ax = axes[0]
bars = ax.bar(x, a1c_stats.values, width=bar_w, color=color_list,
              edgecolor="white", linewidth=1.2, alpha=0.88,
              yerr=a1c_se.values, capsize=4, error_kw={"ecolor": "#444", "elinewidth": 1.2})

for i, (bar, val, n) in enumerate(zip(bars, a1c_stats.values, ns.values)):
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + a1c_se.values[i] + 0.012,
            f"{val:.2f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

ax.set_xticks(x)
ax.set_xticklabels(
    [f"{g}\n(n={n:,})" for g, n in zip(GROUP_ORDER, ns.values)],
    fontsize=9
)
ax.set_ylabel("Mean A1c Tests per Active Year", fontsize=11)
ax.set_title("Observed A1c Testing Rate by Race", pad=12)
ax.set_ylim(0, max(a1c_stats.values) * 1.30)
ax.text(0.02, 0.97, "(A)", transform=ax.transAxes,
        fontsize=12, fontweight="bold", va="top")

# Annotation arrow: Unknown looks low
ax.annotate("Unknown appears\nunder-tested...",
            xy=(x[3], a1c_stats.values[3] + a1c_se.values[3] + 0.08),
            xytext=(x[3] - 0.7, a1c_stats.values[3] + 0.28),
            fontsize=8.5, color="#c00000", style="italic",
            arrowprops=dict(arrowstyle="->", color="#c00000", lw=1.2))

# ── Right panel: Charlson score ───────────────────────────────────────────────
ax = axes[1]
bars2 = ax.bar(x, chars_mean.values, width=bar_w, color=color_list,
               edgecolor="white", linewidth=1.2, alpha=0.88,
               yerr=chars_se.values, capsize=4,
               error_kw={"ecolor": "#444", "elinewidth": 1.2})

for i, (bar, val, n) in enumerate(zip(bars2, chars_mean.values, ns.values)):
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + chars_se.values[i] + 0.08,
            f"{val:.2f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

ax.set_xticks(x)
ax.set_xticklabels(
    [f"{g}\n(n={n:,})" for g, n in zip(GROUP_ORDER, ns.values)],
    fontsize=9
)
ax.set_ylabel("Mean Charlson Comorbidity Score", fontsize=11)
ax.set_title("Clinical Complexity (Comorbidity) by Race", pad=12)
ax.set_ylim(0, max(chars_mean.values) * 1.45)
ax.text(0.02, 0.97, "(B)", transform=ax.transAxes,
        fontsize=12, fontweight="bold", va="top")

# Annotation: Unknown also has lower complexity
# Arrow tip points to bar midpoint (half bar height) to avoid value label at top
ax.annotate("...but also lower\nrecorded complexity",
            xy=(x[3], chars_mean.values[3] * 0.5),
            xytext=(x[3] - 0.85, chars_mean.values[3] + 1.3),
            fontsize=8.5, color="#c00000", style="italic",
            arrowprops=dict(arrowstyle="->", color="#c00000", lw=1.2))

# Black/AA high complexity annotation — arrow points to bar midpoint
ax.annotate("Black/AA patients\nhave highest complexity",
            xy=(x[1], chars_mean.values[1] * 0.5),
            xytext=(x[1] + 0.45, chars_mean.values[1] + 1.6),
            fontsize=8.5, color="#1a6b1a", style="italic",
            arrowprops=dict(arrowstyle="->", color="#1a6b1a", lw=1.2))

# ── Shared caption ────────────────────────────────────────────────────────────
fig.text(
    0.5, -0.04,
    "Racial groups differ in both observed A1c testing rates (A) and clinical complexity (B).\n"
    "A direct rate comparison conflates documentation patterns with clinical indication.\n"
    "Peer-relative matching controls for comorbidity burden before computing documentation gaps.",
    ha="center", va="top", fontsize=9.5, color="#444444", style="italic",
    wrap=True
)

path = "outputs/poster/eda_motivation.png"
fig.savefig(path, dpi=200, bbox_inches="tight", facecolor=BG)
plt.close(fig)
print(f"✓ {path}")