"""
validation_robustness.py — Hyperparameter Sensitivity Analysis
==============================================================
Tests whether subgroup gap findings are robust to changes in
hyperparameter choices (k and distance metric).

Primary question:
  Do the directional findings — Other Race and Unknown negative,
  Black/AA positive mean but negative median — hold across different
  values of k and distance metrics?

Approach:
  Run KNN gap analysis across 12 configurations (6 k values × 2 metrics).
  PCA reduction is held constant (same n_components from config.json) so
  only k and metric vary — isolating the hyperparameter effect cleanly.

  For each configuration and each racial group, record gap mean, gap median,
  and direction (sign). Primary metric for JAMIA: direction stability —
  the proportion of configurations where the sign of the gap matches the
  chosen configuration (k=100, manhattan).

K values tested : [25, 50, 75, 100, 150, 200]
Metrics tested  : [euclidean, manhattan]
Configurations  : 12 total

Pipeline position:
  Pipeline position: STEP 8 of 8

Outputs:
  outputs/validation/
    plots/
      robustness_line.png        — gap mean per group across k, per metric
      robustness_heatmap.png     — gap mean heatmap (k × metric per group)
      robustness_direction.png   — direction stability summary
    robustness_results.csv       — one row per (k, metric, group)
    robustness_summary.csv       — direction stability per group
  outputs/validation/robustness_report.json
"""

import matplotlib
matplotlib.use("Agg")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import json
import os
import warnings
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

warnings.filterwarnings("ignore")

# ── Config ────────────────────────────────────────────────────────────────────
KNN_PATH                = "interim/knn_df.csv"
KNN_UNSTANDARDIZED_PATH = "interim/knn_df_unstandardized.csv"
SUMMARY_PATH            = "interim/patient_summary.csv"
CONFIG_PATH             = "interim/model_config.json"
OUTPUT_DIR              = "outputs/validation"
REPORT_PATH             = "outputs/validation/robustness_report.json"

RANDOM_STATE = 42

K_VALUES     = [25, 50, 75, 100, 150, 200]
METRICS      = ["euclidean", "manhattan"]
RACE_GROUPS  = ["White", "Black or African American", "Other Race", "Unknown"]

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(f"{OUTPUT_DIR}/plots", exist_ok=True)
os.makedirs("outputs/reports", exist_ok=True)

# ── Styling ───────────────────────────────────────────────────────────────────
BG     = "#f9f9f9"
ACCENT = "#2171b5"
WARN   = "#e6550d"
NEG    = "#d73027"
POS    = "#1a9850"
GRAY   = "#888888"

GROUP_COLORS = {
    "White":                      "#4393c3",
    "Black or African American":  "#1a9850",
    "Other Race":                 "#d73027",
    "Unknown":                    "#e6550d",
}

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG,
    "axes.edgecolor":   "#cccccc", "axes.grid": True,
    "grid.color":       "#e0e0e0", "grid.linestyle": "--", "grid.linewidth": 0.6,
    "font.family":      "DejaVu Sans",
    "axes.titlesize":   11, "axes.titleweight": "bold",
    "axes.labelsize":   10, "xtick.labelsize":  9, "ytick.labelsize": 9,
})

def _save(fig, name):
    path = f"{OUTPUT_DIR}/plots/{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"  ✓  {path}")


# ── Column definitions ────────────────────────────────────────────────────────
RACE_COLS = [
    "race_concept_name_American Indian or Alaska Native",
    "race_concept_name_Asian",
    "race_concept_name_Black or African American",
    "race_concept_name_Native Hawaiian or Other Pacific Islander",
    "race_concept_name_Non-white",
    "race_concept_name_Other Race",
    "race_concept_name_Unknown",
    "race_concept_name_White",
]

def _onehot_to_label(df, cols, prefix_parts=3):
    present   = [c for c in cols if c in df.columns]
    if not present:
        return pd.Series(["Unknown"] * len(df), index=df.index)
    prefix    = "_".join(present[0].split("_")[:prefix_parts]) + "_"
    label_map = {c: c.replace(prefix, "", 1) for c in present}
    has_flag  = df[present].sum(axis=1) > 0
    result    = pd.Series("Unknown", index=df.index)
    result[has_flag] = df.loc[has_flag, present].idxmax(axis=1).map(label_map)
    return result

def cohen_d(a, b):
    na, nb = len(a), len(b)
    if na < 2 or nb < 2: return np.nan
    pooled = np.sqrt(((na-1)*np.var(a, ddof=1) +
                      (nb-1)*np.var(b, ddof=1)) / (na+nb-2))
    return (np.mean(a) - np.mean(b)) / pooled if pooled > 0 else 0.0


# ─────────────────────────────────────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────────────────────────────────────
def load_data():
    print("=" * 60)
    print("Loading config and data...")

    with open(CONFIG_PATH) as f:
        cfg = json.load(f)

    chosen_k      = cfg["k"]
    chosen_metric = cfg["metric"]
    n_comp        = cfg["feature_space"]["n_components"]

    knn_df    = pd.read_csv(KNN_PATH)
    summary   = pd.read_csv(SUMMARY_PATH)
    knn_unstd = pd.read_csv(KNN_UNSTANDARDIZED_PATH)

    assert len(knn_df) == len(summary) == len(knn_unstd), "Row mismatch"

    race = _onehot_to_label(knn_unstd, RACE_COLS, prefix_parts=3)
    summary["race"] = race.values

    # Apply PCA — held constant across all configurations
    X_raw = knn_df.values.astype(float)
    if n_comp:
        pca = PCA(n_components=n_comp, random_state=RANDOM_STATE)
        X   = pca.fit_transform(X_raw)
        print(f"  PCA: {X_raw.shape[1]}d → {n_comp}d (held constant across all configs)")
    else:
        X = X_raw
        print(f"  Full feature space: {X_raw.shape[1]}d")

    y = summary["a1c_per_year"].values

    print(f"  Patients: {len(summary):,}")
    print(f"  Chosen config: k={chosen_k}  metric={chosen_metric}")
    print(f"  Configurations to test: {len(K_VALUES)} k values × "
          f"{len(METRICS)} metrics = {len(K_VALUES)*len(METRICS)} total")

    return X, y, summary, chosen_k, chosen_metric, cfg


# ─────────────────────────────────────────────────────────────────────────────
# 2. RUN ONE CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
def run_config(X, y, summary, k, metric):
    """Fit KNN, compute gaps, return subgroup stats."""
    nn = NearestNeighbors(n_neighbors=k + 1, metric=metric, n_jobs=-1)
    nn.fit(X)
    _, idxs = nn.kneighbors(X)

    p_hat = np.array([y[idxs[i, 1:]].mean() for i in range(len(y))])
    gap   = y - p_hat

    ref_mask = summary["race"] == "White"
    ref_gap  = gap[ref_mask]

    rows = []
    for g in RACE_GROUPS:
        mask  = summary["race"] == g
        g_gap = gap[mask]
        g_obs = y[mask]
        g_pht = p_hat[mask]
        d     = cohen_d(g_gap, ref_gap) if g != "White" else 0.0

        rows.append({
            "k":           k,
            "metric":      metric,
            "group":       g,
            "n":           int(mask.sum()),
            "gap_mean":    round(float(g_gap.mean()),    4),
            "gap_median":  round(float(np.median(g_gap)), 4),
            "gap_std":     round(float(g_gap.std()),     4),
            "obs_mean":    round(float(g_obs.mean()),    4),
            "phat_mean":   round(float(g_pht.mean()),    4),
            "cohens_d":    round(float(d),               4),
            "direction":   int(np.sign(g_gap.mean())),
        })

    return rows


# ─────────────────────────────────────────────────────────────────────────────
# 3. RUN ALL CONFIGURATIONS
# ─────────────────────────────────────────────────────────────────────────────
def run_all_configs(X, y, summary, chosen_k, chosen_metric):
    print("\n" + "=" * 60)
    print(f"Running {len(K_VALUES) * len(METRICS)} configurations...")

    all_rows = []
    n_configs = len(K_VALUES) * len(METRICS)
    c = 0

    for metric in METRICS:
        for k in K_VALUES:
            c += 1
            chosen = (k == chosen_k and metric == chosen_metric)
            marker = " ← CHOSEN" if chosen else ""
            print(f"  [{c:2d}/{n_configs}]  k={k:4d}  metric={metric}{marker}")
            rows = run_config(X, y, summary, k, metric)
            all_rows.extend(rows)

    results_df = pd.DataFrame(all_rows)
    results_df.to_csv(f"{OUTPUT_DIR}/robustness_results.csv", index=False)
    print(f"\n  ✓ robustness_results.csv  ({len(results_df)} rows)")
    return results_df


# ─────────────────────────────────────────────────────────────────────────────
# 4. DIRECTION STABILITY ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────
def compute_direction_stability(results_df, chosen_k, chosen_metric):
    print("\n" + "=" * 60)
    print("Computing direction stability...")

    n_configs = len(K_VALUES) * len(METRICS)
    rows = []

    for g in RACE_GROUPS:
        sub     = results_df[results_df["group"] == g]
        chosen  = sub[(sub["k"] == chosen_k) &
                      (sub["metric"] == chosen_metric)].iloc[0]
        chosen_dir   = chosen["direction"]
        chosen_mean  = chosen["gap_mean"]
        chosen_median = chosen["gap_median"]

        n_same_dir   = (sub["direction"] == chosen_dir).sum()
        stability    = n_same_dir / n_configs
        mean_range   = (sub["gap_mean"].min(), sub["gap_mean"].max())
        median_range = (sub["gap_median"].min(), sub["gap_median"].max())

        print(f"\n  {g}  (chosen gap_mean={chosen_mean:+.4f}  "
              f"direction={'positive' if chosen_dir > 0 else 'negative'})")
        print(f"    Direction stable in {n_same_dir}/{n_configs} configs  "
              f"({stability:.0%})")
        print(f"    Gap mean range   : {mean_range[0]:+.4f} to {mean_range[1]:+.4f}")
        print(f"    Gap median range : {median_range[0]:+.4f} to {median_range[1]:+.4f}")

        rows.append({
            "group":            g,
            "chosen_gap_mean":  chosen_mean,
            "chosen_gap_median": chosen_median,
            "chosen_direction": chosen_dir,
            "n_stable":         int(n_same_dir),
            "n_configs":        n_configs,
            "stability_pct":    round(float(stability) * 100, 1),
            "mean_min":         round(float(mean_range[0]), 4),
            "mean_max":         round(float(mean_range[1]), 4),
            "median_min":       round(float(median_range[0]), 4),
            "median_max":       round(float(median_range[1]), 4),
        })

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(f"{OUTPUT_DIR}/robustness_summary.csv", index=False)
    print(f"\n  ✓ robustness_summary.csv")
    return summary_df


# ─────────────────────────────────────────────────────────────────────────────
# 5. PLOTS
# ─────────────────────────────────────────────────────────────────────────────
def plot_results(results_df, summary_df, chosen_k, chosen_metric):
    print("\n" + "=" * 60)
    print("Generating plots...")

    # ── Plot 1: Line plot — gap mean across k, per metric ─────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), facecolor=BG,
                             sharey=True)
    fig.suptitle("Gap Mean by Racial Group Across K Values\n"
                 "Robustness to hyperparameter choice — stable lines = robust findings",
                 fontsize=13, fontweight="bold")

    for ax, metric in zip(axes, METRICS):
        sub = results_df[results_df["metric"] == metric]

        for g in RACE_GROUPS:
            g_sub = sub[sub["group"] == g].sort_values("k")
            color = GROUP_COLORS[g]
            ax.plot(g_sub["k"], g_sub["gap_mean"],
                    color=color, lw=2, marker="o", ms=6, label=g)
            # Shade the range between gap_mean and gap_median
            ax.fill_between(g_sub["k"],
                            g_sub["gap_mean"],
                            g_sub["gap_median"],
                            color=color, alpha=0.08)

        # Mark chosen k
        if metric == chosen_metric:
            ax.axvline(chosen_k, color=GRAY, lw=1.5, ls="--",
                       label=f"Chosen k={chosen_k}")

        ax.axhline(0, color="black", lw=1.2, ls="--", alpha=0.5,
                   label="Gap = 0")
        ax.set_title(f"metric = {metric}")
        ax.set_xlabel("k (number of neighbors)")
        ax.set_ylabel("Gap Mean  (A1c tests / active year)")
        ax.set_xticks(K_VALUES)
        ax.legend(fontsize=8, loc="upper right")

    plt.tight_layout()
    _save(fig, "robustness_line")

    # ── Plot 2: Heatmap — gap mean per (k × metric) per group ─────────────────
    fig, axes = plt.subplots(1, len(RACE_GROUPS),
                             figsize=(4.5 * len(RACE_GROUPS), 5), facecolor=BG)
    fig.suptitle("Gap Mean Heatmap — K × Metric per Racial Group\n"
                 "Consistent color across cells = robust finding",
                 fontsize=13, fontweight="bold")

    vabs = results_df["gap_mean"].abs().max()

    for ax, g in zip(axes, RACE_GROUPS):
        matrix = results_df[results_df["group"] == g].pivot(
            index="metric", columns="k", values="gap_mean"
        )
        im = ax.imshow(matrix.values, cmap="RdBu_r",
                       vmin=-vabs, vmax=vabs, aspect="auto")

        ax.set_xticks(range(len(K_VALUES)))
        ax.set_xticklabels(K_VALUES, fontsize=8)
        ax.set_yticks(range(len(METRICS)))
        ax.set_yticklabels(METRICS, fontsize=8)
        ax.set_title(g, fontsize=9)
        ax.set_xlabel("k")

        # Annotate cells
        for i in range(len(METRICS)):
            for j in range(len(K_VALUES)):
                val   = matrix.values[i, j]
                color = "white" if abs(val) > vabs * 0.5 else "black"
                ax.text(j, i, f"{val:+.3f}", ha="center", va="center",
                        fontsize=7, color=color)

        # Mark chosen config
        if chosen_metric in matrix.index and chosen_k in matrix.columns:
            ci = list(matrix.index).index(chosen_metric)
            cj = list(matrix.columns).index(chosen_k)
            ax.add_patch(plt.Rectangle((cj - 0.5, ci - 0.5), 1, 1,
                                       fill=False, edgecolor="gold",
                                       lw=2.5, zorder=5))

    plt.colorbar(im, ax=axes[-1], fraction=0.046, pad=0.04,
                 label="Gap Mean")
    plt.tight_layout()
    _save(fig, "robustness_heatmap")

    # ── Plot 3: Direction stability summary ───────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5), facecolor=BG)
    fig.suptitle("Direction Stability Across All Configurations\n"
                 "% of 12 configurations where gap direction matches chosen config",
                 fontsize=12, fontweight="bold")

    groups      = summary_df["group"].tolist()
    stabilities = summary_df["stability_pct"].tolist()
    colors      = [GROUP_COLORS.get(g, ACCENT) for g in groups]
    y           = np.arange(len(groups))

    bars = ax.barh(y, stabilities, color=colors, edgecolor="white", alpha=0.85)
    ax.axvline(100, color=POS,  lw=1.5, ls="--", alpha=0.7,
               label="100% stable")
    ax.axvline(75,  color=WARN, lw=1.5, ls=":",  alpha=0.7,
               label="75% threshold")

    for i, (s, g) in enumerate(zip(stabilities, groups)):
        n_stable = summary_df.iloc[i]["n_stable"]
        n_total  = summary_df.iloc[i]["n_configs"]
        ax.text(s + 0.5, i, f"{s:.0f}%  ({n_stable}/{n_total})",
                va="center", ha="left", fontsize=9)

    ax.set_yticks(y)
    ax.set_yticklabels(groups, fontsize=9)
    ax.set_xlabel("Direction Stability (%)")
    ax.set_xlim(0, 115)
    ax.legend(fontsize=9)
    plt.tight_layout()
    _save(fig, "robustness_direction")


# ─────────────────────────────────────────────────────────────────────────────
# 6. WRITE REPORT
# ─────────────────────────────────────────────────────────────────────────────
def write_report(results_df, summary_df, chosen_k, chosen_metric, cfg):
    fully_stable = summary_df[summary_df["stability_pct"] == 100]["group"].tolist()
    unstable     = summary_df[summary_df["stability_pct"] < 100]["group"].tolist()

    report = {
        "validation_type":   "hyperparameter_sensitivity",
        "k_values_tested":   K_VALUES,
        "metrics_tested":    METRICS,
        "n_configurations":  len(K_VALUES) * len(METRICS),
        "chosen_config": {
            "k":      chosen_k,
            "metric": chosen_metric,
        },
        "pca_components":    cfg["feature_space"]["n_components"],
        "fully_stable_groups":   fully_stable,
        "unstable_groups":       unstable,
        "interpretation": (
            f"Direction stability measures the proportion of {len(K_VALUES)*len(METRICS)} "
            f"configurations (k ∈ {K_VALUES}, metric ∈ {METRICS}) where the sign of the "
            f"group gap mean matches the chosen configuration (k={chosen_k}, {chosen_metric}). "
            f"Groups with 100% stability show directional findings robust to hyperparameter choice."
        ),
        "stability_summary": summary_df.to_dict(orient="records"),
    }

    with open(REPORT_PATH, "w") as f:
        json.dump(report, f, indent=2)
    print(f"  ✓ {REPORT_PATH}")
    return report


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    X, y, summary, chosen_k, chosen_metric, cfg = load_data()
    results_df  = run_all_configs(X, y, summary, chosen_k, chosen_metric)
    summary_df  = compute_direction_stability(results_df, chosen_k, chosen_metric)
    plot_results(results_df, summary_df, chosen_k, chosen_metric)
    report      = write_report(results_df, summary_df, chosen_k, chosen_metric, cfg)

    print(f"\n{'=' * 60}")
    print(f"✓ Robustness analysis complete")
    print(f"  Plots  → {OUTPUT_DIR}/plots/")
    print(f"  CSV    → {OUTPUT_DIR}/robustness_results.csv")
    print(f"  Report → {REPORT_PATH}")

    print(f"\n  Direction Stability Summary:")
    print(f"  {'Group':40s}  {'Stability':10s}  {'Gap Mean Range'}")
    print(f"  {'-'*40}  {'-'*10}  {'-'*20}")
    for _, row in summary_df.iterrows():
        print(f"  {row['group']:40s}  "
              f"{row['stability_pct']:5.0f}%       "
              f"{row['mean_min']:+.4f} to {row['mean_max']:+.4f}")


if __name__ == "__main__":
    main()