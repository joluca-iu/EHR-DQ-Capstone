"""
validation_synthetic_null.py — Synthetic Null Validation
=========================================================
Internal validity check for the KNN peer-matching approach.

Test question:
  Are the observed subgroup gaps real signal, or artifacts of the
  feature space / model structure?

Approach:
  Shuffle observed A1c rates randomly across all patients (cohort-wide,
  not within subgroups), destroying any real relationship between clinical
  features and documentation rate while preserving the exact distribution
  shape including zero-inflation. Run 300 shuffle iterations. For each,
  recompute subgroup gap means using the pre-fitted KNN neighbor index
  (idxs does not change — only the target variable changes).

  If observed gaps fall outside the null distribution → real signal.
  If null distributions also show systematic gaps → methodological artifact.

Key design choices:
  - Cohort-wide shuffle (not within-subgroup) — preserves distribution,
    destroys feature-rate relationship
  - KNN neighbor index fitted once and reused — each iteration is fast
  - 300 shuffles — sufficient to characterize the null distribution
  - Comparison: observed gap vs null distribution per subgroup
    → empirical p-value = proportion of null runs with |gap| >= |observed|

Pipeline position:
  Pipeline position: STEP 7 of 8

Outputs:
  outputs/validation/
    plots/
      null_race_distributions.png   — null vs observed per racial group
      null_summary.png              — effect size of observed vs null
    null_results.csv                — per-group null stats + empirical p
  outputs/validation/null_report.json
"""

import matplotlib
matplotlib.use("Agg")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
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
REPORT_PATH             = "outputs/validation/null_report.json"

N_SHUFFLES   = 300
RANDOM_STATE = 42

# Race groups to analyze — must match knn_analysis.py race_order
RACE_GROUPS = ["White", "Black or African American", "Other Race", "Unknown"]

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


# ─────────────────────────────────────────────────────────────────────────────
# COLUMN DEFINITIONS (mirrored from knn_analysis.py)
# ─────────────────────────────────────────────────────────────────────────────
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


# ─────────────────────────────────────────────────────────────────────────────
# 1. LOAD DATA + FIT KNN ONCE
# ─────────────────────────────────────────────────────────────────────────────
def load_and_fit():
    print("=" * 60)
    print("Loading config and data...")

    with open(CONFIG_PATH) as f:
        cfg = json.load(f)

    k          = cfg["k"]
    metric     = cfg["metric"]
    n_comp     = cfg["feature_space"]["n_components"]

    knn_df    = pd.read_csv(KNN_PATH)
    summary   = pd.read_csv(SUMMARY_PATH)
    knn_unstd = pd.read_csv(KNN_UNSTANDARDIZED_PATH)

    assert len(knn_df) == len(summary) == len(knn_unstd), "Row mismatch across input files"

    # Demographic labels from unstandardized file
    race = _onehot_to_label(knn_unstd, RACE_COLS, prefix_parts=3)
    summary["race"] = race.values

    # Apply PCA
    X_raw = knn_df.values.astype(float)
    if n_comp:
        pca = PCA(n_components=n_comp, random_state=RANDOM_STATE)
        X   = pca.fit_transform(X_raw)
        print(f"  Applied PCA: {X_raw.shape[1]}d → {n_comp}d")
    else:
        X = X_raw

    print(f"  Patients : {len(summary):,}  |  k={k}  metric={metric}")

    # Fit KNN once — idxs reused across all shuffle iterations
    print("  Fitting KNN (once)...")
    nn = NearestNeighbors(n_neighbors=k + 1, metric=metric, n_jobs=-1)
    nn.fit(X)
    _, idxs = nn.kneighbors(X)
    print("  ✓ KNN fitted — neighbor index will be reused across all shuffles")

    y = summary["a1c_per_year"].values
    return summary, y, idxs, k, cfg


# ─────────────────────────────────────────────────────────────────────────────
# 2. COMPUTE OBSERVED GAPS
# ─────────────────────────────────────────────────────────────────────────────
def compute_observed_gaps(summary, y, idxs):
    print("\n" + "=" * 60)
    print("Computing observed gaps...")

    p_hat = np.array([y[idxs[i, 1:]].mean() for i in range(len(y))])
    gap   = y - p_hat

    summary = summary.copy()
    summary["gap"]   = gap
    summary["p_hat"] = p_hat

    obs = {}
    for g in RACE_GROUPS:
        mask    = summary["race"] == g
        g_gap   = summary.loc[mask, "gap"].dropna()
        g_phat  = summary.loc[mask, "p_hat"].dropna()
        g_obs   = summary.loc[mask, "a1c_per_year"].dropna()
        pct_gap = (g_gap.mean() / g_phat.mean() * 100) if g_phat.mean() > 0 else np.nan
        obs[g]  = {
            "n":         int(mask.sum()),
            "gap_mean":  round(float(g_gap.mean()),  4),
            "gap_median":round(float(g_gap.median()), 4),
            "obs_mean":  round(float(g_obs.mean()),  4),
            "phat_mean": round(float(g_phat.mean()), 4),
            "gap_pct":   round(float(pct_gap),       2) if not np.isnan(pct_gap) else None,
        }
        print(f"  {g:40s}  n={obs[g]['n']:6,}  "
              f"obs={obs[g]['obs_mean']:.3f}  "
              f"phat={obs[g]['phat_mean']:.3f}  "
              f"gap={obs[g]['gap_mean']:+.3f}  "
              f"({obs[g]['gap_pct']:+.1f}%)")

    return summary, obs


# ─────────────────────────────────────────────────────────────────────────────
# 3. RUN SHUFFLE ITERATIONS
# ─────────────────────────────────────────────────────────────────────────────
def run_null_shuffles(summary, y, idxs):
    print("\n" + "=" * 60)
    print(f"Running {N_SHUFFLES} shuffle iterations...")
    print("  (cohort-wide shuffle — preserves distribution, "
          "destroys feature-rate relationship)")

    rng = np.random.default_rng(RANDOM_STATE)

    # ── Sanity check: verify shuffle preserves distribution but destroys signal
    y_test     = rng.permutation(y)
    print(f"\n  Sanity check on first shuffle:")
    print(f"    Original y  — mean={y.mean():.4f}  std={y.std():.4f}  "
          f"zeros={(y==0).mean():.1%}")
    print(f"    Shuffled y  — mean={y_test.mean():.4f}  std={y_test.std():.4f}  "
          f"zeros={(y_test==0).mean():.1%}  (should match)")
    # Check that shuffle breaks correlation with race
    unknown_mask = summary["race"] == "Unknown"
    print(f"    Unknown mean A1c  original : {y[unknown_mask].mean():.4f}")
    print(f"    Unknown mean A1c  shuffled : {y_test[unknown_mask].mean():.4f}  "
          f"(should be ~cohort mean={y.mean():.4f})")

    # null_gaps[group] = list of gap_means across 300 shuffles
    null_gaps = {g: [] for g in RACE_GROUPS}

    for i in range(N_SHUFFLES):
        y_shuffled = rng.permutation(y)
        p_hat_null = np.array([
            y_shuffled[idxs[j, 1:]].mean() for j in range(len(y_shuffled))
        ])
        gap_null = y_shuffled - p_hat_null

        for g in RACE_GROUPS:
            mask = summary["race"] == g
            null_gaps[g].append(float(gap_null[mask].mean()))

        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{N_SHUFFLES} shuffles complete...")

    null_gaps = {g: np.array(v) for g, v in null_gaps.items()}
    print("  ✓ Shuffle iterations complete")
    return null_gaps


# ─────────────────────────────────────────────────────────────────────────────
# 4. COMPUTE NULL STATISTICS + EMPIRICAL P-VALUES
# ─────────────────────────────────────────────────────────────────────────────
def compute_null_stats(obs, null_gaps):
    print("\n" + "=" * 60)
    print("Computing null statistics and empirical p-values...")

    rows = []
    for g in RACE_GROUPS:
        null   = null_gaps[g]
        ob     = obs[g]["gap_mean"]
        # Two-sided empirical p: proportion of null runs with |gap| >= |observed|
        emp_p  = float((np.abs(null) >= np.abs(ob)).mean())
        z_score = (ob - null.mean()) / (null.std() + 1e-10)

        print(f"\n  {g}  (n={obs[g]['n']:,})")
        print(f"    Observed gap       : {ob:+.4f}")
        print(f"    Null mean ± std    : {null.mean():+.4f} ± {null.std():.4f}")
        print(f"    Null 2.5–97.5 pct  : [{np.percentile(null, 2.5):+.4f}, "
              f"{np.percentile(null, 97.5):+.4f}]")
        print(f"    Z-score            : {z_score:+.2f}")
        print(f"    Empirical p        : {emp_p:.4f}"
              + ("  ***" if emp_p < 0.001 else
                 "  **"  if emp_p < 0.01  else
                 "  *"   if emp_p < 0.05  else "  ns"))

        rows.append({
            "group":            g,
            "n":                obs[g]["n"],
            "obs_mean":         obs[g]["obs_mean"],
            "phat_mean":        obs[g]["phat_mean"],
            "observed_gap":     round(ob, 4),
            "gap_pct_of_phat":  obs[g]["gap_pct"],
            "null_mean":        round(float(null.mean()),             4),
            "null_std":         round(float(null.std()),              4),
            "null_p2_5":        round(float(np.percentile(null,  2.5)), 4),
            "null_p97_5":       round(float(np.percentile(null, 97.5)), 4),
            "z_score":          round(float(z_score),                 3),
            "empirical_p":      round(emp_p,                          4),
            "significant":      emp_p < 0.05,
        })

    results_df = pd.DataFrame(rows)
    results_df.to_csv(f"{OUTPUT_DIR}/null_results.csv", index=False)
    print(f"\n  ✓ null_results.csv")
    return results_df


# ─────────────────────────────────────────────────────────────────────────────
# 5. PLOTS
# ─────────────────────────────────────────────────────────────────────────────

# ─────────────────────────────────────────────────────────────────────────────
def plot_null_distributions(obs, null_gaps, results_df):
    print("  Generating null distribution histograms...")

    n_groups = len(RACE_GROUPS)
    fig, axes = plt.subplots(1, n_groups, figsize=(5 * n_groups, 6), facecolor=BG)
    fig.suptitle(
        f"Synthetic Null Validation  ·  {N_SHUFFLES} Cohort-Wide Shuffles\n"
        "Null distribution of subgroup gap means vs observed gap",
        fontsize=13, fontweight="bold"
    )

    for ax, g in zip(axes, RACE_GROUPS):
        null   = null_gaps[g]
        ob     = obs[g]["gap_mean"]
        row    = results_df[results_df["group"] == g].iloc[0]
        emp_p  = row["empirical_p"]
        sig    = "***" if emp_p < 0.001 else "**" if emp_p < 0.01 else "*" if emp_p < 0.05 else "ns"

        ax.hist(null, bins=40, color=ACCENT, edgecolor="white",
                alpha=0.75, label=f"Null ({N_SHUFFLES} shuffles)")

        lo, hi = np.percentile(null, [2.5, 97.5])
        ax.axvline(lo, color=GRAY, lw=1.2, ls=":", alpha=0.8)
        ax.axvline(hi, color=GRAY, lw=1.2, ls=":", alpha=0.8,
                   label=f"Null 95% CI [{lo:+.3f}, {hi:+.3f}]")

        obs_color = NEG if ob < 0 else POS
        ax.axvline(ob, color=obs_color, lw=2.5,
                   label=f"Observed (real data): {ob:+.4f}")
        ax.axvline(0, color="black", lw=1.0, ls="--", alpha=0.4)

        ax.set_title(f"{g}\n(n={obs[g]['n']:,}  emp p={emp_p:.4f} {sig})",
                     fontsize=10)
        ax.set_xlabel("Gap Mean (A1c tests / active year)")
        ax.set_ylabel("# Shuffles" if g == RACE_GROUPS[0] else "")
        ax.legend(fontsize=7, loc="upper right")

    plt.tight_layout()
    _save(fig, "null_race_distributions")

    # ── Summary plot: Z-scores ────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5), facecolor=BG)
    fig.suptitle("Observed Gap vs Null Distribution — Z-scores by Racial Group\n"
                 "Z-score = (observed − null mean) / null std",
                 fontsize=12, fontweight="bold")

    groups   = results_df["group"].tolist()
    z_scores = results_df["z_score"].tolist()
    emp_ps   = results_df["empirical_p"].tolist()
    colors   = [NEG if z < 0 else POS for z in z_scores]
    ypos     = np.arange(len(groups))

    ax.barh(ypos, z_scores, color=colors, edgecolor="white", alpha=0.85)
    ax.axvline(0,     color="black", lw=1.2)
    ax.axvline(-1.96, color=GRAY, lw=1.2, ls="--", alpha=0.7,
               label="±1.96 (p=0.05 threshold)")
    ax.axvline(+1.96, color=GRAY, lw=1.2, ls="--", alpha=0.7)

    for i, (z, p) in enumerate(zip(z_scores, emp_ps)):
        sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
        # Always place to the right using axes coordinates for x
        ax.text(1.02, i, f"p={p:.3f} {sig}", va="center", ha="left",
                fontsize=8, transform=ax.get_yaxis_transform())

    ax.set_yticks(ypos)
    ax.set_yticklabels(groups, fontsize=9)
    ax.set_xlabel("Z-score")
    ax.legend(fontsize=9)
    plt.tight_layout()
    _save(fig, "null_summary_zscores")


# ─────────────────────────────────────────────────────────────────────────────
# 6. WRITE REPORT
# ─────────────────────────────────────────────────────────────────────────────
def write_report(results_df, cfg):
    sig_groups  = results_df[results_df["significant"]]["group"].tolist()
    ns_groups   = results_df[~results_df["significant"]]["group"].tolist()

    report = {
        "validation_type":  "synthetic_null",
        "n_shuffles":        N_SHUFFLES,
        "shuffle_type":      "cohort_wide_permutation",
        "model_config": {
            "k":             cfg["k"],
            "metric":        cfg["metric"],
            "feature_space": cfg["feature_space"]["label"],
        },
        "interpretation": (
            "Cohort-wide shuffle destroys the relationship between clinical "
            "features and A1c rate while preserving the overall distribution. "
            "Groups whose observed gaps fall outside the null distribution "
            "provide evidence that the finding reflects real signal rather "
            "than a methodological artifact."
        ),
        "significant_groups":     sig_groups,
        "non_significant_groups": ns_groups,
        "results": results_df.to_dict(orient="records"),
    }

    with open(REPORT_PATH, "w") as f:
        json.dump(report, f, indent=2)
    print(f"  ✓ {REPORT_PATH}")
    return report


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    summary, y, idxs, k, cfg      = load_and_fit()
    summary, obs                   = compute_observed_gaps(summary, y, idxs)
    null_gaps                      = run_null_shuffles(summary, y, idxs)
    results_df                     = compute_null_stats(obs, null_gaps)

    print("\n" + "=" * 60)
    print("Generating plots...")
    plot_null_distributions(obs, null_gaps, results_df)
    write_report(results_df, cfg)

    print(f"\n{'=' * 60}")
    print(f"✓ Synthetic null validation complete")
    print(f"  Plots  → {OUTPUT_DIR}/plots/")
    print(f"  CSV    → {OUTPUT_DIR}/null_results.csv")
    print(f"  Report → {REPORT_PATH}")

    sig = results_df[results_df["significant"]]
    ns  = results_df[~results_df["significant"]]
    print(f"\n  Groups with observed gap outside null distribution (p<0.05):")
    for _, r in sig.iterrows():
        print(f"    {r['group']:40s}  gap={r['observed_gap']:+.4f}  "
              f"z={r['z_score']:+.2f}  emp_p={r['empirical_p']:.4f}")
    if len(ns) > 0:
        print(f"\n  Groups within null distribution (p>=0.05):")
        for _, r in ns.iterrows():
            print(f"    {r['group']:40s}  gap={r['observed_gap']:+.4f}  "
                  f"z={r['z_score']:+.2f}  emp_p={r['empirical_p']:.4f}")


if __name__ == "__main__":
    main()