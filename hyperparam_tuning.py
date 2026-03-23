"""
hyperparam_tuning.py — Joint k × Metric Hyperparameter Selection
=================================================================
Run AFTER geometry.py, BEFORE knn_analysis.py.

Reads geometry_report.json to get the validated feature space (PCA-N
or full), then searches all combinations of k × metric to find the
configuration that produces the best peer groups.

The goal is not purely predictive accuracy — it's finding the config
that produces meaningful, stable, internally coherent peer groups.
Evaluation uses three complementary lenses:

  1. CV MAE           — predictive accuracy vs naive baseline
  2. p_hat stability  — do neighbor assignments stabilize as k grows?
  3. Neighbor cohesion — are the k neighbors actually similar patients?

k and metric are searched jointly (Option 1) so the winning metric
is never assumed when selecting k.

Pipeline position:
  geometry.py → [hyperparam_tuning.py] → knn_analysis.py

Inputs:
  KNN_PATH          — model-ready feature matrix (knn_df.csv)
  SUMMARY_PATH      — patient_summary with a1c_per_year target
  GEOMETRY_REPORT   — geometry_report.json (written by geometry.py)

Outputs:
  TUNING_DIR/
    plots/
      1_mae_grid.png          — CV MAE across all k × metric combos
      2_stability.png         — p_hat stability curves per metric
      3_cohesion.png          — neighbor cohesion curves per metric
      4_hypercube_l.png       — ℓ vs k now that d is fixed
      5_winner_summary.png    — summary of winning configuration
    grid_results.csv          — full k × metric grid with all metrics
    stability_results.csv     — p_hat correlations across k per metric
    cohesion_results.csv      — neighbor cohesion across k per metric
  config.json                 ← read by knn_analysis.py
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
from sklearn.neighbors import KNeighborsRegressor, NearestNeighbors
from sklearn.model_selection import cross_val_score

warnings.filterwarnings("ignore")

# ── Config ────────────────────────────────────────────────────────────────────
KNN_PATH        = "knn_df/knn_df.csv"
SUMMARY_PATH    = "patient_summary/patient_summary.csv"
GEOMETRY_REPORT = "geometry_report.json"
TUNING_DIR      = "Tuning Output"
CONFIG_PATH     = "config.json"          # written here, read by knn_analysis.py

RANDOM_STATE    = 42
CV_FOLDS        = 5

# k candidates — wide range to find the elbow properly
K_CANDIDATES    = [10, 25, 50, 75, 100, 150, 200, 300, 500]

# Metrics to compare — cosine excluded (ignores feature magnitude;
# visit rates, age, charlson carry meaningful scale)
CANDIDATE_METRICS = ["euclidean", "manhattan"]

# ── YOUR DECISION — fill these in after reviewing the diagnostic plots ────────
# Leave as None on first run. After reviewing plots 1–4, set your chosen values
# and re-run. This triggers the winner summary plot and writes config.json.
#
# CHOSEN_K must be one of: 10, 25, 50, 75, 100, 150, 200, 300, 500
# CHOSEN_METRIC must be one of: "euclidean", "manhattan"
#
CHOSEN_K      = 100    # e.g. 50
CHOSEN_METRIC = "manhattan"    # e.g. "manhattan"
# ─────────────────────────────────────────────────────────────────────────────

os.makedirs(TUNING_DIR, exist_ok=True)
os.makedirs(f"{TUNING_DIR}/plots", exist_ok=True)

# ── Styling ───────────────────────────────────────────────────────────────────
BG     = "#f9f9f9"
ACCENT = "#2171b5"
WARN   = "#e6550d"
NEG    = "#d73027"
POS    = "#1a9850"
GRAY   = "#888888"

METRIC_COLORS  = {"euclidean": ACCENT, "manhattan": WARN}
METRIC_MARKERS = {"euclidean": "o",    "manhattan": "s"}

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG,
    "axes.edgecolor":   "#cccccc", "axes.grid": True,
    "grid.color":       "#e0e0e0", "grid.linestyle": "--", "grid.linewidth": 0.6,
    "font.family":      "DejaVu Sans",
    "axes.titlesize":   11, "axes.titleweight": "bold",
    "axes.labelsize":   10, "xtick.labelsize":  9, "ytick.labelsize": 9,
})

def _save(fig, name):
    path = f"{TUNING_DIR}/plots/{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"  ✓  {path}")

def _winner_marker(ax, x, y, label="winner"):
    ax.scatter([x], [y], color=POS, s=120, zorder=6,
               marker="*", label=label)
    ax.annotate(label, xy=(x, y), xytext=(x, y * 1.03),
                ha="center", fontsize=8, color=POS, fontweight="bold")


# ─────────────────────────────────────────────────────────────────────────────
# 1. LOAD DATA + APPLY FEATURE SPACE FROM GEOMETRY REPORT
# ─────────────────────────────────────────────────────────────────────────────
def load_inputs():
    print("=" * 60)
    print("Loading inputs...")

    # Geometry report
    if not os.path.exists(GEOMETRY_REPORT):
        raise FileNotFoundError(
            f"{GEOMETRY_REPORT} not found — run geometry.py first."
        )
    with open(GEOMETRY_REPORT) as f:
        geo = json.load(f)

    n_components   = geo["n_components"]
    recommendation = geo["recommendation"]
    space_label    = f"PCA-{n_components}" if n_components else \
                     f"full ({geo['n_features_full']}d)"

    print(f"\n  Geometry report: {GEOMETRY_REPORT}")
    print(f"    Recommendation : {recommendation.upper()} — {space_label}")
    print(f"    Rationale      : {geo['rationale'][:120]}...")

    # Feature matrix + target
    knn_df          = pd.read_csv(KNN_PATH)
    patient_summary = pd.read_csv(SUMMARY_PATH)
    patient_summary["person_id"] = patient_summary["person_id"].astype(str)

    assert len(knn_df) == len(patient_summary), (
        f"Row mismatch: knn_df={len(knn_df):,}  "
        f"patient_summary={len(patient_summary):,}"
    )

    X_raw = knn_df.values.astype(float)
    y     = patient_summary["a1c_per_year"].values
    n, d  = X_raw.shape

    # Apply PCA if geometry recommends it
    if n_components:
        pca   = PCA(n_components=n_components, random_state=RANDOM_STATE)
        X     = pca.fit_transform(X_raw)
        var   = pca.explained_variance_ratio_.sum() * 100
        print(f"\n  Applied PCA: {d}d → {n_components}d  ({var:.1f}% variance)")
    else:
        X = X_raw
        print(f"\n  Using full {d}-dimensional space")

    print(f"  Patients: {n:,}  |  Features after reduction: {X.shape[1]}")
    return X, y, n_components, space_label, geo


# ─────────────────────────────────────────────────────────────────────────────
# 2. NAIVE BASELINES
# ─────────────────────────────────────────────────────────────────────────────
def compute_baselines(y):
    print("\n" + "=" * 60)
    print("Naive baselines (benchmarks for MAE comparison)...")

    baselines = {
        "predict_zero":   float(np.abs(y).mean()),
        "predict_mean":   float(np.abs(y - y.mean()).mean()),
        "predict_median": float(np.abs(y - np.median(y)).mean()),
    }
    best = min(baselines.values())

    print(f"  Always predict 0      MAE = {baselines['predict_zero']:.4f}")
    print(f"  Always predict mean   MAE = {baselines['predict_mean']:.4f}  "
          f"(mean={y.mean():.3f})")
    print(f"  Always predict median MAE = {baselines['predict_median']:.4f}  "
          f"(median={np.median(y):.3f})")
    print(f"\n  KNN must beat {best:.4f} to add value")
    return baselines


# ─────────────────────────────────────────────────────────────────────────────
# 3. JOINT k × METRIC GRID SEARCH
# ─────────────────────────────────────────────────────────────────────────────
def run_grid(X, y):
    """
    For every (k, metric) combination compute:
      - CV MAE (5-fold)
      - Neighbor cohesion: mean within-neighborhood variance of a1c_per_year
      - ℓ: hypercube edge length (d now fixed, so ℓ is purely a function of k)
    """
    print("\n" + "=" * 60)
    print(f"Joint k × metric grid search  "
          f"({len(K_CANDIDATES)} k values × {len(CANDIDATE_METRICS)} metrics = "
          f"{len(K_CANDIDATES) * len(CANDIDATE_METRICS)} combinations)...")

    n, d   = X.shape
    rows   = []
    sample = min(2000, n)
    rng    = np.random.default_rng(RANDOM_STATE)
    s_idx  = rng.choice(n, sample, replace=False)
    X_s, y_s = X[s_idx], y[s_idx]

    for metric in CANDIDATE_METRICS:
        print(f"\n  metric={metric}")
        for k in K_CANDIDATES:
            if k >= n:
                print(f"    k={k:4d}: skipped (k >= n)")
                continue

            # CV MAE
            knn    = KNeighborsRegressor(n_neighbors=k, metric=metric, n_jobs=-1)
            scores = cross_val_score(knn, X, y, cv=CV_FOLDS,
                                      scoring="neg_mean_absolute_error", n_jobs=-1)
            mae_mean = float(-scores.mean())
            mae_std  = float(scores.std())

            # Neighbor cohesion on sample
            nn       = NearestNeighbors(n_neighbors=k + 1,
                                         metric=metric, n_jobs=-1).fit(X_s)
            _, idxs  = nn.kneighbors(X_s)
            cohesion = float(np.array([
                y_s[idxs[i, 1:]].var() for i in range(len(X_s))
            ]).mean())

            # ℓ — now interpretable with d fixed
            ell = float((k / n) ** (1.0 / d))

            rows.append({
                "metric":   metric,
                "k":        k,
                "mae_mean": round(mae_mean, 5),
                "mae_std":  round(mae_std,  5),
                "cohesion": round(cohesion, 5),
                "ell":      round(ell, 4),
            })
            print(f"    k={k:4d}:  MAE={mae_mean:.4f} ± {mae_std:.4f}  "
                  f"cohesion={cohesion:.4f}  ℓ={ell:.3f}")

    grid_df = pd.DataFrame(rows)
    grid_df.to_csv(f"{TUNING_DIR}/grid_results.csv", index=False)
    return grid_df


# ─────────────────────────────────────────────────────────────────────────────
# 4. BOOTSTRAP p_hat STABILITY
# ─────────────────────────────────────────────────────────────────────────────
def run_stability(X, y, n_bootstraps=30, sample_size=2000):
    """
    At each (k, metric), estimate individual patient-level p_hat uncertainty
    via bootstrap resampling.

    Procedure per (k, metric):
      - Draw n_bootstraps samples of `sample_size` patients with replacement
      - For each bootstrap, fit NearestNeighbors on the sample, predict p_hat
        for every patient in the sample
      - Compute std of p_hat across the n_bootstraps draws per patient
      - Report mean std across all patients

    Interpretation:
      - High mean std at k=10 → individual patient predictions are noisy,
        small neighborhood sensitive to which patients happen to be nearby
      - Low mean std at k=100 → predictions stable, flags reliable
      - This is the patient-level complement to CV MAE std (which is fold-level)
    """
    print("\n" + "=" * 60)
    print(f"Bootstrap p_hat stability  "
          f"({n_bootstraps} bootstraps × {sample_size:,} patients per draw)...")
    print(f"  Measures: how much does an individual patient's p_hat vary")
    print(f"  across repeated resamples?  lower std = more stable flags")

    rng     = np.random.default_rng(RANDOM_STATE)
    n       = len(X)
    results = []

    for metric in CANDIDATE_METRICS:
        print(f"\n  metric={metric}")
        for k in K_CANDIDATES:
            if k >= sample_size:
                print(f"    k={k:4d}: skipped (k >= sample_size)")
                continue

            # Collect p_hat per patient across bootstraps
            # Use a fixed patient eval set (first sample_size patients after shuffle)
            eval_idx  = rng.choice(n, sample_size, replace=False)
            X_eval    = X[eval_idx]
            y_eval    = y[eval_idx]
            phats_boot = np.zeros((n_bootstraps, sample_size))

            for b in range(n_bootstraps):
                boot_idx    = rng.choice(sample_size, sample_size, replace=True)
                X_boot      = X_eval[boot_idx]
                y_boot      = y_eval[boot_idx]

                nn          = NearestNeighbors(n_neighbors=k + 1,
                                               metric=metric, n_jobs=-1).fit(X_boot)
                dists, idxs = nn.kneighbors(X_eval)

                # For each patient, average y of their k nearest bootstrap neighbors
                # Skip self-matches (distance == 0) by using k+1 and filtering
                p_hat_b = np.array([
                    y_boot[idxs[i][dists[i] > 0][:k]].mean()
                    if (dists[i] > 0).sum() >= 1
                    else y_boot[idxs[i, 1:k + 1]].mean()
                    for i in range(sample_size)
                ])
                phats_boot[b] = p_hat_b

            # std across bootstraps per patient, then mean across patients
            per_patient_std = phats_boot.std(axis=0)
            mean_std        = float(per_patient_std.mean())
            p90_std         = float(np.percentile(per_patient_std, 90))

            results.append({
                "metric":    metric,
                "k":         k,
                "mean_phat_std": round(mean_std, 5),
                "p90_phat_std":  round(p90_std,  5),
            })
            print(f"    k={k:4d}:  mean p_hat std={mean_std:.4f}  "
                  f"p90={p90_std:.4f}")

    stab_df = pd.DataFrame(results)
    stab_df.to_csv(f"{TUNING_DIR}/stability_results.csv", index=False)
    return stab_df


# ─────────────────────────────────────────────────────────────────────────────
# 5. PLOTS
# ─────────────────────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
# 5. DIAGNOSTIC PLOTS  (no winner markers — runs automatically on first pass)
# ─────────────────────────────────────────────────────────────────────────────
def plot_diagnostics(grid_df, stab_df, baselines, n, d):
    print("\n" + "=" * 60)
    print("Generating diagnostic plots (1–4)...")

    best_baseline = min(baselines.values())

    # ── Plot 1: CV MAE grid ───────────────────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6), facecolor=BG)
    fig.suptitle(f"CV MAE across k × metric  ·  {CV_FOLDS}-fold  ·  feature space: {d}d",
                 fontsize=13, fontweight="bold")

    for metric in CANDIDATE_METRICS:
        sub   = grid_df[grid_df["metric"] == metric].sort_values("k")
        color = METRIC_COLORS[metric]
        ax1.plot(sub["k"], sub["mae_mean"], color=color, lw=2,
                 marker=METRIC_MARKERS[metric], ms=6, label=metric)
        ax1.fill_between(sub["k"],
                         sub["mae_mean"] - sub["mae_std"],
                         sub["mae_mean"] + sub["mae_std"],
                         alpha=0.12, color=color)

    ax1.axhline(baselines["predict_zero"], color=NEG,  lw=1.5, ls="--",
                label=f"Baseline: predict 0  ({baselines['predict_zero']:.3f})")
    ax1.axhline(baselines["predict_mean"], color=GRAY, lw=1.2, ls=":",
                label=f"Baseline: predict mean ({baselines['predict_mean']:.3f})")
    ax1.set_title("CV MAE vs k  ·  shaded = ±1 std across folds\nlower = better")
    ax1.set_xlabel("k (number of neighbors)")
    ax1.set_ylabel("Mean Absolute Error (A1c tests / active year)")
    ax1.set_xticks(K_CANDIDATES)
    ax1.set_xticklabels([str(k) for k in K_CANDIDATES], rotation=45, fontsize=8)
    ax1.legend(fontsize=8)

    for metric in CANDIDATE_METRICS:
        sub     = grid_df[grid_df["metric"] == metric].sort_values("k")
        improve = (best_baseline - sub["mae_mean"]) / best_baseline * 100
        ax2.plot(sub["k"], improve, color=METRIC_COLORS[metric], lw=2,
                 marker=METRIC_MARKERS[metric], ms=6, label=metric)

    ax2.axhline(0, color=NEG, lw=1.2, ls="--", label="Baseline (0% improvement)")
    ax2.set_title("% Improvement over Best Naive Baseline\npositive = KNN adds value")
    ax2.set_xlabel("k (number of neighbors)")
    ax2.set_ylabel("% MAE Improvement over Baseline")
    ax2.set_xticks(K_CANDIDATES)
    ax2.set_xticklabels([str(k) for k in K_CANDIDATES], rotation=45, fontsize=8)
    ax2.legend(fontsize=8)

    plt.tight_layout()
    _save(fig, "1_mae_grid")

    # ── Plot 2: Bootstrap p_hat stability ────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6), facecolor=BG)
    fig.suptitle("Bootstrap p_hat Stability — Individual Patient Prediction Uncertainty",
                 fontsize=13, fontweight="bold")

    for metric in CANDIDATE_METRICS:
        sub = stab_df[stab_df["metric"] == metric].sort_values("k")
        ax1.plot(sub["k"], sub["mean_phat_std"], color=METRIC_COLORS[metric],
                 lw=2, marker=METRIC_MARKERS[metric], ms=7,
                 label=f"{metric} — mean std")
        ax1.fill_between(sub["k"], sub["mean_phat_std"], sub["p90_phat_std"],
                         alpha=0.12, color=METRIC_COLORS[metric],
                         label=f"{metric} — p90 std")

    ax1.set_xticks(sorted(stab_df["k"].unique()))
    ax1.set_xticklabels([str(k) for k in sorted(stab_df["k"].unique())],
                        rotation=45, fontsize=8)
    ax1.set_title("Mean p_hat std across patients vs k\n"
                  "lower = individual predictions more stable across resamples")
    ax1.set_xlabel("k")
    ax1.set_ylabel("Mean std of p_hat  (A1c tests / active year)")
    ax1.legend(fontsize=8)

    ax2.axhline(0, color=GRAY, lw=1, ls="--")
    for metric in CANDIDATE_METRICS:
        sub     = stab_df[stab_df["metric"] == metric].sort_values("k")
        base    = sub["mean_phat_std"].iloc[0]
        pct_red = (base - sub["mean_phat_std"]) / base * 100
        ax2.plot(sub["k"], pct_red, color=METRIC_COLORS[metric],
                 lw=2, marker=METRIC_MARKERS[metric], ms=7, label=metric)

    ax2.set_xticks(sorted(stab_df["k"].unique()))
    ax2.set_xticklabels([str(k) for k in sorted(stab_df["k"].unique())],
                        rotation=45, fontsize=8)
    ax2.set_title("% Reduction in p_hat std relative to smallest k\n"
                  "diminishing returns = point of stability")
    ax2.set_xlabel("k")
    ax2.set_ylabel("% std reduction vs smallest k")
    ax2.legend(fontsize=8)

    plt.tight_layout()
    _save(fig, "2_stability")

    # ── Plot 3: Neighbor cohesion ─────────────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6), facecolor=BG)
    fig.suptitle("Neighbor Cohesion — Within-Neighborhood Variance of a1c_per_year",
                 fontsize=13, fontweight="bold")

    for metric in CANDIDATE_METRICS:
        sub = grid_df[grid_df["metric"] == metric].sort_values("k")
        ax1.plot(sub["k"], sub["cohesion"], color=METRIC_COLORS[metric],
                 lw=2, marker=METRIC_MARKERS[metric], ms=6, label=metric)

    ax1.set_xticks(K_CANDIDATES)
    ax1.set_xticklabels([str(k) for k in K_CANDIDATES], rotation=45, fontsize=8)
    ax1.set_title("Cohesion vs k  (lower = neighbors more similar)\n"
                  "rises as k grows — larger groups include dissimilar patients")
    ax1.set_xlabel("k")
    ax1.set_ylabel("Mean Within-Neighborhood Variance")
    ax1.legend(fontsize=8)

    for metric in CANDIDATE_METRICS:
        sub = grid_df[grid_df["metric"] == metric]
        sc  = ax2.scatter(sub["cohesion"], sub["mae_mean"],
                          c=sub["k"], cmap="Blues",
                          s=60, marker=METRIC_MARKERS[metric],
                          edgecolors=METRIC_COLORS[metric], linewidths=1.5,
                          label=metric, zorder=4)
        for _, row in sub.iterrows():
            ax2.annotate(f"k={int(row['k'])}", xy=(row["cohesion"], row["mae_mean"]),
                         xytext=(2, 2), textcoords="offset points", fontsize=6,
                         color=METRIC_COLORS[metric])

    ax2.set_title("MAE vs Cohesion — Accuracy / Peer Similarity Tradeoff\n"
                  "ideal = bottom-left (accurate AND cohesive)  ·  color = k")
    ax2.set_xlabel("Neighbor Cohesion (lower = more similar neighbors)")
    ax2.set_ylabel("CV MAE")
    ax2.legend(fontsize=8)
    plt.colorbar(sc, ax=ax2, label="k")
    plt.tight_layout()
    _save(fig, "3_cohesion")

    # ── Plot 4: Hypercube ℓ vs k (d now fixed) ───────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 5), facecolor=BG)
    k_range   = np.arange(K_CANDIDATES[0], K_CANDIDATES[-1] + 1)
    ell_curve = (k_range / n) ** (1.0 / d)

    ax.plot(k_range, ell_curve, color=ACCENT, lw=2.5)
    ax.axhline(0.8, color=NEG,  lw=1.5, ls="--", label="ℓ=0.8 (very non-local)")
    ax.axhline(0.5, color=WARN, lw=1.2, ls=":",  label="ℓ=0.5 (half the space)")

    for k in K_CANDIDATES:
        ell_k = (k / n) ** (1.0 / d)
        ax.scatter([k], [ell_k], color=ACCENT, s=50, zorder=5)
        ax.annotate(f"k={k}\nℓ={ell_k:.3f}", xy=(k, ell_k), xytext=(0, 8),
                    textcoords="offset points", ha="center", fontsize=7)

    ax.fill_between(k_range, 0.8, 1.0, alpha=0.06, color=NEG)
    ax.set_xticks(K_CANDIDATES)
    ax.set_xticklabels([str(k) for k in K_CANDIDATES], rotation=45, fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_title(f"Hypercube ℓ vs k  ·  d={d} (fixed by geometry.py)\n"
                 f"ℓ = (k/n)^(1/d)  — fraction of feature range KNN must search")
    ax.set_xlabel("k")
    ax.set_ylabel("ℓ (lower = more local neighborhoods)")
    ax.legend(fontsize=9)
    plt.tight_layout()
    _save(fig, "4_hypercube_l")


# ─────────────────────────────────────────────────────────────────────────────
# 6. WINNER SUMMARY PLOT  (only runs when CHOSEN_K and CHOSEN_METRIC are set)
# ─────────────────────────────────────────────────────────────────────────────
def plot_winner_summary(grid_df, stab_df, baselines, d, chosen_k, chosen_metric):
    print(f"\n  Generating winner summary plot (k={chosen_k}, metric={chosen_metric})...")

    best_baseline = min(baselines.values())
    chosen_row    = grid_df[(grid_df["metric"] == chosen_metric) &
                             (grid_df["k"]      == chosen_k)].iloc[0]
    improvement   = (best_baseline - chosen_row["mae_mean"]) / best_baseline * 100

    stab_row = stab_df[(stab_df["metric"] == chosen_metric) &
                        (stab_df["k"]      == chosen_k)]
    stab_str = ""
    if len(stab_row) > 0:
        stab_str = (f"  p_hat std={stab_row.iloc[0]['mean_phat_std']:.4f}  "
                    f"p90={stab_row.iloc[0]['p90_phat_std']:.4f}")

    fig, axes = plt.subplots(1, 3, figsize=(18, 5), facecolor=BG)
    fig.suptitle(
        f"Winner Summary: k={chosen_k}  metric={chosen_metric}  feature space={d}d\n"
        f"MAE={chosen_row['mae_mean']:.4f} (+{improvement:.1f}% vs baseline)  "
        f"cohesion={chosen_row['cohesion']:.4f}  ℓ={chosen_row['ell']:.3f}"
        + stab_str,
        fontsize=11, fontweight="bold"
    )

    x_pos = np.arange(len(K_CANDIDATES))
    width = 0.35

    # MAE bars — chosen highlighted
    for i, metric in enumerate(CANDIDATE_METRICS):
        sub  = grid_df[grid_df["metric"] == metric].sort_values("k")
        bars = axes[0].bar(x_pos + i * width, sub["mae_mean"], width,
                           color=METRIC_COLORS[metric], edgecolor="white",
                           alpha=0.75, label=metric)
        for j, k in enumerate(sub["k"]):
            if k == chosen_k and metric == chosen_metric:
                bars[j].set_edgecolor(POS)
                bars[j].set_linewidth(3)

    axes[0].axhline(best_baseline, color=NEG, lw=1.5, ls="--",
                    label=f"Best baseline ({best_baseline:.3f})")
    axes[0].set_xticks(x_pos + width / 2)
    axes[0].set_xticklabels([str(k) for k in K_CANDIDATES], rotation=45, fontsize=8)
    axes[0].set_title("MAE — all combinations\n(green border = chosen)")
    axes[0].set_ylabel("CV MAE")
    axes[0].legend(fontsize=8)

    # Cohesion bars — chosen highlighted
    for i, metric in enumerate(CANDIDATE_METRICS):
        sub  = grid_df[grid_df["metric"] == metric].sort_values("k")
        bars = axes[1].bar(x_pos + i * width, sub["cohesion"], width,
                           color=METRIC_COLORS[metric], edgecolor="white",
                           alpha=0.75, label=metric)
        for j, k in enumerate(sub["k"]):
            if k == chosen_k and metric == chosen_metric:
                bars[j].set_edgecolor(POS)
                bars[j].set_linewidth(3)

    axes[1].set_xticks(x_pos + width / 2)
    axes[1].set_xticklabels([str(k) for k in K_CANDIDATES], rotation=45, fontsize=8)
    axes[1].set_title("Cohesion — all combinations\n(lower = more similar neighbors)")
    axes[1].set_ylabel("Mean Within-Neighborhood Variance")
    axes[1].legend(fontsize=8)

    # ℓ bars — chosen highlighted
    ell_vals = [grid_df[grid_df["k"] == k]["ell"].iloc[0] for k in K_CANDIDATES]
    bars     = axes[2].bar(x_pos + width / 2, ell_vals, width * 2,
                           color=ACCENT, edgecolor="white", alpha=0.75)
    for j, k in enumerate(K_CANDIDATES):
        if k == chosen_k:
            bars[j].set_edgecolor(POS)
            bars[j].set_linewidth(3)

    axes[2].axhline(0.8, color=NEG,  lw=1.5, ls="--", label="ℓ=0.8 (warning)")
    axes[2].axhline(0.5, color=WARN, lw=1.2, ls=":",  label="ℓ=0.5")
    axes[2].set_xticks(x_pos + width / 2)
    axes[2].set_xticklabels([str(k) for k in K_CANDIDATES], rotation=45, fontsize=8)
    axes[2].set_ylim(0, 1.05)
    axes[2].set_title("Hypercube ℓ — all k candidates\n(metric-independent)")
    axes[2].set_ylabel("ℓ")
    axes[2].legend(fontsize=8)

    plt.tight_layout()
    _save(fig, "5_winner_summary")


# ─────────────────────────────────────────────────────────────────────────────
# 7. PRINT RANKED SUMMARY  (printed after every run to guide your decision)
# ─────────────────────────────────────────────────────────────────────────────
def print_ranked_summary(grid_df, stab_df, baselines):
    print("\n" + "=" * 60)
    print("All combinations ranked by MAE (your decision — see plots 1–4)...")

    best_baseline = min(baselines.values())
    df = grid_df.copy()
    df["improvement_pct"] = (best_baseline - df["mae_mean"]) / best_baseline * 100

    # Merge stability info
    stab_lookup = stab_df.set_index(["metric", "k"])["mean_phat_std"].to_dict()
    df["phat_std"] = df.apply(
        lambda r: stab_lookup.get((r["metric"], r["k"]), float("nan")), axis=1
    )

    df = df.sort_values("mae_mean")

    print(f"\n  {'k':>5}  {'metric':10}  {'MAE':>8}  {'MAE_std':>8}  "
          f"{'%imprv':>7}  {'cohesion':>9}  {'p_hat_std':>10}  {'ℓ':>6}")
    print(f"  {'-'*5}  {'-'*10}  {'-'*8}  {'-'*8}  "
          f"{'-'*7}  {'-'*9}  {'-'*10}  {'-'*6}")

    for _, row in df.iterrows():
        print(f"  {int(row['k']):>5}  {row['metric']:10}  "
              f"{row['mae_mean']:>8.4f}  {row['mae_std']:>8.4f}  "
              f"{row['improvement_pct']:>6.1f}%  "
              f"{row['cohesion']:>9.4f}  "
              f"{row['phat_std']:>10.4f}  "
              f"{row['ell']:>6.3f}")

    print(f"\n  Set CHOSEN_K and CHOSEN_METRIC at the top of this file,")
    print(f"  then re-run to generate the winner summary plot and config.json.")


# ─────────────────────────────────────────────────────────────────────────────
# 8. WRITE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
def write_config(chosen_k, chosen_metric, chosen_row,
                 n_components, space_label, baselines,
                 stab_df, geo_report):

    best_baseline = min(baselines.values())
    improvement   = float((best_baseline - chosen_row["mae_mean"]) /
                           best_baseline * 100)

    stab_row  = stab_df[(stab_df["metric"] == chosen_metric) &
                         (stab_df["k"]      == chosen_k)]
    stab_note = ""
    if len(stab_row) > 0:
        mean_std  = stab_row.iloc[0]["mean_phat_std"]
        p90_std   = stab_row.iloc[0]["p90_phat_std"]
        stab_note = (f"Bootstrap p_hat stability: mean std={mean_std:.4f}  "
                     f"p90 std={p90_std:.4f}")

    cfg = {
        "feature_space": {
            "source":         "geometry_report.json",
            "recommendation": geo_report["recommendation"],
            "n_components":   n_components,
            "label":          space_label,
        },
        "k":          chosen_k,
        "metric":     chosen_metric,
        "cv_mae":     round(float(chosen_row["mae_mean"]), 5),
        "cv_mae_std": round(float(chosen_row["mae_std"]),  5),
        "cohesion":   round(float(chosen_row["cohesion"]), 5),
        "ell":        round(float(chosen_row["ell"]),      4),
        "naive_baselines": {k: round(v, 5) for k, v in baselines.items()},
        "baseline_improvement_pct": round(improvement, 2),
        "stability_note": stab_note,
        "rationale": {
            "feature_space": geo_report["rationale"],
            "k_metric": (
                f"Joint grid search across k={K_CANDIDATES} × "
                f"metric={CANDIDATE_METRICS} via {CV_FOLDS}-fold CV MAE. "
                f"Chosen by reviewer after examining MAE, cohesion, stability, "
                f"and ℓ diagnostic plots. "
                f"Chosen: k={chosen_k}, metric={chosen_metric}."
            ),
            "metric_clinical_note": (
                "Manhattan distance treats each feature independently "
                "(sum of absolute differences). Euclidean squares differences, "
                "giving disproportionate weight to large deviations on any single "
                "feature. For a mix of binary diagnoses and continuous visit rates, "
                "manhattan avoids a single large age or visit-rate difference "
                "dominating the distance calculation."
            ),
            "ell_note": (
                f"ℓ={chosen_row['ell']:.3f} at chosen configuration — KNN searches "
                f"{chosen_row['ell']*100:.1f}% of each feature's range to find "
                f"k={chosen_k} neighbors in {space_label}. "
                f"Documented limitation of distance-based methods at this "
                f"dimensionality. Group-level gap findings are more reliable than "
                f"individual patient flags."
            ),
        },
    }

    with open(CONFIG_PATH, "w") as f:
        json.dump(cfg, f, indent=2)

    print(f"\n{'=' * 60}")
    print(f"✓ config.json written")
    print(f"  Feature space : {space_label}")
    print(f"  k             : {chosen_k}")
    print(f"  Metric        : {chosen_metric}")
    print(f"  CV MAE        : {chosen_row['mae_mean']:.4f}  "
          f"(+{improvement:.1f}% vs best baseline)")
    print(f"  Cohesion      : {chosen_row['cohesion']:.4f}")
    print(f"  ℓ             : {chosen_row['ell']:.3f}")
    if stab_note:
        print(f"  Stability     : {stab_note}")
    print(f"\n  Next step: run knn_analysis.py (reads config.json)")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    # ── Phase 1: always runs ──────────────────────────────────────────────────
    X, y, n_components, space_label, geo_report = load_inputs()
    n, d = X.shape

    baselines = compute_baselines(y)
    grid_df   = run_grid(X, y)
    stab_df   = run_stability(X, y)

    plot_diagnostics(grid_df, stab_df, baselines, n, d)
    print_ranked_summary(grid_df, stab_df, baselines)

    # ── Phase 2: only runs when CHOSEN_K and CHOSEN_METRIC are set ───────────
    if CHOSEN_K is None or CHOSEN_METRIC is None:
        print(f"\n{'=' * 60}")
        print(f"  Phase 1 complete — diagnostic plots written to {TUNING_DIR}/plots/")
        print(f"  Review plots 1–4 and the ranked table above, then set:")
        print(f"    CHOSEN_K      at line ~79")
        print(f"    CHOSEN_METRIC at line ~80")
        print(f"  Re-run to generate the winner summary and config.json.")
        return

    # Validate choices
    assert CHOSEN_K in K_CANDIDATES, \
        f"CHOSEN_K={CHOSEN_K} not in K_CANDIDATES={K_CANDIDATES}"
    assert CHOSEN_METRIC in CANDIDATE_METRICS, \
        f"CHOSEN_METRIC={CHOSEN_METRIC!r} not in CANDIDATE_METRICS={CANDIDATE_METRICS}"

    chosen_row = grid_df[(grid_df["metric"] == CHOSEN_METRIC) &
                          (grid_df["k"]      == CHOSEN_K)].iloc[0]

    print(f"\n{'=' * 60}")
    print(f"Phase 2 — Finalising chosen configuration...")
    print(f"  k={CHOSEN_K}  metric={CHOSEN_METRIC}")

    plot_winner_summary(grid_df, stab_df, baselines, d, CHOSEN_K, CHOSEN_METRIC)
    write_config(CHOSEN_K, CHOSEN_METRIC, chosen_row,
                 n_components, space_label, baselines,
                 stab_df, geo_report)

    print(f"\n{'=' * 60}")
    print(f"✓ Hyperparameter tuning complete")
    print(f"  Plots  → {TUNING_DIR}/plots/")
    print(f"  Config → {CONFIG_PATH}")


if __name__ == "__main__":
    main()