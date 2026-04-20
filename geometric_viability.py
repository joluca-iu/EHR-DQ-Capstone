"""
geometry.py — Geometric Viability Assessment (Pre-KNN)
=======================================================
Pipeline position: STEP 5 of 8

This script answers one question: is the feature space geometrically
well-behaved enough for a distance-based method like KNN?

This is a DATA question, not a model question. No k, no metric, no MAE.
The goal is to decide whether to use the full feature space or reduce
dimensions via PCA before any modelling begins.

Diagnostics (in order of the story):
  1. Hopkins Statistic       — does the data have any cluster structure at all?
  2. PCA Scree + Variance    — how much information lives in each dimension?
  3. Concentration Ratio     — do distances stay meaningful as dimensions grow?
  4. Hypercube ℓ             — what fraction of the space must KNN search?
     (shown for reference k values — k is not decided here, just illustrated)
  5. Pairwise Distance CV    — do all distances converge to the same value?

Decision logic (written to geometry_report.json):
  - If concentration ratio at full space > RATIO_THRESHOLD and
    PCA gives no meaningful ℓ improvement → recommend full space
  - If ratio degrades sharply and PCA-N captures > VARIANCE_THRESHOLD
    with meaningfully better ℓ → recommend PCA-N at the scree elbow

Inputs:
  KNN_PATH     — model-ready feature matrix (knn_df.csv)

Outputs:
  outputs/geometry/
    plots/
      1_hopkins.png
      2_pca_scree.png
      3_concentration_ratio.png
      4_hypercube_l.png
      5_pairwise_cv.png
    concentration_by_dimension.csv
    hypercube_l_by_dimension.csv
    marginal_drops.csv
    pairwise_cv_by_dimension.csv
  interim/geometry_report.json     ← read by hyperparam_tuning.py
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
KNN_PATH      = "interim/knn_df.csv"
GEOMETRY_DIR  = "outputs/geometry"
REPORT_PATH   = "interim/geometry_report.json"   # read by hyperparam_tuning.py

RANDOM_STATE  = 42
SAMPLE_SIZE   = 1000    # patients sampled for expensive pairwise computations
HOPKINS_DRAWS = 5       # repeat Hopkins to get stable estimate + std dev

# Reference k values shown on hypercube ℓ plot — illustrates k/d tradeoff
# k is NOT decided here; these are for context only
REFERENCE_K_VALUES = [50, 100, 200]

# PCA candidates to evaluate
PCA_COMPONENTS = [5, 10, 15, 20, 25]

# Decision thresholds
RATIO_THRESHOLD    = 0.5   # concentration ratio below this = distances not meaningful
VARIANCE_THRESHOLD = 0.90  # PCA must explain at least this much variance to be preferred
ELL_IMPROVEMENT    = 0.10  # PCA must reduce ℓ by at least this much (absolute) to matter
                            # reference k = median of REFERENCE_K_VALUES

# Feature columns — for reference only, not used in geometry (script operates on raw matrix)
CONTINUOUS_COLS = [
    "age_at_first_adult_visit", "visit_span_years",
    "inpatient_visits_per_active_year", "outpatient_visits_per_active_year",
    "er_visits_per_active_year", "total_visits_per_active_year", "charlson_score",
]

os.makedirs(GEOMETRY_DIR, exist_ok=True)
os.makedirs(f"{GEOMETRY_DIR}/plots", exist_ok=True)
os.makedirs("interim", exist_ok=True)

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
    "axes.labelsize":   10, "xtick.labelsize": 9, "ytick.labelsize": 9,
})

def _save(fig, name):
    path = f"{GEOMETRY_DIR}/plots/{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"  ✓  {path}")

def _n_label(ax, n):
    ax.text(0.98, 0.97, f"n = {n:,}", transform=ax.transAxes,
            ha="right", va="top", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc", alpha=0.8))

def _verdict_box(ax, text, good=True):
    """Annotate an axis with a verdict banner."""
    color = POS if good else NEG
    ax.text(0.5, 0.02, text, transform=ax.transAxes, ha="center", va="bottom",
            fontsize=8, color="white", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.4", fc=color, ec=color, alpha=0.85))


# ─────────────────────────────────────────────────────────────────────────────
# 1. DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────
def load_data():
    print("=" * 60)
    print("Loading data...")
    knn_df = pd.read_csv(KNN_PATH)
    print(f"  Feature matrix: {knn_df.shape[0]:,} patients × {knn_df.shape[1]} features")

    # Drop any non-numeric columns that survived to this point (e.g. date strings)
    non_numeric = [c for c in knn_df.columns
                   if not pd.api.types.is_numeric_dtype(knn_df[c])]
    if non_numeric:
        print(f"  ⚠ Dropping {len(non_numeric)} non-numeric columns: {non_numeric}")
        knn_df = knn_df.drop(columns=non_numeric)

    X = knn_df.values.astype(float)
    return X, knn_df.columns.tolist(), knn_df.shape[0]


# ─────────────────────────────────────────────────────────────────────────────
# 2. HOPKINS STATISTIC
# ─────────────────────────────────────────────────────────────────────────────
def hopkins_statistic(X, m=None, seed=None):
    """
    Estimate the Hopkins statistic for spatial randomness.

    Compares nearest-neighbour distances of real data points vs
    randomly sampled points from the same bounding box.

    H near 0.5 → data is random, no cluster structure
    H near 1.0 → data has strong cluster structure (good for KNN)
    H near 0.0 → data is uniformly distributed (also no clustering)

    m = number of sample points (default: 10% of n, capped at 150)
    """
    rng = np.random.default_rng(seed)   # unique seed per draw — do NOT use RANDOM_STATE here
    n, d = X.shape
    if m is None:
        m = min(150, max(10, n // 10))

    col_min   = X.min(axis=0)
    col_max   = X.max(axis=0)
    col_range = col_max - col_min + 1e-10

    nn = NearestNeighbors(n_neighbors=2, n_jobs=-1).fit(X)

    # Real data: distance from m random real points to their nearest neighbour
    real_idx      = rng.choice(n, m, replace=False)
    real_pts      = X[real_idx]
    real_dists, _ = nn.kneighbors(real_pts)
    u = real_dists[:, 1]   # skip self (index 0)

    # Synthetic data: uniformly random points in the same bounding box
    synthetic    = rng.uniform(size=(m, d)) * col_range + col_min
    syn_dists, _ = nn.kneighbors(synthetic)
    w = syn_dists[:, 0]

    H = w.sum() / (u.sum() + w.sum() + 1e-10)
    return float(H)


def run_hopkins(X):
    print("\n" + "=" * 60)
    print("Diagnostic 1 — Hopkins Statistic (cluster structure)...")

    m_used = min(SAMPLE_SIZE, len(X) // 2)
    # Each draw gets a unique seed derived from RANDOM_STATE so draws are
    # independent but reproducible across runs
    scores = [
        hopkins_statistic(X, m=m_used, seed=RANDOM_STATE + i)
        for i in range(HOPKINS_DRAWS)
    ]
    H_mean = np.mean(scores)
    H_std  = np.std(scores)

    if H_mean >= 0.75:
        interpretation = "strong cluster structure — KNN peer grouping is meaningful"
        verdict = "PASS"
        good    = True
    elif H_mean >= 0.60:
        interpretation = "moderate cluster structure — KNN viable with caveats"
        verdict = "MARGINAL"
        good    = True
    else:
        interpretation = "weak/no cluster structure — data is near-random; KNN peer groups may not be meaningful"
        verdict = "CONCERN"
        good    = False

    print(f"\n  Hopkins H = {H_mean:.6f} ± {H_std:.6f}")
    print(f"  ({HOPKINS_DRAWS} draws × {m_used:,} random patients sampled per draw)")
    print(f"  Verdict  : {verdict} — {interpretation}")
    print(f"\n  Reference:")
    print(f"    H ≈ 0.5  → random (no structure)")
    print(f"    H > 0.75 → strong clustering")
    print(f"    H > 0.90 → very strong clustering")

    # Plot
    fig, ax = plt.subplots(figsize=(7, 4), facecolor=BG)
    ax.barh(["Hopkins H"], [H_mean], xerr=[H_std], color=POS if good else NEG,
            height=0.4, capsize=6, error_kw={"elinewidth": 2, "ecolor": GRAY})
    ax.axvline(0.5,  color=NEG,  lw=1.5, ls="--", label="H=0.5 (random)")
    ax.axvline(0.75, color=WARN, lw=1.5, ls=":",  label="H=0.75 (strong clustering)")
    ax.set_xlim(0, 1)
    ax.set_title(f"Hopkins Statistic — Cluster Structure of Feature Space\n"
                 f"H={H_mean:.6f} ± {H_std:.6f}  "
                 f"({HOPKINS_DRAWS} draws × {m_used:,} samples)  →  {verdict}")
    ax.set_xlabel("Hopkins H  (0.5=random  ·  1.0=strong clusters)")
    ax.legend(fontsize=9)
    _verdict_box(ax, f"{verdict}: {interpretation}", good=good)
    plt.tight_layout()
    _save(fig, "1_hopkins")

    return {"H_mean": round(H_mean, 6), "H_std": round(H_std, 6),
            "verdict": verdict, "interpretation": interpretation}


# ─────────────────────────────────────────────────────────────────────────────
# 3. PCA SCREE + CUMULATIVE VARIANCE
# ─────────────────────────────────────────────────────────────────────────────
def run_pca_scree(X, n_features):
    print("\n" + "=" * 60)
    print("Diagnostic 2 — PCA Scree & Cumulative Variance...")

    pca   = PCA(random_state=RANDOM_STATE).fit(X)
    evr   = pca.explained_variance_ratio_
    cumev = np.cumsum(evr)

    # Find elbow: dimension where marginal variance gain drops below 1%
    marginal   = np.diff(cumev)
    elbow_idx  = np.where(marginal < 0.01)[0]
    elbow_d    = int(elbow_idx[0] + 1) if len(elbow_idx) > 0 else n_features

    # How many components for threshold?
    comp_90 = int(np.searchsorted(cumev, 0.90)) + 1
    comp_95 = int(np.searchsorted(cumev, 0.95)) + 1
    comp_99 = int(np.searchsorted(cumev, 0.99)) + 1

    print(f"\n  Components needed:")
    print(f"    90% variance: {comp_90} components")
    print(f"    95% variance: {comp_95} components")
    print(f"    99% variance: {comp_99} components")
    print(f"  Scree elbow (marginal gain < 1%): ~{elbow_d} components")
    print(f"  Top 5 components explain: {cumev[4]*100:.1f}% of variance")
    print(f"  Top 10 components explain: {cumev[9]*100:.1f}% of variance")

    # Save
    pd.DataFrame({
        "component":          range(1, n_features + 1),
        "variance_explained": evr,
        "cumulative_variance": cumev,
    }).to_csv(f"{GEOMETRY_DIR}/pca_variance.csv", index=False)

    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), facecolor=BG)
    fig.suptitle("PCA Scree — Variance Structure of Feature Space",
                 fontsize=13, fontweight="bold")

    # Scree
    ax1.bar(range(1, min(n_features + 1, 21)), evr[:20] * 100,
            color=ACCENT, edgecolor="white", alpha=0.85)
    ax1.set_title("Variance Explained per Component\n(first 20 shown)")
    ax1.set_xlabel("Principal Component")
    ax1.set_ylabel("Variance Explained (%)")

    # Cumulative
    ax2.plot(range(1, n_features + 1), cumev * 100, color=ACCENT, lw=2)
    ax2.axhline(90, color=WARN, lw=1.2, ls=":", label=f"90%  →  {comp_90} components")
    ax2.axhline(95, color=NEG,  lw=1.2, ls="--", label=f"95%  →  {comp_95} components")
    ax2.axhline(99, color=GRAY, lw=1.2, ls="-.", label=f"99%  →  {comp_99} components")
    ax2.axvline(elbow_d, color=POS, lw=1.5, ls="--",
                label=f"Scree elbow  →  {elbow_d} components")
    for c in PCA_COMPONENTS:
        if c <= n_features:
            v = cumev[c - 1] * 100
            ax2.scatter([c], [v], color=POS, zorder=5, s=40)
            ax2.annotate(f"{v:.0f}%", xy=(c, v), xytext=(c + 0.3, v - 3),
                         fontsize=7, color=POS)
    ax2.set_title("Cumulative Variance Explained\n(candidate PCA reductions marked)")
    ax2.set_xlabel("Number of Components")
    ax2.set_ylabel("Cumulative Variance (%)")
    ax2.set_ylim(0, 105)
    ax2.legend(fontsize=8)

    plt.tight_layout()
    _save(fig, "2_pca_scree")

    return {
        "elbow_d":  elbow_d,
        "comp_90":  comp_90,
        "comp_95":  comp_95,
        "comp_99":  comp_99,
        "cumulative_variance": {i + 1: round(float(v), 4) for i, v in enumerate(cumev)},
    }


# ─────────────────────────────────────────────────────────────────────────────
# 4. CONCENTRATION RATIO vs DIMENSIONS
# ─────────────────────────────────────────────────────────────────────────────
def run_concentration_ratio(X, n_features):
    print("\n" + "=" * 60)
    print("Diagnostic 3 — Concentration Ratio vs Dimensions...")
    print("  (euclidean only — metric-agnostic data property)")

    rng         = np.random.default_rng(RANDOM_STATE)
    sample_size = min(SAMPLE_SIZE, len(X))
    idx         = rng.choice(len(X), sample_size, replace=False)
    X_sample    = X[idx]

    # Evaluate at evenly spaced dimension steps
    step      = max(1, n_features // 20)
    dim_range = list(range(3, n_features + 1, step))
    if n_features not in dim_range:
        dim_range.append(n_features)

    ratios = []
    for d in dim_range:
        X_d   = PCA(n_components=d, random_state=RANDOM_STATE).fit_transform(X_sample)
        nbrs  = NearestNeighbors(n_neighbors=min(50, sample_size - 1),
                                  metric="euclidean", n_jobs=-1).fit(X_d)
        dists, _ = nbrs.kneighbors(X_d)
        r = ((dists[:, -1] - dists[:, 1]) / (dists[:, 1] + 1e-10)).mean()
        ratios.append(r)

    ratio_full = ratios[-1]

    # Marginal drops
    arr  = np.array(ratios)
    drop_rows = []
    for i in range(len(dim_range) - 1):
        drop = arr[i] - arr[i + 1]
        drop_rows.append({
            "from_dim":      dim_range[i],
            "to_dim":        dim_range[i + 1],
            "ratio_at_from": round(float(arr[i]),     4),
            "ratio_at_to":   round(float(arr[i + 1]), 4),
            "abs_drop":      round(float(drop),       4),
            "pct_drop":      round(float(drop / (arr[i] + 1e-10) * 100), 2),
        })
    drop_df = pd.DataFrame(drop_rows)
    top5    = drop_df.sort_values("abs_drop", ascending=False).head(5)

    print(f"\n  Concentration ratio at full {n_features}-dim space: {ratio_full:.3f}")
    print(f"  {'> 1.5':8s} → distances are well-spread, KNN geometry is healthy")
    print(f"  {'0.5–1.5':8s} → moderate, usable")
    print(f"  {'< 0.5':8s} → distances concentrating, KNN struggling")

    print(f"\n  Top 5 dimension steps by concentration drop:")
    print(f"    {'Dims':>8}  {'Abs Drop':>10}  {'% Drop':>8}  {'Ratio After':>12}")
    for _, row in top5.iterrows():
        print(f"    {int(row['from_dim']):>3}→{int(row['to_dim']):<4}  "
              f"{row['abs_drop']:>10.4f}  {row['pct_drop']:>7.1f}%  "
              f"{row['ratio_at_to']:>12.4f}")

    # Save
    pd.DataFrame({
        "n_dimensions":       dim_range,
        "concentration_ratio": ratios,
    }).to_csv(f"{GEOMETRY_DIR}/concentration_by_dimension.csv", index=False)
    drop_df.to_csv(f"{GEOMETRY_DIR}/marginal_drops.csv", index=False)

    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), facecolor=BG)
    fig.suptitle("Concentration Ratio — Distance Meaningfulness vs Dimensions",
                 fontsize=13, fontweight="bold")

    ax1.plot(dim_range, ratios, color=ACCENT, lw=2, marker="o", ms=5)
    ax1.axhline(1.5, color=POS,  lw=1.2, ls="--", label="1.5 (healthy)")
    ax1.axhline(0.5, color=NEG,  lw=1.2, ls="--", label="0.5 (concern)")
    ax1.axvline(n_features, color=GRAY, lw=1.2, ls=":",
                label=f"Full space ({n_features}d)  ratio={ratio_full:.3f}")
    for c in PCA_COMPONENTS:
        if c in dim_range:
            i   = dim_range.index(c)
            ax1.scatter([c], [ratios[i]], color=WARN, zorder=5, s=50)
    ax1.set_title("Concentration Ratio vs Dimensions\n"
                  "(orange dots = PCA candidates  ·  higher = better)")
    ax1.set_xlabel("Number of Dimensions")
    ax1.set_ylabel("Mean Concentration Ratio")
    ax1.legend(fontsize=8)
    verdict_good = ratio_full > 0.5
    _verdict_box(ax1,
                 f"Full space ratio={ratio_full:.3f} — "
                 f"{'distances meaningful' if verdict_good else 'distances concentrating'}",
                 good=verdict_good)

    # Marginal drop bar chart
    ax2.bar(range(len(drop_df)), drop_df["abs_drop"],
            color=ACCENT, edgecolor="white", alpha=0.8)
    ax2.set_xticks(range(len(drop_df)))
    ax2.set_xticklabels(
        [f"{int(r['from_dim'])}→{int(r['to_dim'])}" for _, r in drop_df.iterrows()],
        rotation=45, ha="right", fontsize=7
    )
    ax2.set_title("Marginal Concentration Drop per Dimension Step\n"
                  "(large bars = adding that dimension hurts geometry most)")
    ax2.set_xlabel("Dimension Step")
    ax2.set_ylabel("Absolute Drop in Concentration Ratio")

    plt.tight_layout()
    _save(fig, "3_concentration_ratio")

    return {
        "ratio_full_space": round(float(ratio_full), 4),
        "drop_df":          drop_df,
        "dim_range":        dim_range,
        "ratios":           ratios,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 5. HYPERCUBE ℓ vs DIMENSIONS
# ─────────────────────────────────────────────────────────────────────────────
def run_hypercube_l(X, n_features):
    print("\n" + "=" * 60)
    print("Diagnostic 4 — Hypercube ℓ vs Dimensions...")
    print(f"  Reference k values shown: {REFERENCE_K_VALUES}")
    print(f"  (k is not decided here — these illustrate the k/d tradeoff)")

    n    = len(X)
    dims = list(range(1, n_features + 1))

    ell_by_k = {}
    for k in REFERENCE_K_VALUES:
        ell_by_k[k] = [(k / n) ** (1.0 / d) for d in dims]

    # Print at candidate PCA dimensions for each reference k
    print(f"\n  ℓ at candidate feature spaces:")
    header = f"  {'Space':18s}" + "".join(f"  k={k}" for k in REFERENCE_K_VALUES)
    print(header)
    spaces = [f"full ({n_features}d)"] + [f"PCA-{c}" for c in PCA_COMPONENTS if c < n_features]
    d_vals = [n_features] + [c for c in PCA_COMPONENTS if c < n_features]
    for space, d in zip(spaces, d_vals):
        row = f"  {space:18s}"
        for k in REFERENCE_K_VALUES:
            ell = (k / n) ** (1.0 / d)
            row += f"  {ell:.3f}"
        print(row)

    # Save
    ell_rows = []
    for d in dims:
        row = {"n_dimensions": d}
        for k in REFERENCE_K_VALUES:
            row[f"ell_k{k}"] = round((k / n) ** (1.0 / d), 4)
        ell_rows.append(row)
    pd.DataFrame(ell_rows).to_csv(f"{GEOMETRY_DIR}/hypercube_l_by_dimension.csv", index=False)

    # Plot
    fig, ax = plt.subplots(figsize=(10, 6), facecolor=BG)
    colors  = plt.cm.Blues(np.linspace(0.4, 0.9, len(REFERENCE_K_VALUES)))
    for k, color in zip(REFERENCE_K_VALUES, colors):
        ax.plot(dims, ell_by_k[k], lw=2, color=color, label=f"k={k}")

    ax.axhline(0.8, color=NEG,  lw=1.5, ls="--", label="ℓ=0.8 (warning — very non-local)")
    ax.axhline(0.5, color=WARN, lw=1.5, ls=":",  label="ℓ=0.5 (half the feature space)")
    ax.axvline(n_features, color=GRAY, lw=1.2, ls=":", label=f"Full space ({n_features}d)")

    # Mark PCA candidates
    for c in PCA_COMPONENTS:
        if c < n_features:
            ax.axvline(c, color=POS, lw=0.8, ls=":", alpha=0.6)
            ax.text(c + 0.2, 0.97, f"PCA-{c}", fontsize=7, color=POS,
                    transform=ax.get_xaxis_transform(), va="top")

    ax.fill_between(dims, 0.8, 1.0, alpha=0.06, color=NEG, label="non-local zone (ℓ>0.8)")
    ax.set_xlim(1, n_features)
    ax.set_ylim(0, 1.05)
    ax.set_title("Hypercube ℓ vs Dimensions\n"
                 "ℓ = fraction of each feature's range KNN must search to find k neighbors\n"
                 "(reference k values shown — k is decided in the grid search, not here)")
    ax.set_xlabel("Number of Dimensions")
    ax.set_ylabel("ℓ  (lower = more local neighborhoods)")
    ax.legend(fontsize=9, loc="upper right")
    plt.tight_layout()
    _save(fig, "4_hypercube_l")

    return {"ell_by_k": {k: round((k / n) ** (1.0 / n_features), 4)
                         for k in REFERENCE_K_VALUES}}


# ─────────────────────────────────────────────────────────────────────────────
# 6. PAIRWISE DISTANCE CV vs DIMENSIONS
# ─────────────────────────────────────────────────────────────────────────────
def run_pairwise_cv(X, n_features):
    print("\n" + "=" * 60)
    print("Diagnostic 5 — Pairwise Distance CV vs Dimensions...")
    print("  (euclidean only — tests whether distances concentrate as d grows)")

    rng         = np.random.default_rng(RANDOM_STATE)
    sample_size = min(SAMPLE_SIZE, len(X))
    idx         = rng.choice(len(X), sample_size, replace=False)
    X_sample    = X[idx]

    pair_idx1 = rng.choice(sample_size, 500, replace=True)
    pair_idx2 = rng.choice(sample_size, 500, replace=True)
    mask      = pair_idx1 != pair_idx2
    pair_idx1, pair_idx2 = pair_idx1[mask], pair_idx2[mask]

    dim_subsets = sorted(set([3, 5, 10, 15, 20, n_features]))
    cv_values   = {}
    pdist_store = {}

    print(f"\n  CV of pairwise distances (lower = distances concentrating = curse):")
    for d in dim_subsets:
        X_d    = PCA(n_components=min(d, n_features),
                      random_state=RANDOM_STATE).fit_transform(X_sample)
        diffs  = X_d[pair_idx1] - X_d[pair_idx2]
        pdists = np.sqrt((diffs ** 2).sum(axis=1))
        cv     = pdists.std() / (np.abs(pdists).mean() + 1e-10)
        cv_values[d]   = round(float(cv), 4)
        pdist_store[d] = pdists
        print(f"    d={d:2d}: CV={cv:.3f}")

    pd.DataFrame([{"n_dimensions": d, "pairwise_cv": cv}
                  for d, cv in cv_values.items()]) \
        .to_csv(f"{GEOMETRY_DIR}/pairwise_cv_by_dimension.csv", index=False)

    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), facecolor=BG)
    fig.suptitle("Pairwise Distance Distribution — Concentration Check",
                 fontsize=13, fontweight="bold")

    colors_p = plt.cm.Blues(np.linspace(0.3, 0.95, len(dim_subsets)))
    for d, color in zip(dim_subsets, colors_p):
        ax1.hist(pdist_store[d], bins=40, alpha=0.55, color=color,
                 edgecolor="white", label=f"d={d}  CV={cv_values[d]:.2f}")
    ax1.set_title("Pairwise Distance Distributions\n"
                  "Narrowing across dimensions = curse of dimensionality")
    ax1.set_xlabel("Euclidean Distance")
    ax1.set_ylabel("# Patient Pairs (sample)")
    ax1.legend(fontsize=8)

    ax2.plot(list(cv_values.keys()), list(cv_values.values()),
             color=ACCENT, lw=2, marker="o", ms=6)
    ax2.axhline(0.3, color=NEG,  lw=1.2, ls="--",
                label="CV=0.3 (concern — distances converging)")
    ax2.axhline(0.5, color=WARN, lw=1.2, ls=":",
                label="CV=0.5 (moderate)")
    ax2.set_title("Pairwise Distance CV vs Dimensions\n"
                  "higher CV = distances still spread out = distances meaningful")
    ax2.set_xlabel("Number of Dimensions")
    ax2.set_ylabel("Coefficient of Variation")
    ax2.legend(fontsize=8)

    plt.tight_layout()
    _save(fig, "5_pairwise_cv")

    return cv_values


# ─────────────────────────────────────────────────────────────────────────────
# 7. DECISION + REPORT
# ─────────────────────────────────────────────────────────────────────────────
def make_decision(n_features, n_patients,
                  hopkins_results, scree_results,
                  concentration_results, hypercube_results, pairwise_results):
    """
    Synthesize all geometric diagnostics into a single feature space recommendation.
    Decision is written to geometry_report.json for dimensionality.py to read.
    """
    print("\n" + "=" * 60)
    print("Decision — Recommended Feature Space...")

    ratio_full  = concentration_results["ratio_full_space"]
    cv_full     = pairwise_results[n_features]
    H           = hopkins_results["H_mean"]
    comp_90     = scree_results["comp_90"]
    elbow_d     = scree_results["elbow_d"]

    # Reference ℓ at median reference k, full space vs best PCA candidate
    ref_k       = sorted(REFERENCE_K_VALUES)[len(REFERENCE_K_VALUES) // 2]
    ell_full    = (ref_k / n_patients) ** (1.0 / n_features)
    best_pca    = min(PCA_COMPONENTS, key=lambda c: abs(c - elbow_d))
    ell_pca     = (ref_k / n_patients) ** (1.0 / best_pca)
    ell_gain    = ell_full - ell_pca

    # Flags
    flag_hopkins     = H < 0.60
    flag_ratio       = ratio_full < RATIO_THRESHOLD
    flag_cv          = cv_full < 0.3
    pca_helps_ell    = ell_gain >= ELL_IMPROVEMENT
    pca_has_variance = scree_results["cumulative_variance"].get(best_pca, 0) >= VARIANCE_THRESHOLD

    reasons = []
    if flag_hopkins:
        reasons.append(f"Low Hopkins H={H:.3f} — data has little cluster structure")
    if flag_ratio:
        reasons.append(f"Low concentration ratio={ratio_full:.3f} — distances concentrating")
    if flag_cv:
        reasons.append(f"Low pairwise CV={cv_full:.3f} — distances near-uniform")

    # Recommendation logic
    if not (flag_ratio or flag_cv) and not (pca_helps_ell and pca_has_variance):
        recommendation  = "full"
        n_components    = None
        rationale       = (
            f"Full {n_features}-dimensional space is geometrically viable. "
            f"Concentration ratio={ratio_full:.3f} (>0.5), pairwise CV={cv_full:.3f}. "
            f"PCA reduction to {best_pca} components would improve ℓ by only "
            f"{ell_gain:.3f} (threshold={ELL_IMPROVEMENT}), not a meaningful gain. "
            f"Proceed with full space."
        )
    elif pca_helps_ell and pca_has_variance:
        recommendation  = "pca"
        n_components    = best_pca
        var_at_elbow    = round(scree_results["cumulative_variance"].get(best_pca, 0) * 100, 1)
        rationale       = (
            f"PCA reduction recommended. "
            f"Full space issues: {'; '.join(reasons) if reasons else 'none critical'}. "
            f"PCA-{best_pca} captures {var_at_elbow}% variance and reduces ℓ by "
            f"{ell_gain:.3f} (from {ell_full:.3f} to {ell_pca:.3f} at k={ref_k}). "
            f"Scree elbow at ~{elbow_d} components supports this reduction."
        )
    else:
        recommendation  = "full"
        n_components    = None
        rationale       = (
            f"Geometry has concerns but PCA does not clearly help. "
            f"{'; '.join(reasons)}. "
            f"PCA-{best_pca} ℓ improvement={ell_gain:.3f} (threshold={ELL_IMPROVEMENT}), "
            f"variance={scree_results['cumulative_variance'].get(best_pca, 0)*100:.1f}%. "
            f"Proceeding with full space — document as limitation."
        )

    print(f"\n  Recommendation: {recommendation.upper()} SPACE"
          + (f" (PCA-{n_components})" if n_components else f" ({n_features}d)"))
    print(f"\n  Rationale: {rationale}")

    if reasons:
        print(f"\n  ⚠  Geometric concerns (document in methods):")
        for r in reasons:
            print(f"     • {r}")

    report = {
        "recommendation":   recommendation,
        "n_components":     n_components,
        "n_features_full":  n_features,
        "n_patients":       n_patients,
        "rationale":        rationale,
        "geometric_concerns": reasons,
        "diagnostics": {
            "hopkins_H":           hopkins_results["H_mean"],
            "hopkins_verdict":     hopkins_results["verdict"],
            "concentration_ratio_full": ratio_full,
            "pairwise_cv_full":    cv_full,
            "ell_full_ref_k":      round(ell_full, 4),
            "ell_pca_ref_k":       round(ell_pca,  4),
            "ell_gain_from_pca":   round(ell_gain,  4),
            "pca_elbow_d":         elbow_d,
            "pca_comp_90pct_var":  comp_90,
            "reference_k_for_ell": ref_k,
        },
    }

    with open(REPORT_PATH, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n  ✓ Report written to {REPORT_PATH}")
    print(f"    hyperparam_tuning.py will read this to fix the feature space.")

    return report


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    X, feature_names, n_patients = load_data()
    n_features = X.shape[1]

    print(f"\n  Running geometry diagnostics on {n_patients:,} patients × {n_features} features")
    print(f"  Sample size for distance computations: {min(SAMPLE_SIZE, n_patients):,}")

    # Diagnostic 1 — cluster structure
    hopkins_results = run_hopkins(X)

    # Diagnostic 2 — PCA scree
    scree_results = run_pca_scree(X, n_features)

    # Diagnostic 3 — concentration ratio
    concentration_results = run_concentration_ratio(X, n_features)

    # Diagnostic 4 — hypercube ℓ (reference k values only, no decision)
    hypercube_results = run_hypercube_l(X, n_features)

    # Diagnostic 5 — pairwise distance CV
    pairwise_results = run_pairwise_cv(X, n_features)

    # Decision + write report
    report = make_decision(
        n_features, n_patients,
        hopkins_results, scree_results,
        concentration_results, hypercube_results, pairwise_results,
    )

    print(f"\n{'=' * 60}")
    print(f"✓ Geometry assessment complete")
    print(f"  Plots  → {GEOMETRY_DIR}/plots/")
    print(f"  Data   → {GEOMETRY_DIR}/*.csv")
    print(f"  Report → {REPORT_PATH}")
    print(f"\n  Next step: hyperparam_tuning.py")


if __name__ == "__main__":
    main()