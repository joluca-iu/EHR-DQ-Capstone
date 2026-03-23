"""
KNN Regression — A1c Rate Under/Over-Testing Analysis
=======================================================
Target:   a1c_per_year (continuous)
p_hat:    mean a1c_per_year of k nearest neighbors
gap:      a1c_per_year - p_hat
          negative = under-tested vs peers
          positive = over-tested vs peers
Flagged:  bottom FLAG_PERCENTILE% of gap  → under-tested
          top    FLAG_PERCENTILE% of gap  → over-tested
"""

import matplotlib
matplotlib.use("Agg")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA
import os
import warnings
warnings.filterwarnings("ignore")

# ── Config ────────────────────────────────────────────────────────────────────
KNN_PATH         = "knn_df/knn_df.csv"
SUMMARY_PATH     = "patient_summary/patient_summary.csv"
OUTPUT_DIR       = "KNN Output"
K_VALUES         = [50, 100, 200]
PRIMARY_K        = 100
FLAG_PERCENTILE  = 10         # flag bottom X% (under-tested) and top X% (over-tested) by gap
RANDOM_STATE     = 42
DISTANCE_METRICS = ["euclidean", "manhattan", "cosine"]

# One-hot encoded columns (race, gender, diagnoses) are intentionally left as 0/1
# and NOT standardized. This gives them less influence on KNN distances than
# continuous features (age, visit rates, charlson score), which is clinically
# reasonable — a single binary diagnosis should carry less weight than a
# patient's overall visit intensity or age in determining similarity.

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(f"{OUTPUT_DIR}/plots", exist_ok=True)

# ── Styling ───────────────────────────────────────────────────────────────────
BG      = "#f9f9f9"
ACCENT  = "#2171b5"
WARN    = "#e6550d"
NEG     = "#d73027"
POS     = "#1a9850"

plt.rcParams.update({
    "figure.facecolor":  BG,
    "axes.facecolor":    BG,
    "axes.edgecolor":    "#cccccc",
    "axes.grid":         True,
    "grid.color":        "#e0e0e0",
    "grid.linestyle":    "--",
    "grid.linewidth":    0.6,
    "font.family":       "DejaVu Sans",
    "axes.titlesize":    12,
    "axes.titleweight":  "bold",
    "axes.labelsize":    10,
    "xtick.labelsize":   9,
    "ytick.labelsize":   9,
})

def _save(fig, name):
    path = f"{OUTPUT_DIR}/plots/{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"  ✓  {path}")

def _n_label(ax, n):
    ax.text(0.98, 0.97, f"n = {n:,}", transform=ax.transAxes,
            ha="right", va="top", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc", alpha=0.8))

# ── Feature definitions ───────────────────────────────────────────────────────
GENDER_COLS = [
    "gender_concept_name_FEMALE",
    "gender_concept_name_MALE",
    "gender_concept_name_Unknown",
]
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
DIAG_COLS = [
    "myocardial_infarction", "congestive_heart_failure", "peripheral_vascular_disease",
    "cerebrovascular_disease", "dementia", "chronic_pulmonary_disease",
    "rheumatologic_disease", "peptic_ulcer_disease", "mild_liver_disease",
    "diabetes_mild_to_moderate", "diabetes_with_chronic_complications",
    "hemoplegia_or_paralegia", "renal_disease", "any_malignancy",
    "moderate_to_severe_liver_disease", "metastatic_solid_tumor", "aids",
]
CONTINUOUS_COLS = [
    "age_at_first_adult_visit",
    "visit_span_years",
    "inpatient_visits_per_active_year",
    "outpatient_visits_per_active_year",
    "er_visits_per_active_year",
    "total_visits_per_active_year",
    "charlson_score",
]

def _onehot_to_series(df, cols, prefix_parts=3):
    """Reconstruct categorical label from one-hot columns."""
    present = [c for c in cols if c in df.columns]
    if not present:
        return pd.Series(["Unknown"] * len(df), index=df.index)

    # Find the prefix by taking everything up to and including the Nth underscore
    # e.g. "race_concept_name_White" -> prefix="race_concept_name_", label="White"
    # e.g. "gender_concept_name_FEMALE" -> prefix="gender_concept_name_", label="FEMALE"
    prefix = "_".join(present[0].split("_")[:prefix_parts]) + "_"
    label_map = {c: c.replace(prefix, "", 1) for c in present}

    # For each patient take the column with value=1; if all zero -> Unknown
    has_flag    = df[present].sum(axis=1) > 0
    result      = pd.Series("Unknown", index=df.index)
    result[has_flag] = df.loc[has_flag, present].idxmax(axis=1).map(label_map)
    return result


# ─────────────────────────────────────────────────────────────────────────────
# 1. DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────
def load_data():
    print("=" * 60)
    print("Loading data...")
    knn_df          = pd.read_csv(KNN_PATH)
    patient_summary = pd.read_csv(SUMMARY_PATH)
    patient_summary["person_id"] = patient_summary["person_id"].astype(str)

    # knn_df is model-ready — person_id and non-feature columns already dropped.
    # Row order must match patient_summary, so validate counts align.
    assert len(knn_df) == len(patient_summary), (
        f"Row count mismatch: knn_df={len(knn_df):,}  patient_summary={len(patient_summary):,}. "
        f"Ensure both were saved from the same pipeline run in the same order."
    )

    # Validate expected feature columns exist
    all_feature_cols = CONTINUOUS_COLS + DIAG_COLS + RACE_COLS + GENDER_COLS
    present = [c for c in all_feature_cols if c in knn_df.columns]
    missing = [c for c in all_feature_cols if c not in knn_df.columns]
    if missing:
        print(f"  ⚠  Missing feature columns: {missing}")

    print(f"  KNN features:    {knn_df.shape[0]:,} patients x {knn_df.shape[1]} features")
    print(f"  Patient summary: {patient_summary.shape[0]:,} patients")
    print(f"  Features used:   {len(present)}")
    print(f"  A1c rate — mean: {patient_summary['a1c_per_year'].mean():.3f}  "
          f"median: {patient_summary['a1c_per_year'].median():.3f}  "
          f"zero: {(patient_summary['a1c_per_year'] == 0).sum():,} patients "
          f"({(patient_summary['a1c_per_year'] == 0).mean():.1%})")
    return knn_df, patient_summary, present


# ─────────────────────────────────────────────────────────────────────────────
# 2. CURSE OF DIMENSIONALITY CHECK
# ─────────────────────────────────────────────────────────────────────────────
def check_curse_of_dimensionality(knn_df, feature_cols):
    """
    Three complementary curse of dimensionality diagnostics, run across all distance metrics:
    1. Distance concentration ratio  — are nearest neighbors meaningfully closer than farthest?
    2. Hypercube edge length ℓ       — how much of feature space is needed to find k neighbors?
    3. Pairwise distance distribution — do all distances converge to the same value?
    Plot 2 replaces arbitrary stabilization threshold with a marginal drop table showing
    which dimension steps cause the largest ratio drops.
    """
    print("\n" + "=" * 60)
    print("Curse of Dimensionality Check...")

    X          = knn_df[feature_cols].values
    n          = len(X)
    n_features = X.shape[1]

    sample_size = min(1000, n)
    rng         = np.random.default_rng(RANDOM_STATE)
    idx         = rng.choice(n, sample_size, replace=False)
    X_sample    = X[idx]

    step      = max(1, n_features // 20)
    dim_range = list(range(3, n_features + 1, step))
    if n_features not in dim_range:
        dim_range.append(n_features)

    # ── 1. Distance Concentration Ratio — all metrics ────────────────────────
    print(f"\n  [1] Distance Concentration Ratio (full {n_features}-dim space):")
    mean_ratios = {}   # metric -> mean ratio in full space
    dim_ratios  = {}   # metric -> list of ratios across dim_range

    for metric in DISTANCE_METRICS:
        # Full space ratio
        nbrs     = NearestNeighbors(n_neighbors=min(50, sample_size - 1),
                                     metric=metric, n_jobs=-1).fit(X_sample)
        dists, _ = nbrs.kneighbors(X_sample)
        max_d    = dists[:, -1]
        min_d    = dists[:, 1]
        ratios_m          = (max_d - min_d) / (min_d + 1e-10)
        mean_ratios[metric] = ratios_m.mean()
        print(f"      {metric:12s}: {mean_ratios[metric]:.3f}")

        # Ratio vs dimensions (using euclidean in PCA space — PCA is metric-agnostic)
        # but we measure with the target metric each time
        dim_r = []
        for d in dim_range:
            pca_d     = PCA(n_components=d, random_state=RANDOM_STATE).fit_transform(X_sample)
            nb_d      = NearestNeighbors(n_neighbors=min(50, sample_size - 1),
                                          metric=metric, n_jobs=-1).fit(pca_d)
            dist_d, _ = nb_d.kneighbors(pca_d)
            r = ((dist_d[:, -1] - dist_d[:, 1]) / (dist_d[:, 1] + 1e-10)).mean()
            dim_r.append(r)
        dim_ratios[metric] = dim_r

    # ── Marginal drop table ───────────────────────────────────────────────────
    # For each metric: which dimension steps caused the largest absolute drops?
    print(f"\n  [1b] Top dimension steps by marginal ratio drop:")
    drop_rows = []
    for metric in DISTANCE_METRICS:
        arr   = np.array(dim_ratios[metric])
        drops = arr[:-1] - arr[1:]          # absolute drop at each step
        for i, drop in enumerate(drops):
            drop_rows.append({
                "metric":    metric,
                "from_dim":  dim_range[i],
                "to_dim":    dim_range[i + 1],
                "ratio_at_from": arr[i],
                "ratio_at_to":   arr[i + 1],
                "abs_drop":  drop,
                "pct_drop":  drop / (arr[i] + 1e-10) * 100,
            })

    drop_df = pd.DataFrame(drop_rows)
    drop_df.to_csv(f"{OUTPUT_DIR}/curse_dim_marginal_drops.csv", index=False)

    # Print top 5 drops per metric
    for metric in DISTANCE_METRICS:
        top = drop_df[drop_df["metric"] == metric] \
                .sort_values("abs_drop", ascending=False).head(5)
        print(f"\n      {metric}:")
        print(f"      {'Dims':>12}  {'Abs Drop':>10}  {'% Drop':>8}  {'Ratio After':>12}")
        for _, row in top.iterrows():
            print(f"      {int(row['from_dim']):>4}→{int(row['to_dim']):<6}  "
                  f"{row['abs_drop']:>10.4f}  {row['pct_drop']:>7.1f}%  "
                  f"{row['ratio_at_to']:>12.4f}")

    # ── 2. Hypercube Edge Length ℓ ────────────────────────────────────────────
    ell_values = [(PRIMARY_K / n) ** (1.0 / d) for d in range(1, n_features + 1)]
    ell_full   = ell_values[n_features - 1]

    print(f"\n  [2] Hypercube Edge Length ℓ (k={PRIMARY_K}, n={n:,}, d={n_features}):")
    print(f"      ℓ = {ell_full:.3f}  →  KNN searches {ell_full*100:.1f}% of each feature's range")
    print(f"      (ℓ near 0 = truly local neighbors; ℓ near 1 = global search)")

    # ── 3. Pairwise Distance Distribution — all metrics ──────────────────────
    pair_idx1 = rng.choice(sample_size, 500, replace=True)
    pair_idx2 = rng.choice(sample_size, 500, replace=True)
    mask      = pair_idx1 != pair_idx2
    pair_idx1, pair_idx2 = pair_idx1[mask], pair_idx2[mask]

    dim_subsets = sorted(set([3, 5, 10, 20, n_features]))
    # Pairwise CVs per metric per dim subset
    pw_cvs = {m: {} for m in DISTANCE_METRICS}

    print(f"\n  [3] Pairwise Distance CV by metric (lower = concentrating = curse):")
    for metric in DISTANCE_METRICS:
        print(f"      {metric}:", end="")
        for d in dim_subsets:
            pca_d  = PCA(n_components=min(d, n_features),
                          random_state=RANDOM_STATE).fit_transform(X_sample)
            if metric == "cosine":
                # cosine distance via manual calculation
                norms  = np.linalg.norm(pca_d, axis=1, keepdims=True) + 1e-10
                normed = pca_d / norms
                sims   = np.sum(normed[pair_idx1] * normed[pair_idx2], axis=1)
                pdists = 1 - sims
            else:
                diffs  = pca_d[pair_idx1] - pca_d[pair_idx2]
                if metric == "euclidean":
                    pdists = np.sqrt((diffs ** 2).sum(axis=1))
                else:  # manhattan
                    pdists = np.abs(diffs).sum(axis=1)
            cv = pdists.std() / (np.abs(pdists).mean() + 1e-10)
            pw_cvs[metric][d] = (pdists, cv)
            print(f"  d={d}: {cv:.3f}", end="")
        print()

    # ── Plots ─────────────────────────────────────────────────────────────────
    metric_colors = {
        "euclidean": ACCENT,
        "manhattan": WARN,
        "cosine":    POS,
    }

    fig = plt.figure(figsize=(24, 12), facecolor=BG)
    fig.suptitle("Curse of Dimensionality Diagnostics — All Distance Metrics",
                 fontsize=15, fontweight="bold")
    axes = fig.subplot_mosaic([["ratio_dist", "ratio_dim",  "pairwise" ],
                                ["ratio_dist", "drop_table", "hypercube"]])
    for ax in axes.values():
        ax.set_facecolor(BG)

    # Plot 1: Concentration ratio distributions per metric (full space)
    ax = axes["ratio_dist"]
    for metric in DISTANCE_METRICS:
        nbrs     = NearestNeighbors(n_neighbors=min(50, sample_size - 1),
                                     metric=metric, n_jobs=-1).fit(X_sample)
        dists, _ = nbrs.kneighbors(X_sample)
        r_m      = (dists[:, -1] - dists[:, 1]) / (dists[:, 1] + 1e-10)
        ax.hist(r_m, bins=40, alpha=0.55, color=metric_colors[metric],
                edgecolor="white", label=f"{metric}  (mean={r_m.mean():.3f})")
    ax.set_title("1. Concentration Ratio Distribution\n(full feature space, all metrics)")
    ax.set_xlabel("(max_dist − min_dist) / min_dist\nhigher = more separable  ·  near 0 = curse")
    ax.set_ylabel("# Patients (sample)")
    ax.legend(fontsize=8)
    _n_label(ax, sample_size)

    # Plot 2: Ratio vs dimensions per metric
    ax = axes["ratio_dim"]
    for metric in DISTANCE_METRICS:
        ax.plot(dim_range, dim_ratios[metric], color=metric_colors[metric],
                lw=2, marker="o", ms=4, label=metric)
    ax.axvline(n_features, color="black", lw=1.2, ls="--",
               label=f"Full space ({n_features} dims)")
    ax.set_ylim(0, np.percentile([v for vals in dim_ratios.values()
                                   for v in vals], 90) * 1.3)
    ax.set_title("2. Concentration Ratio vs Dimensions\n(see drop table below for largest drops)")
    ax.set_xlabel("Number of Dimensions (PCA)")
    ax.set_ylabel("Mean Concentration Ratio")
    ax.legend(fontsize=8)

    # Drop table — top 3 drops per metric as a text table in the axes
    ax = axes["drop_table"]
    ax.axis("off")
    top_drops = []
    for metric in DISTANCE_METRICS:
        top3 = drop_df[drop_df["metric"] == metric] \
                 .sort_values("abs_drop", ascending=False).head(3)
        for rank, (_, row) in enumerate(top3.iterrows(), 1):
            top_drops.append([
                metric,
                f"{int(row['from_dim'])}→{int(row['to_dim'])}",
                f"{row['abs_drop']:.4f}",
                f"{row['pct_drop']:.1f}%",
                f"{row['ratio_at_to']:.4f}",
            ])
    col_labels = ["Metric", "Dims", "Abs Drop", "% Drop", "Ratio After"]
    tbl = ax.table(cellText=top_drops, colLabels=col_labels,
                   loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1, 1.6)
    # Color header
    for j in range(len(col_labels)):
        tbl[0, j].set_facecolor(ACCENT)
        tbl[0, j].set_text_props(color="white", fontweight="bold")
    # Stripe rows by metric
    row_colors = {m: c for m, c in [
        ("euclidean", "#dbeafe"), ("manhattan", "#fde8d8"), ("cosine", "#dcfce7")]}
    for i, row in enumerate(top_drops, 1):
        for j in range(len(col_labels)):
            tbl[i, j].set_facecolor(row_colors.get(row[0], "white"))
    ax.set_title("Top 3 Dimension Steps by Concentration Drop\n(per metric)",
                 fontsize=10, fontweight="bold", pad=12)

    # Plot 3: Pairwise distance distributions — euclidean only across dims
    ax       = axes["pairwise"]
    colors_p = plt.cm.Blues(np.linspace(0.3, 0.95, len(dim_subsets)))
    for d, color in zip(dim_subsets, colors_p):
        pdists, cv = pw_cvs["euclidean"][d]
        ax.hist(pdists, bins=40, alpha=0.6, color=color,
                edgecolor="white", label=f"d={d}  CV={cv:.2f}")
    ax.set_title("3. Pairwise Distance Distribution (euclidean)\n"
                 "Narrowing = distances concentrating = curse")
    ax.set_xlabel("Pairwise Distance")
    ax.set_ylabel("# Patient Pairs (sample)")
    ax.legend(fontsize=8)

    # Hypercube ℓ across dimensions
    ax = axes["hypercube"]
    ax.plot(range(1, n_features + 1), ell_values, color=ACCENT, lw=2)
    ax.axhline(1.0, color=NEG,   lw=1.2, ls="--", label="ℓ=1.0 (entire space)")
    ax.axhline(0.5, color=WARN,  lw=1.2, ls=":",  label="ℓ=0.5 (half the space)")
    ax.axvline(n_features, color="black", lw=1.2, ls="--",
               label=f"d={n_features}  ℓ={ell_full:.3f}")
    ax.fill_between(range(1, n_features + 1), ell_values, alpha=0.15, color=ACCENT)
    ax.set_title(f"2b. Hypercube Edge Length ℓ vs Dimensions\n"
                 f"At d={n_features}: ℓ={ell_full:.3f} — KNN searches "
                 f"{ell_full*100:.1f}% of feature range")
    ax.set_xlabel("Number of Dimensions")
    ax.set_ylabel("ℓ  (fraction of feature range searched)")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8)

    plt.tight_layout()
    _save(fig, "1_curse_of_dimensionality")

    # Save CSVs
    ratio_rows = []
    for metric in DISTANCE_METRICS:
        for d, r in zip(dim_range, dim_ratios[metric]):
            ratio_rows.append({"metric": metric, "n_dimensions": d, "concentration_ratio": r})
    pd.DataFrame(ratio_rows).to_csv(
        f"{OUTPUT_DIR}/curse_concentration_by_metric.csv", index=False)
    pd.DataFrame({"n_dimensions": list(range(1, n_features + 1)),
                  "hypercube_edge_length": ell_values}) \
        .to_csv(f"{OUTPUT_DIR}/curse_hypercube.csv", index=False)
    drop_df.sort_values(["metric", "abs_drop"], ascending=[True, False]) \
        .to_csv(f"{OUTPUT_DIR}/curse_marginal_drops.csv", index=False)

    return mean_ratios, ell_full

# ─────────────────────────────────────────────────────────────────────────────
# 3. CORE KNN REGRESSION
# ─────────────────────────────────────────────────────────────────────────────
def compute_p_hat(knn_df, patient_summary, k, metric="euclidean", feature_cols=None):
    """
    KNN regression: p_hat_i = mean a1c_per_year of k nearest neighbors.
    Excludes the patient themselves.
    """
    X      = knn_df[feature_cols].values if feature_cols else knn_df.values
    labels = patient_summary["a1c_per_year"].values

    nn = NearestNeighbors(n_neighbors=k + 1, metric=metric, n_jobs=-1)
    nn.fit(X)
    _, indices = nn.kneighbors(X)

    neighbor_indices = indices[:, 1:]   # exclude self
    p_hat = np.array([labels[neighbor_indices[i]].mean() for i in range(len(X))])
    return p_hat


def compute_scores(patient_summary, p_hat):
    """
    gap = a1c_per_year - p_hat
      negative = under-tested vs peers
      positive = over-tested vs peers
    flag_under: bottom FLAG_PERCENTILE% of gap
    flag_over:  top    FLAG_PERCENTILE% of gap
    """
    df = patient_summary.copy()
    df["p_hat"] = p_hat
    df["gap"]   = df["a1c_per_year"] - df["p_hat"]

    under_thresh = np.percentile(df["gap"], FLAG_PERCENTILE)
    over_thresh  = np.percentile(df["gap"], 100 - FLAG_PERCENTILE)

    df["flag_under"] = (df["gap"] <= under_thresh).astype(int)
    df["flag_over"]  = (df["gap"] >= over_thresh).astype(int)

    print(f"  Mean p_hat:                    {p_hat.mean():.3f}")
    print(f"  Mean gap:                      {df['gap'].mean():.3f}")
    print(f"  Under-tested threshold (gap):  {under_thresh:.3f}  "
          f"→ {df['flag_under'].sum():,} patients flagged")
    print(f"  Over-tested threshold  (gap):  {over_thresh:.3f}  "
          f"→ {df['flag_over'].sum():,} patients flagged")
    return df, under_thresh, over_thresh


# ─────────────────────────────────────────────────────────────────────────────
# 4. FLAGGING PATIENTS
# ─────────────────────────────────────────────────────────────────────────────
def flag_patients(df, under_thresh, over_thresh):
    base_cols = ["person_id", "gap", "p_hat", "a1c_per_year",
                 "age_at_first_adult_visit", "visit_span_years",
                 "total_visits_per_active_year", "charlson_score"]
    export_cols = [c for c in base_cols if c in df.columns]

    # ── Under-tested ──
    under = (
        df[df["flag_under"] == 1]
        .sort_values("gap")           # most under-tested first
        [export_cols]
    )
    under.to_csv(f"{OUTPUT_DIR}/flagged_under_tested.csv", index=False)

    # ── Over-tested ──
    over = (
        df[df["flag_over"] == 1]
        .sort_values("gap", ascending=False)   # most over-tested first
        [export_cols]
    )
    over.to_csv(f"{OUTPUT_DIR}/flagged_over_tested.csv", index=False)

    print(f"\n  Under-tested (bottom {FLAG_PERCENTILE}% gap, threshold={under_thresh:.3f}):")
    print(f"    {len(under):,} patients flagged  ·  mean gap {under['gap'].mean():.3f}"
          f"  ·  mean a1c_per_year {under['a1c_per_year'].mean():.3f}")
    print(f"    Zero-A1c among flagged: {(under['a1c_per_year'] == 0).sum():,} "
          f"({(under['a1c_per_year'] == 0).mean():.1%})")

    print(f"\n  Over-tested (top {FLAG_PERCENTILE}% gap, threshold={over_thresh:.3f}):")
    print(f"    {len(over):,} patients flagged  ·  mean gap {over['gap'].mean():.3f}"
          f"  ·  mean a1c_per_year {over['a1c_per_year'].mean():.3f}")

    print(f"\n  Saved: flagged_under_tested.csv  |  flagged_over_tested.csv")
    return under, over


# ─────────────────────────────────────────────────────────────────────────────
# 5. GAP DISTRIBUTION PLOT
# ─────────────────────────────────────────────────────────────────────────────
def plot_gap_distribution(df, under_thresh, over_thresh):
    gap  = df["gap"].dropna()
    xmin = np.percentile(gap, 1)
    xmax = np.percentile(gap, 99)

    fig, axes = plt.subplots(1, 2, figsize=(16, 5), facecolor=BG)
    fig.suptitle("A1c Rate — Observed vs Peer-Expected Gap", fontsize=14, fontweight="bold")

    # ── Full gap distribution with flagging thresholds ──
    ax = axes[0]
    ax.hist(gap, bins=60, color=ACCENT, edgecolor="white")
    ax.axvline(0,            color="black", lw=1.5, ls="-",  label="Gap = 0 (matches peers)")
    ax.axvline(under_thresh, color=NEG,     lw=2,   ls="--",
               label=f"Under-tested threshold ({under_thresh:.3f})")
    ax.axvline(over_thresh,  color=POS,     lw=2,   ls="--",
               label=f"Over-tested threshold ({over_thresh:.3f})")
    ax.axvspan(xmin, under_thresh, alpha=0.08, color=NEG)
    ax.axvspan(over_thresh, xmax,  alpha=0.08, color=POS)
    ax.set_xlim(xmin, xmax)
    ax.set_title(f"Gap Distribution — All Patients\n"
                 f"Bottom {FLAG_PERCENTILE}% flagged under-tested  ·  "
                 f"Top {FLAG_PERCENTILE}% flagged over-tested  ·  "
                 f"x-axis clipped at 1st–99th pct ({xmin:.2f} to {xmax:.2f})")
    ax.set_xlabel("Gap  (a1c_per_year − p_hat)")
    ax.set_ylabel("# Patients")
    ax.legend(fontsize=8)
    _n_label(ax, len(gap))

    # ── Gap by A1c = 0 vs A1c > 0 ──
    ax      = axes[1]
    zero    = df[df["a1c_per_year"] == 0]["gap"]
    nonzero = df[df["a1c_per_year"] > 0]["gap"]
    ax.hist(nonzero, bins=60, color=ACCENT, edgecolor="white", alpha=0.7, label=f"A1c > 0  (n={len(nonzero):,})")
    ax.hist(zero,    bins=60, color=NEG,    edgecolor="white", alpha=0.7, label=f"A1c = 0  (n={len(zero):,})")
    ax.axvline(0, color="black", lw=1.5, ls="--")
    ax.set_xlim(xmin, xmax)
    ax.set_title(f"Gap Distribution — A1c = 0 vs A1c > 0\n"
                 f"x-axis clipped at 1st–99th pct ({xmin:.2f} to {xmax:.2f})")
    ax.set_xlabel("Gap  (a1c_per_year − p_hat)")
    ax.set_ylabel("# Patients")
    ax.legend()
    _n_label(ax, len(gap))

    plt.tight_layout()
    _save(fig, "2_gap_distribution")


# ─────────────────────────────────────────────────────────────────────────────
# 6. GROUP-LEVEL GAP ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────
def group_gap_analysis(df, group_col, label):
    result = (
        df.groupby(group_col, observed=True)
        .agg(
            n_patients          = (group_col, "count"),
            observed_a1c_rate   = ("a1c_per_year", "mean"),
            expected_a1c_rate   = ("p_hat", "mean"),
            pct_untested        = ("a1c_per_year", lambda x: (x == 0).mean()),
            mean_gap            = ("gap", "mean"),
            pct_under_tested    = ("flag_under", "mean"),
            pct_over_tested     = ("flag_over", "mean"),
        )
        .reset_index()
    )
    result["gap"] = result["observed_a1c_rate"] - result["expected_a1c_rate"]
    result = result.sort_values("gap")
    result.to_csv(f"{OUTPUT_DIR}/gap_{group_col}.csv", index=False)
    print(f"\n  Gap by {label}:")
    print(result[["race" if group_col == "race" else group_col,
                  "n_patients", "observed_a1c_rate", "expected_a1c_rate", "gap"]]
          .to_string(index=False))
    return result


def plot_group_gaps(result, group_col, label):
    result = result.sort_values("gap")
    fig, axes = plt.subplots(1, 2, figsize=(18, max(5, len(result) * 0.5 + 2)), facecolor=BG)
    fig.suptitle(f"A1c Documentation Gap by {label}", fontsize=14, fontweight="bold")

    # ── Gap bars ──
    ax     = axes[0]
    colors = [NEG if g < 0 else POS for g in result["gap"]]
    bars   = ax.barh(result[group_col].astype(str), result["gap"],
                     color=colors, edgecolor="white", height=0.65)
    ax.axvline(0, color="black", lw=1)
    for bar, (_, row) in zip(bars, result.iterrows()):
        w = bar.get_width()
        n = int(row["n_patients"])
        ax.text(w + (0.002 if w >= 0 else -0.002),
                bar.get_y() + bar.get_height() / 2,
                f"{w:+.3f}  (n={n:,})", va="center",
                ha="left" if w >= 0 else "right", fontsize=8)
    ax.set_title("Gap = Observed − Expected A1c Rate\n(red = under-tested relative to peers)")
    ax.set_xlabel("Gap (A1c tests / active year)")
    ax.set_xlim(result["gap"].min() * 1.4, result["gap"].max() * 1.4)

    # ── Observed vs Expected side-by-side ──
    ax    = axes[1]
    y_pos = np.arange(len(result))
    ax.barh(y_pos - 0.2, result["observed_a1c_rate"], height=0.35,
            color=ACCENT, edgecolor="white", label="Observed")
    ax.barh(y_pos + 0.2, result["expected_a1c_rate"], height=0.35,
            color=WARN,   edgecolor="white", label="Expected (peer)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(result[group_col].astype(str), fontsize=9)
    ax.set_title("Observed vs Peer-Expected A1c Rate")
    ax.set_xlabel("Mean A1c Tests / Active Year")
    ax.legend()

    plt.tight_layout()
    _save(fig, f"3_gap_{group_col}")


def run_group_analyses(df, knn_df):
    print("\n" + "=" * 60)
    print("Group-Level Gap Analysis...")
    df = df.copy()

    # Reconstruct categorical columns from knn_df one-hot columns
    df["race"]   = _onehot_to_series(knn_df, RACE_COLS,   prefix_parts=3).values
    df["gender"] = _onehot_to_series(knn_df, GENDER_COLS, prefix_parts=3).values

    # Age bands
    df["age_band"] = pd.cut(
        df["age_at_first_adult_visit"],
        bins=[0, 30, 45, 60, 75, 120],
        labels=["<30", "30–44", "45–59", "60–74", "75+"]
    )

    # Visit utilization quartiles
    df["visit_band"] = pd.qcut(
        df["total_visits_per_active_year"], q=4,
        labels=["Q1 (Low)", "Q2", "Q3", "Q4 (High)"],
        duplicates="drop"
    )

    # Charlson severity bands
    df["charlson_band"] = pd.cut(
        df["charlson_score"],
        bins=[-1, 0, 2, 4, 100],
        labels=["0 (None)", "1–2 (Mild)", "3–4 (Moderate)", "5+ (Severe)"]
    )

    for col, lbl in [
        ("race",          "Race"),
        ("gender",        "Gender"),
        ("age_band",      "Age Band"),
        ("visit_band",    "Visit Utilization"),
        ("charlson_band", "Charlson Severity"),
    ]:
        result = group_gap_analysis(df, col, lbl)
        plot_group_gaps(result, col, lbl)


# ─────────────────────────────────────────────────────────────────────────────
# 7. PCA VISUALIZATIONS
# ─────────────────────────────────────────────────────────────────────────────
def plot_pca_visualizations(knn_df, df, feature_cols):
    print("\n" + "=" * 60)
    print("PCA Visualizations...")

    pca    = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(knn_df[feature_cols].values)
    var1, var2 = pca.explained_variance_ratio_ * 100
    xlabel = f"PC1 ({var1:.1f}% variance)"
    ylabel = f"PC2 ({var2:.1f}% variance)"

    df = df.copy()
    df["pc1"]  = coords[:, 0]
    df["pc2"]  = coords[:, 1]
    df["race"] = _onehot_to_series(knn_df, RACE_COLS, prefix_parts=3).values
    df["age_band"] = pd.cut(
        df["age_at_first_adult_visit"],
        bins=[0, 30, 45, 60, 75, 120],
        labels=["<30", "30–44", "45–59", "60–74", "75+"]
    )

    fig, axes = plt.subplots(2, 2, figsize=(18, 14), facecolor=BG)
    fig.suptitle("PCA Projection of KNN Similarity Space", fontsize=16, fontweight="bold")

    # ── Plot 1: A1c rate (continuous) ──
    ax = axes[0, 0]
    p99 = df["a1c_per_year"].quantile(0.99)
    sc  = ax.scatter(df["pc1"], df["pc2"],
                     c=df["a1c_per_year"].clip(upper=p99),
                     cmap="YlOrRd", s=2, alpha=0.4, vmin=0)
    plt.colorbar(sc, ax=ax, label="A1c Tests / Active Year")
    ax.set_title("A1c Rate")
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    _n_label(ax, len(df))

    # ── Plot 2: Race ──
    ax     = axes[0, 1]
    races  = df["race"].unique()
    pal    = sns.color_palette("tab10", len(races))
    for race, color in zip(races, pal):
        mask = df["race"] == race
        ax.scatter(df.loc[mask, "pc1"], df.loc[mask, "pc2"],
                   s=2, alpha=0.35, color=color, label=race)
    ax.set_title("By Race")
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.legend(markerscale=4, fontsize=7, loc="best",
              framealpha=0.8).get_frame().set_linewidth(0.5)
    _n_label(ax, len(df))

    # ── Plot 3: Age band ──
    ax        = axes[1, 0]
    age_bands = ["<30", "30–44", "45–59", "60–74", "75+"]
    pal       = sns.color_palette("coolwarm", len(age_bands))
    for band, color in zip(age_bands, pal):
        mask = df["age_band"] == band
        ax.scatter(df.loc[mask, "pc1"], df.loc[mask, "pc2"],
                   s=2, alpha=0.35, color=color, label=band)
    ax.set_title("By Age Band")
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.legend(markerscale=4, title="Age Band", framealpha=0.8)
    _n_label(ax, len(df))

    # ── Plot 4: Gap (under/over tested) ──
    ax  = axes[1, 1]
    p1  = np.percentile(df["gap"], 1)
    p99 = np.percentile(df["gap"], 99)
    sc  = ax.scatter(df["pc1"], df["pc2"],
                     c=df["gap"].clip(p1, p99), cmap="RdYlGn",
                     s=2, alpha=0.4, vmin=p1, vmax=p99)
    plt.colorbar(sc, ax=ax, label="Gap (Observed − Expected)")
    ax.set_title("Gap in KNN Space\n(green = over-tested, red = under-tested)")
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    _n_label(ax, len(df))

    plt.tight_layout()
    _save(fig, "4_pca_similarity_space")
    print("  Saved: 4_pca_similarity_space.png")


# ─────────────────────────────────────────────────────────────────────────────
# 8. K ROBUSTNESS CHECK
# ─────────────────────────────────────────────────────────────────────────────
def robustness_k(knn_df, patient_summary, feature_cols):
    print("\n" + "=" * 60)
    print("Robustness Check — k values...")

    p_hats = {}
    gaps   = {}

    for k in K_VALUES:
        print(f"  Fitting k={k}...")
        ph       = compute_p_hat(knn_df, patient_summary, k,
                                  metric="euclidean", feature_cols=feature_cols)
        df_k, _, _ = compute_scores(patient_summary, ph)
        p_hats[f"k={k}"] = ph
        gaps[f"k={k}"]   = df_k["gap"].values

    # ── p_hat correlation across k ──
    corr_df = pd.DataFrame(p_hats).corr().round(4)
    print(f"\n  p_hat correlation across k (want > 0.95):")
    print(corr_df.to_string())
    corr_df.to_csv(f"{OUTPUT_DIR}/robustness_k_correlations.csv")

    all_gaps = np.concatenate(list(gaps.values()))
    xmin     = np.percentile(all_gaps, 1)
    xmax     = np.percentile(all_gaps, 99)
    xmin_u   = np.percentile(all_gaps, FLAG_PERCENTILE)   # right edge of under tail

    fig, axes = plt.subplots(1, 2, figsize=(16, 5), facecolor=BG)
    fig.suptitle("Robustness Check — k Values", fontsize=14, fontweight="bold")

    # Under-tested gap tail across k
    ax = axes[0]
    for label, g in gaps.items():
        under_t = np.percentile(g, FLAG_PERCENTILE)
        ax.hist(g[g <= under_t], bins=40, alpha=0.55, label=label, edgecolor="white")
    ax.set_xlim(xmin, xmin_u)
    ax.set_title(f"Under-tested Gap Tail Across k\n(bottom {FLAG_PERCENTILE}% per k  ·  x: {xmin:.2f} to {xmin_u:.2f})")
    ax.set_xlabel("Gap (Observed − Expected)")
    ax.set_ylabel("# Patients")
    ax.legend()

    # Full gap distribution across k
    ax = axes[1]
    for label, g in gaps.items():
        ax.hist(g, bins=60, alpha=0.5, label=label, edgecolor="white")
    ax.axvline(0, color="black", lw=1, ls="--")
    ax.set_xlim(xmin, xmax)
    ax.set_title(f"Full Gap Distribution Across k\n(x-axis clipped at 1st–99th pct  ·  {xmin:.2f} to {xmax:.2f})")
    ax.set_xlabel("Gap (Observed − Expected)")
    ax.set_ylabel("# Patients")
    ax.legend()

    plt.tight_layout()
    _save(fig, "5_robustness_k")
    print("  Saved: 5_robustness_k.png")


# ─────────────────────────────────────────────────────────────────────────────
# 9. DISTANCE METRIC ROBUSTNESS
# ─────────────────────────────────────────────────────────────────────────────
def robustness_distance_metrics(knn_df, patient_summary, feature_cols):
    print("\n" + "=" * 60)
    print("Robustness Check — Distance Metrics...")

    p_hats = {}
    gaps   = {}

    for metric in DISTANCE_METRICS:
        print(f"  Fitting metric={metric}...")
        ph         = compute_p_hat(knn_df, patient_summary, PRIMARY_K,
                                    metric=metric, feature_cols=feature_cols)
        df_m, _, _ = compute_scores(patient_summary, ph)
        p_hats[metric] = ph
        gaps[metric]   = df_m["gap"].values

    # ── Correlation of p_hat across metrics ──
    corr_df = pd.DataFrame(p_hats).corr().round(4)
    print(f"\n  p_hat correlation across metrics (want > 0.95):")
    print(corr_df.to_string())
    corr_df.to_csv(f"{OUTPUT_DIR}/robustness_metric_correlations.csv")

    # ── Group-level gap stability across metrics ──
    race      = _onehot_to_series(patient_summary, RACE_COLS, prefix_parts=3)
    race_gaps = {}
    for metric in DISTANCE_METRICS:
        df_m          = patient_summary.copy()
        df_m["p_hat"] = p_hats[metric]
        df_m["gap"]   = df_m["a1c_per_year"] - df_m["p_hat"]
        df_m["race"]  = race.values
        race_gaps[metric] = df_m.groupby("race")["gap"].mean()

    all_gaps = np.concatenate(list(gaps.values()))
    xmin     = np.percentile(all_gaps, 1)
    xmax     = np.percentile(all_gaps, 99)
    xmin_u   = np.percentile(all_gaps, FLAG_PERCENTILE)
    xmax_o   = np.percentile(all_gaps, 100 - FLAG_PERCENTILE)

    fig, axes = plt.subplots(1, 3, figsize=(20, 5), facecolor=BG)
    fig.suptitle(f"Robustness Check — Distance Metrics (k={PRIMARY_K})",
                 fontsize=14, fontweight="bold")

    # Under-tested gap tail by metric
    ax = axes[0]
    for metric, g in gaps.items():
        under_t = np.percentile(g, FLAG_PERCENTILE)
        ax.hist(g[g <= under_t], bins=40, alpha=0.55, label=metric, edgecolor="white")
    ax.set_xlim(xmin, xmin_u)
    ax.set_title(f"Under-tested Gap Tail by Metric\n(bottom {FLAG_PERCENTILE}%  ·  x: {xmin:.2f} to {xmin_u:.2f})")
    ax.set_xlabel("Gap (Observed − Expected)")
    ax.set_ylabel("# Patients")
    ax.legend()

    # Over-tested gap tail by metric
    ax = axes[1]
    for metric, g in gaps.items():
        over_t = np.percentile(g, 100 - FLAG_PERCENTILE)
        ax.hist(g[g >= over_t], bins=40, alpha=0.55, label=metric, edgecolor="white")
    ax.set_xlim(xmax_o, xmax)
    ax.set_title(f"Over-tested Gap Tail by Metric\n(top {FLAG_PERCENTILE}%  ·  x: {xmax_o:.2f} to {xmax:.2f})")
    ax.set_xlabel("Gap (Observed − Expected)")
    ax.set_ylabel("# Patients")
    ax.legend()

    # Race-level gap stability across metrics
    ax  = axes[2]
    rg  = pd.DataFrame(race_gaps).sort_values(DISTANCE_METRICS[0])
    x   = np.arange(len(rg))
    w   = 0.25
    for i, (metric, color) in enumerate(zip(DISTANCE_METRICS, [ACCENT, WARN, POS])):
        ax.barh(x + i * w, rg[metric], height=w,
                color=color, edgecolor="white", label=metric, alpha=0.85)
    ax.set_yticks(x + w)
    ax.set_yticklabels(rg.index, fontsize=8)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_title("Race Gap by Distance Metric\n(consistent ranking = stable findings)")
    ax.set_xlabel("Mean Gap")
    ax.legend()

    plt.tight_layout()
    _save(fig, "6_robustness_metrics")
    print("  Saved: 6_robustness_metrics.png")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    knn_df, patient_summary, feature_cols = load_data()

    # 1. Curse of dimensionality
    mean_ratios, ell = check_curse_of_dimensionality(knn_df, feature_cols)
    if all(r < 0.5 for r in mean_ratios.values()):
        print("  ⚠  Low concentration ratio across all metrics — consider PCA before KNN")
    if ell > 0.8:
        print(f"  ⚠  Hypercube ℓ={ell:.3f} — KNN neighbors span most of feature space")

    # 2. Core analysis at primary k
    print("\n" + "=" * 60)
    print(f"Primary Analysis (k={PRIMARY_K}, metric=euclidean)...")
    p_hat              = compute_p_hat(knn_df, patient_summary, PRIMARY_K,
                                        metric="euclidean", feature_cols=feature_cols)
    df, under_t, over_t = compute_scores(patient_summary, p_hat)

    # 3. Flag under/over tested patients
    flag_patients(df, under_t, over_t)

    # 4. Gap distributions
    plot_gap_distribution(df, under_t, over_t)

    # 5. Group-level gap analysis
    run_group_analyses(df, knn_df)

    # 6. PCA visualizations
    plot_pca_visualizations(knn_df, df, feature_cols)

    # 7. Robustness — k values
    robustness_k(knn_df, patient_summary, feature_cols)

    # 8. Robustness — distance metrics
    robustness_distance_metrics(knn_df, patient_summary, feature_cols)

    # 9. Save full results
    df.to_csv(f"{OUTPUT_DIR}/full_results.csv", index=False)
    print(f"\n{'=' * 60}")
    print(f"✓ All outputs saved to '{OUTPUT_DIR}/'")
    print(f"  full_results.csv          — one row per patient with gap + flags")
    print(f"  flagged_under_tested.csv  — bottom {FLAG_PERCENTILE}% gap patients")
    print(f"  flagged_over_tested.csv   — top {FLAG_PERCENTILE}% gap patients")
    print(f"  gap_*.csv                 — group-level gap summaries")
    print(f"  plots/                    — all figures")


if __name__ == "__main__":
    main()