"""
feature_diagnostics.py — Feature Quality Assessment
=====================================================
Pipeline position: STEP 4 of 8

Assesses the quality and suitability of the feature space before any
modelling begins. Identifies features that should be dropped or
transformed prior to running the KNN pipeline.

Diagnostics (in order):
  1. Near-zero variance    — binary flags with almost no positive cases
  2. Correlation matrix    — pairwise Pearson correlations, heatmap
  3. VIF                   — multicollinearity among continuous features
  4. Distribution check    — skewness and outliers for continuous features
  5. Feature summary       — combined report with drop recommendations

Inputs:
  interim/knn_df_unstandardized.csv

Outputs:
  Diagnostics Output/
    plots/
      1_correlation_heatmap.png
      2_vif.png
      3_distributions.png
      4_binary_prevalence.png
    feature_summary.csv       — per-feature diagnostics + recommendations
    vif_results.csv
    correlation_matrix.csv
  outputs/reports/feature_diagnostics_report.json
"""

import matplotlib
matplotlib.use("Agg")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import json
import os
import warnings
from statsmodels.stats.outliers_influence import variance_inflation_factor

warnings.filterwarnings("ignore")

# ── Config ────────────────────────────────────────────────────────────────────
UNSTD_PATH = "interim/knn_df_unstandardized.csv"
BASE_DIR   = "outputs/feature_diagnostics"
REPORT_DIR = "outputs/reports"

# ── Mode ──────────────────────────────────────────────────────────────────────
# "before" — assess full encoded feature space (all columns, no exclusions)
#            use this first to identify collinearity and near-zero variance
# "after"  — assess model feature space only (NON_FEATURE_COLS excluded)
#            use this to confirm clean feature space before geometry.py
# "both"   — run both modes sequentially
#
MODE = "both"
# ─────────────────────────────────────────────────────────────────────────────

# Thresholds
NZV_THRESHOLD  = 0.01   # binary features with positive rate < 1% flagged
CORR_THRESHOLD = 0.85   # Pearson |r| above this = high collinearity
VIF_CONCERN    = 5.0    # VIF above this = moderate concern
VIF_DROP       = 10.0   # VIF above this = strong drop recommendation

# Features to retain regardless of VIF — clinical importance overrides statistical flag.
# VIF flags multicollinearity, which inflates regression coefficients but is less
# damaging for KNN where no coefficients are estimated. Removing these features
# would lose more signal than the multicollinearity costs.
KEEP_DESPITE_VIF = {
    "outpatient_visits_per_active_year": (
        "Clinically essential — largest visit type; expected correlation with "
        "charlson_score and age. KNN distance not coefficient-based."
    ),
    "age_at_first_adult_visit": (
        "Clinically essential — strong confounder for all outcomes. "
        "Moderate VIF expected from correlation with comorbidity burden."
    ),
}
SKEW_THRESHOLD = 2.0    # |skewness| above this = consider transformation

# Columns always excluded regardless of mode — metadata and target only
METADATA_COLS = [
    "person_id", "birth_datetime", "ethnicity_concept_name",
    "death_date", "first_visit_date", "last_visit_date",
    "a1c_count", "a1c_per_year",
]

# Additional columns excluded in "after" mode — features removed from model
# Keep in sync with FEATURES_TO_EXCLUDE in knn_df_creation.py
MODEL_EXCLUSIONS = [
    # Race — excluded for unconfounded racial subgroup analysis
    # Low-prevalence groups also excluded (near-zero variance, n < 50)
    "race_concept_name_American Indian or Alaska Native",
    "race_concept_name_Asian",
    "race_concept_name_Native Hawaiian or Other Pacific Islander",
    "race_concept_name_Non-white",
    "race_concept_name_White",
    "race_concept_name_Black or African American",
    "race_concept_name_Other Race",
    "race_concept_name_Unknown",
    # Gender — excluded for unconfounded gender subgroup analysis
    # gender_concept_name_Unknown also excluded (near-zero variance, n=1)
    "gender_concept_name_FEMALE",
    "gender_concept_name_MALE",
    "gender_concept_name_Unknown",
    # Visit — total_visits is a linear combination of visit subtypes
    # VIF=156, r=0.949 with outpatient — redundant by construction
    "total_visits_per_active_year",
    "visit_count",
    # Diagnosis — near-zero variance (positive rate < 1%)
    "aids",
]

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

def _save(fig, name, diag_dir):
    path = f"{diag_dir}/plots/{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"  ✓  {path}")


# ─────────────────────────────────────────────────────────────────────────────
# 1. LOAD DATA + IDENTIFY FEATURE TYPES
# ─────────────────────────────────────────────────────────────────────────────
def load_and_classify(path, mode):
    print("=" * 60)
    print(f"Loading data and classifying features  (mode={mode})...")

    df = pd.read_csv(path)
    print(f"  Loaded: {df.shape[0]:,} rows × {df.shape[1]} columns")

    # Always drop metadata and target columns
    drop = [c for c in METADATA_COLS if c in df.columns]
    # In "after" mode also drop model exclusions
    if mode == "after":
        drop += [c for c in MODEL_EXCLUSIONS if c in df.columns]

    df = df.drop(columns=drop)
    print(f"  Dropped {len(drop)} columns "
          f"({'metadata + model exclusions' if mode == 'after' else 'metadata only'})")

    binary_cols     = [c for c in df.columns
                       if pd.api.types.is_numeric_dtype(df[c])
                       and df[c].dropna().isin([0, 1]).all()]
    non_numeric     = [c for c in df.columns
                       if not pd.api.types.is_numeric_dtype(df[c])]
    continuous_cols = [c for c in df.columns
                       if c not in binary_cols and c not in non_numeric]

    if non_numeric:
        print(f"  Skipped {len(non_numeric)} non-numeric columns: {non_numeric}")

    print(f"\n  Continuous features : {len(continuous_cols)}")
    for c in continuous_cols:
        print(f"    {c}")
    print(f"\n  Binary features     : {len(binary_cols)}")
    for c in binary_cols:
        pos_rate = df[c].mean()
        print(f"    {c:60s}  pos_rate={pos_rate:.3f}")

    return df, continuous_cols, binary_cols


# ─────────────────────────────────────────────────────────────────────────────
# 2. NEAR-ZERO VARIANCE (binary features)
# ─────────────────────────────────────────────────────────────────────────────
def check_nzv(diag_dir, df, binary_cols):
    print("\n" + "=" * 60)
    print(f"Diagnostic 1 — Near-Zero Variance  (threshold: pos_rate < {NZV_THRESHOLD:.0%})...")

    rows = []
    for c in binary_cols:
        pos_rate = float(df[c].mean())
        flag     = pos_rate < NZV_THRESHOLD
        rows.append({"feature": c, "pos_rate": round(pos_rate, 4), "nzv_flag": flag})
        if flag:
            print(f"  ⚠  {c:60s}  pos_rate={pos_rate:.4f}  → consider dropping")

    nzv_df      = pd.DataFrame(rows).sort_values("pos_rate")
    flagged     = nzv_df[nzv_df["nzv_flag"]]
    not_flagged = nzv_df[~nzv_df["nzv_flag"]]

    print(f"\n  Flagged  : {len(flagged)} / {len(binary_cols)} binary features")
    print(f"  OK       : {len(not_flagged)} binary features above threshold")

    # Plot
    fig, ax = plt.subplots(figsize=(10, max(4, len(binary_cols) * 0.3)), facecolor=BG)
    fig.suptitle("Binary Feature Prevalence (Positive Rate)\n"
                 f"red = below {NZV_THRESHOLD:.0%} threshold — consider dropping",
                 fontsize=12, fontweight="bold")

    colors = [NEG if r < NZV_THRESHOLD else ACCENT for r in nzv_df["pos_rate"]]
    ax.barh(nzv_df["feature"], nzv_df["pos_rate"], color=colors, edgecolor="white", alpha=0.85)
    ax.axvline(NZV_THRESHOLD, color=NEG, lw=1.5, ls="--",
               label=f"Threshold ({NZV_THRESHOLD:.0%})")
    ax.set_xlabel("Positive Rate")
    ax.legend(fontsize=9)
    plt.tight_layout()
    _save(fig, "4_binary_prevalence", diag_dir)

    return nzv_df


# ─────────────────────────────────────────────────────────────────────────────
# 3. CORRELATION MATRIX
# ─────────────────────────────────────────────────────────────────────────────
def check_correlations(diag_dir, df, continuous_cols):
    print("\n" + "=" * 60)
    print(f"Diagnostic 2 — Correlation Matrix  (threshold: |r| > {CORR_THRESHOLD})...")

    corr = df[continuous_cols].corr(method="pearson")
    corr.to_csv(f"{diag_dir}/correlation_matrix.csv")

    # Find high-correlation pairs
    high_pairs = []
    for i, c1 in enumerate(continuous_cols):
        for j, c2 in enumerate(continuous_cols):
            if j <= i: continue
            r = corr.loc[c1, c2]
            if abs(r) >= CORR_THRESHOLD:
                high_pairs.append((c1, c2, round(r, 4)))
                print(f"  ⚠  |r|={abs(r):.3f}  {c1}  ↔  {c2}")

    if not high_pairs:
        print(f"  No pairs above threshold ({CORR_THRESHOLD})")

    # Heatmap
    n = len(continuous_cols)
    fig, ax = plt.subplots(figsize=(max(8, n * 0.8), max(6, n * 0.7)), facecolor=BG)
    fig.suptitle("Pearson Correlation Matrix — Continuous Features",
                 fontsize=12, fontweight="bold")

    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(continuous_cols, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(continuous_cols, fontsize=8)

    # Annotate cells
    for i in range(n):
        for j in range(n):
            val = corr.values[i, j]
            color = "white" if abs(val) > 0.6 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=7, color=color)

    plt.colorbar(im, ax=ax, fraction=0.03, pad=0.04)
    plt.tight_layout()
    _save(fig, "1_correlation_heatmap", diag_dir)

    return corr, high_pairs


# ─────────────────────────────────────────────────────────────────────────────
# 4. VIF
# ─────────────────────────────────────────────────────────────────────────────
def check_vif(diag_dir, df, continuous_cols):
    print("\n" + "=" * 60)
    print(f"Diagnostic 3 — Variance Inflation Factor  "
          f"(concern: >{VIF_CONCERN}  drop: >{VIF_DROP})...")

    X = df[continuous_cols].dropna()
    rows = []
    for i, col in enumerate(continuous_cols):
        try:
            vif = variance_inflation_factor(X.values, i)
        except Exception:
            vif = np.nan
        flag = "DROP" if vif > VIF_DROP else ("CONCERN" if vif > VIF_CONCERN else "OK")
        rows.append({"feature": col, "vif": round(float(vif), 2), "flag": flag})
        marker = "⚠ " if flag != "OK" else "  "
        override = " [KEPT — clinical override]" if col in KEEP_DESPITE_VIF and flag in ("DROP", "CONCERN") else ""
        print(f"  {marker} VIF={vif:7.2f}  [{flag:7s}]  {col}{override}")

    vif_df = pd.DataFrame(rows).sort_values("vif", ascending=False)
    vif_df.to_csv(f"{diag_dir}/vif_results.csv", index=False)

    # Plot
    fig, ax = plt.subplots(figsize=(10, max(4, len(continuous_cols) * 0.5)), facecolor=BG)
    fig.suptitle("Variance Inflation Factor — Continuous Features\n"
                 f"concern > {VIF_CONCERN}  ·  drop > {VIF_DROP}",
                 fontsize=12, fontweight="bold")

    colors = [NEG if v > VIF_DROP else (WARN if v > VIF_CONCERN else ACCENT)
              for v in vif_df["vif"]]
    ax.barh(vif_df["feature"], vif_df["vif"], color=colors, edgecolor="white", alpha=0.85)
    ax.axvline(VIF_CONCERN, color=WARN, lw=1.5, ls=":", label=f"Concern (>{VIF_CONCERN})")
    ax.axvline(VIF_DROP,    color=NEG,  lw=1.5, ls="--", label=f"Drop (>{VIF_DROP})")
    ax.set_xlabel("VIF")
    ax.legend(fontsize=9)
    plt.tight_layout()
    _save(fig, "2_vif", diag_dir)

    return vif_df


# ─────────────────────────────────────────────────────────────────────────────
# 5. DISTRIBUTION CHECK (continuous features)
# ─────────────────────────────────────────────────────────────────────────────
def check_distributions(diag_dir, df, continuous_cols):
    print("\n" + "=" * 60)
    print(f"Diagnostic 4 — Distributions  (skew threshold: |skew| > {SKEW_THRESHOLD})...")

    rows = []
    for c in continuous_cols:
        s    = df[c].dropna()
        skew = float(s.skew())
        flag = abs(skew) > SKEW_THRESHOLD
        rows.append({
            "feature": c,
            "mean":    round(float(s.mean()), 4),
            "median":  round(float(s.median()), 4),
            "std":     round(float(s.std()), 4),
            "min":     round(float(s.min()), 4),
            "max":     round(float(s.max()), 4),
            "skewness": round(skew, 4),
            "skew_flag": flag,
        })
        marker = "⚠ " if flag else "  "
        print(f"  {marker} skew={skew:+7.3f}  {'HIGH SKEW' if flag else '':9s}  {c}")

    dist_df = pd.DataFrame(rows)

    # Plot histograms
    n_cols = 3
    n_rows = int(np.ceil(len(continuous_cols) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols,
                              figsize=(n_cols * 5, n_rows * 3.5), facecolor=BG)
    fig.suptitle("Continuous Feature Distributions\n"
                 f"orange title = |skew| > {SKEW_THRESHOLD}",
                 fontsize=13, fontweight="bold")
    axes = axes.flatten()

    for i, c in enumerate(continuous_cols):
        ax   = axes[i]
        s    = df[c].dropna()
        skew = float(s.skew())
        flag = abs(skew) > SKEW_THRESHOLD

        ax.hist(s.clip(s.quantile(0.01), s.quantile(0.99)),
                bins=50, color=WARN if flag else ACCENT,
                edgecolor="white", alpha=0.85)
        ax.set_title(f"{c}\nskew={skew:+.2f}", fontsize=8,
                     color=WARN if flag else "black")
        ax.set_xlabel("")
        ax.set_ylabel("Count", fontsize=8)
        ax.tick_params(labelsize=7)

    # Hide unused axes
    for j in range(len(continuous_cols), len(axes)):
        axes[j].set_visible(False)

    plt.tight_layout()
    _save(fig, "3_distributions", diag_dir)

    return dist_df


# ─────────────────────────────────────────────────────────────────────────────
# VISIT RATE DIAGNOSTIC
# ─────────────────────────────────────────────────────────────────────────────
VISIT_RATE_COLS = [
    "inpatient_visits_per_active_year",
    "outpatient_visits_per_active_year",
    "er_visits_per_active_year",
]
VISIT_RATE_LABELS = {
    "inpatient_visits_per_active_year":  "Inpatient",
    "outpatient_visits_per_active_year": "Outpatient",
    "er_visits_per_active_year":         "ER",
}

def check_visit_rates(diag_dir, df):
    print("\n" + "=" * 60)
    print("Diagnostic — Visit Rate Features (inpatient / outpatient / ER)...")
    print("  Note: values are log1p-transformed (applied in knn_df_creation.py)")
    print("        original rates are in patient_summary.csv for interpretability")

    present = [c for c in VISIT_RATE_COLS if c in df.columns]
    if not present:
        print("  ⚠ No visit rate columns found — skipping")
        return

    rows = []
    for c in present:
        s = df[c].dropna()
        p99 = s.quantile(0.99)
        row = {
            "feature":       c,
            "n":             len(s),
            "n_zero":        int((s == 0).sum()),
            "pct_zero":      round(float((s == 0).mean()) * 100, 2),
            "mean":          round(float(s.mean()), 4),
            "median":        round(float(s.median()), 4),
            "std":           round(float(s.std()), 4),
            "min":           round(float(s.min()), 4),
            "p25":           round(float(s.quantile(0.25)), 4),
            "p75":           round(float(s.quantile(0.75)), 4),
            "p99":           round(float(p99), 4),
            "max":           round(float(s.max()), 4),
            "skewness":      round(float(s.skew()), 4),
            "n_outliers_p99": int((s > p99).sum()),
        }
        rows.append(row)
        print(f"\n  {VISIT_RATE_LABELS.get(c, c)}  ({c})")
        print(f"    n={row['n']:,}  zeros={row['n_zero']:,} ({row['pct_zero']:.1f}%)"
              f"  outliers >p99={row['n_outliers_p99']:,}")
        print(f"    mean={row['mean']:.3f}  median={row['median']:.3f}"
              f"  std={row['std']:.3f}  skew={row['skewness']:+.3f}")
        print(f"    min={row['min']:.3f}  p25={row['p25']:.3f}"
              f"  p75={row['p75']:.3f}  p99={row['p99']:.3f}  max={row['max']:.3f}")

    # Save CSV
    vr_df = pd.DataFrame(rows)
    vr_df.to_csv(f"{diag_dir}/visit_rate_summary.csv", index=False)

    # Plot — one histogram per visit type, clipped at p99
    fig, axes = plt.subplots(1, len(present), figsize=(6 * len(present), 4.5),
                             facecolor=BG)
    if len(present) == 1:
        axes = [axes]
    fig.suptitle("Visit Rate Distributions — log1p(visits per active year)\n"
                 "clipped at 99th percentile for readability",
                 fontsize=12, fontweight="bold")

    colors = [ACCENT, "#1a9850", WARN]
    for ax, c, color in zip(axes, present, colors):
        s    = df[c].dropna()
        p99  = s.quantile(0.99)
        clip = s.clip(upper=p99)
        ax.hist(clip, bins=50, color=color, edgecolor="white", alpha=0.85)
        ax.axvline(s.median(), color="black", lw=1.8, ls="--",
                   label=f"Median: {s.median():.2f}")
        ax.axvline(s.mean(),   color=WARN,    lw=1.5, ls=":",
                   label=f"Mean: {s.mean():.2f}")
        ax.set_title(f"{VISIT_RATE_LABELS.get(c, c)} Visits / Active Year",
                     fontsize=11, fontweight="bold")
        ax.set_xlabel("Visits per Active Year")
        ax.set_ylabel("# Patients")
        ax.legend(fontsize=8)
        ax.text(0.97, 0.95,
                f"n={len(s):,}\nzeros={int((s==0).sum()):,} ({(s==0).mean():.1%})\n"
                f"p99={p99:.2f}\nskew={s.skew():+.2f}",
                transform=ax.transAxes, ha="right", va="top", fontsize=8,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc"))

    plt.tight_layout()
    _save(fig, "0_visit_rates", diag_dir)
    print(f"\n  ✓ visit_rate_summary.csv  +  0_visit_rates.png")



def build_summary(diag_dir, nzv_df, vif_df, dist_df, high_pairs, continuous_cols, binary_cols):
    print("\n" + "=" * 60)
    print("Feature Summary and Recommendations...")

    rows = []

    # Continuous features
    for c in continuous_cols:
        vif_row  = vif_df[vif_df["feature"] == c]
        dist_row = dist_df[dist_df["feature"] == c]
        vif_val  = vif_row["vif"].iloc[0]  if len(vif_row)  > 0 else np.nan
        vif_flag = vif_row["flag"].iloc[0] if len(vif_row)  > 0 else "UNKNOWN"
        skew     = dist_row["skewness"].iloc[0] if len(dist_row) > 0 else np.nan
        skew_flg = bool(dist_row["skew_flag"].iloc[0]) if len(dist_row) > 0 else False
        high_corr_with = [f"{c2} (r={r})" if c == c1 else f"{c1} (r={r})"
                          for c1, c2, r in high_pairs if c in (c1, c2)]

        issues = []
        if vif_flag == "DROP":     issues.append(f"VIF={vif_val:.1f} (drop)")
        if vif_flag == "CONCERN":  issues.append(f"VIF={vif_val:.1f} (concern)")
        if high_corr_with:         issues.append(f"high corr with: {', '.join(high_corr_with)}")
        if skew_flg:               issues.append(f"skew={skew:.2f}")

        if c in KEEP_DESPITE_VIF:
            recommendation = f"KEEP — VIF overridden (clinical importance)"
            issues.append(f"VIF override: {KEEP_DESPITE_VIF[c]}")
        elif vif_flag == "DROP":
            recommendation = "DROP — multicollinearity"
        elif high_corr_with and vif_flag == "CONCERN":
            recommendation = "REVIEW — correlated + moderate VIF"
        elif high_corr_with:
            recommendation = "REVIEW — high correlation"
        elif skew_flg:
            recommendation = "CONSIDER LOG TRANSFORM"
        else:
            recommendation = "KEEP"

        rows.append({
            "feature":        c,
            "type":           "continuous",
            "vif":            round(float(vif_val), 2) if not np.isnan(vif_val) else None,
            "vif_flag":       vif_flag,
            "skewness":       round(float(skew), 4) if not np.isnan(skew) else None,
            "high_corr_with": "; ".join(high_corr_with) if high_corr_with else "",
            "issues":         "; ".join(issues) if issues else "",
            "recommendation": recommendation,
        })

    # Binary features
    for c in binary_cols:
        nzv_row  = nzv_df[nzv_df["feature"] == c]
        pos_rate = nzv_row["pos_rate"].iloc[0] if len(nzv_row) > 0 else np.nan
        nzv_flag = bool(nzv_row["nzv_flag"].iloc[0]) if len(nzv_row) > 0 else False

        recommendation = "DROP — near-zero variance" if nzv_flag else "KEEP"
        rows.append({
            "feature":        c,
            "type":           "binary",
            "vif":            None,
            "vif_flag":       "N/A",
            "skewness":       None,
            "high_corr_with": "",
            "issues":         f"pos_rate={pos_rate:.4f}" if nzv_flag else "",
            "recommendation": recommendation,
        })

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(f"{diag_dir}/feature_summary.csv", index=False)

    # Print summary table
    print(f"\n  {'Feature':55s}  {'Type':10s}  {'Recommendation'}")
    print(f"  {'-'*55}  {'-'*10}  {'-'*35}")
    for _, row in summary_df.sort_values(["recommendation", "feature"]).iterrows():
        marker = "⚠ " if row["recommendation"] != "KEEP" else "  "
        print(f"  {marker}{row['feature']:53s}  {row['type']:10s}  {row['recommendation']}")

    drop_count    = (summary_df["recommendation"].str.startswith("DROP")).sum()
    review_count  = (summary_df["recommendation"].str.startswith("REVIEW")).sum()
    keep_count    = (summary_df["recommendation"] == "KEEP").sum()
    transform_count = (summary_df["recommendation"].str.contains("TRANSFORM")).sum()

    print(f"\n  Summary: {keep_count} KEEP  |  {drop_count} DROP  |  "
          f"{review_count} REVIEW  |  {transform_count} CONSIDER TRANSFORM")

    return summary_df


# ─────────────────────────────────────────────────────────────────────────────
# 7. WRITE REPORT
# ─────────────────────────────────────────────────────────────────────────────
def write_report(diag_dir, summary_df, vif_df, high_pairs, continuous_cols, binary_cols):
    drops   = summary_df[summary_df["recommendation"].str.startswith("DROP")]["feature"].tolist()
    reviews = summary_df[summary_df["recommendation"].str.startswith("REVIEW")]["feature"].tolist()
    transforms = summary_df[summary_df["recommendation"].str.contains("TRANSFORM")]["feature"].tolist()

    report = {
        "n_continuous": len(continuous_cols),
        "n_binary":     len(binary_cols),
        "n_total":      len(continuous_cols) + len(binary_cols),
        "high_correlation_pairs": [
            {"f1": c1, "f2": c2, "r": r} for c1, c2, r in high_pairs
        ],
        "recommendations": {
            "drop":      drops,
            "review":    reviews,
            "transform": transforms,
        },
        "thresholds": {
            "nzv":  NZV_THRESHOLD,
            "corr": CORR_THRESHOLD,
            "vif_concern": VIF_CONCERN,
            "vif_drop":    VIF_DROP,
            "skew":        SKEW_THRESHOLD,
        },
    }

    # Report written by run_diagnostics() to versioned path
    # Return report dict for caller
    return report


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def run_diagnostics(mode):
    """Run full diagnostic suite for one mode (before or after)."""
    diag_dir    = f"{BASE_DIR}/{mode}"
    report_path = f"{REPORT_DIR}/feature_diagnostics_{mode}.json"

    os.makedirs(diag_dir,        exist_ok=True)
    os.makedirs(f"{diag_dir}/plots", exist_ok=True)
    os.makedirs(REPORT_DIR,      exist_ok=True)

    print(f"\n{'=' * 60}")
    print(f"Running feature diagnostics — MODE: {mode.upper()}")
    print(f"  Output → {diag_dir}/")
    print(f"{'=' * 60}")

    df, continuous_cols, binary_cols = load_and_classify(UNSTD_PATH, mode)

    check_visit_rates(diag_dir, df)
    nzv_df           = check_nzv(diag_dir, df, binary_cols)
    corr, high_pairs = check_correlations(diag_dir, df, continuous_cols)
    vif_df           = check_vif(diag_dir, df, continuous_cols)
    dist_df          = check_distributions(diag_dir, df, continuous_cols)
    summary_df       = build_summary(diag_dir, nzv_df, vif_df, dist_df,
                                     high_pairs, continuous_cols, binary_cols)
    report           = write_report(diag_dir, summary_df, vif_df, high_pairs,
                                    continuous_cols, binary_cols)

    # Write report to reports dir
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n{'=' * 60}")
    print(f"✓ Feature diagnostics ({mode}) complete")
    print(f"  Plots   → {diag_dir}/plots/")
    print(f"  Summary → {diag_dir}/feature_summary.csv")
    print(f"  Report  → {report_path}")
    print(f"\n  Recommended drops   : {report['recommendations']['drop']}")
    print(f"  Recommended reviews : {report['recommendations']['review']}")

    return report


def main():
    modes = ["before", "after"] if MODE == "both" else [MODE]
    for mode in modes:
        run_diagnostics(mode)

    print(f"\n{'=' * 60}")
    if MODE == "both":
        print(f"✓ Both modes complete")
        print(f"  Before: {BASE_DIR}/before/  — use to identify issues")
        print(f"  After:  {BASE_DIR}/after/   — confirms clean model feature space")
    print(f"  Next step: geometric_viability.py")


if __name__ == "__main__":
    main()