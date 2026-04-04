"""
diabetes_stratification.py — Diabetes Stratification & Rule-Based Validation
=============================================================================
Two purposes:

1. STRATIFICATION: Does the racial documentation gap persist within the
   diabetes subgroup, where A1c testing is most clearly clinically indicated?
   This is the strongest sub-finding — a gap among patients who unambiguously
   should be receiving regular A1c monitoring.

2. RULE-BASED VALIDATION: Does the KNN peer-relative gap correlate with
   rule-based non-compliance (calendar years without an A1c test)?
   If so, the unsupervised KNN method recovers the same signal as an explicit
   clinical rule — validating the approach without needing ground truth labels.

Clinical standard used: >= 1 A1c test per calendar year for diabetic patients.

Diabetes definition: either Charlson flag present —
  - diabetes_mild_to_moderate  (Diabetes (mild to moderate))
  - diabetes_with_complications (Diabetes with chronic complications)

Compliance definition:
  - Denominator: calendar years from floor(first_visit_year) to
    floor(last_visit_year) inclusive (read directly from knn_df_unstandardized)
  - Numerator: years with at least one A1c measurement
  - No minimum span filter — span=1 is meaningful (zero tests in one year)

Pipeline position: Run AFTER knn_analysis.py
  Reads: outputs/analysis/results/patient_results.csv
         interim/knn_df_unstandardized.csv
         raw_data_tables/measurement_data.csv

Outputs:
  outputs/diabetes_analysis/
    plots/
      1_cohort_breakdown.png
      2a_gap_by_race_diabetic.png
      2b_gap_by_race_nondiabetic.png
      3_compliance_distribution.png
      4a_gap_vs_compliance_scatter.png
      4b_gap_tier_compliance_crosstab.png
      5_compliance_by_race.png
    diabetes_results.csv      — one row per patient
    diabetes_summary.csv      — group-level gap stats
    diabetes_report.json      — key validation metrics
"""

import matplotlib
matplotlib.use("Agg")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import json
import os
import warnings
from scipy import stats

warnings.filterwarnings("ignore")

# ── Paths ─────────────────────────────────────────────────────────────────────
RESULTS_PATH   = "outputs/analysis/results/patient_results.csv"
UNSTD_PATH     = "interim/knn_df_unstandardized.csv"
MEASUREMENT_PATH = "raw_data_tables/measurement_data.csv"
OUTPUT_DIR     = "outputs/diabetes_analysis"

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(f"{OUTPUT_DIR}/plots", exist_ok=True)

RANDOM_STATE = 42

# Charlson column names for diabetes flags (as they appear after one-hot encoding)
DIABETES_COLS = [
    "diabetes_mild_to_moderate",
    "diabetes_with_chronic_complications",
]

# Race groups for subgroup analysis — matches knn_analysis.py
RACE_GROUPS = ["White", "Black or African American", "Other Race", "Unknown"]

# ── Styling ───────────────────────────────────────────────────────────────────
BG     = "#f9f9f9"
ACCENT = "#2171b5"
WARN   = "#e6550d"
NEG    = "#d73027"
POS    = "#1a9850"
GRAY   = "#888888"

GROUP_COLORS = {
    "White":                     "#4393c3",
    "Black or African American": "#1a9850",
    "Other Race":                "#d73027",
    "Unknown":                   "#e6550d",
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

def _pbox(ax, p):
    sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
    ax.text(0.99, 0.01, f"KW p={p:.3f} {sig}",
            transform=ax.transAxes, ha="right", va="bottom",
            fontsize=8, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc"))


# =============================================================================
# 1. LOAD DATA
# =============================================================================
def load_data():
    print("=" * 60)
    print("Loading data...")

    results  = pd.read_csv(RESULTS_PATH)
    unstd    = pd.read_csv(UNSTD_PATH)
    measures = pd.read_csv(MEASUREMENT_PATH)

    for df in [results, unstd, measures]:
        df["person_id"] = df["person_id"].apply(
            lambda x: str(int(float(x))) if pd.notna(x) else ""
        )

    print(f"  patient_results       : {len(results):,} patients")
    print(f"  knn_df_unstandardized : {len(unstd):,} rows  x  {unstd.shape[1]} cols")
    print(f"  measurement_data      : {len(measures):,} A1c records")

    # Confirm diabetes columns exist
    found = [c for c in DIABETES_COLS if c in unstd.columns]
    missing = [c for c in DIABETES_COLS if c not in unstd.columns]
    if missing:
        print(f"\n  ⚠ Diabetes columns not found — checking available diag_ columns:")
        diag_cols = [c for c in unstd.columns if "diab" in c.lower()]
        print(f"    {diag_cols}")
        raise ValueError(
            f"Expected diabetes columns not found: {missing}\n"
            f"Update DIABETES_COLS in script to match actual column names."
        )
    print(f"  Diabetes columns found: {found}")

    return results, unstd, measures


# =============================================================================
# 2. BUILD ANALYSIS DATAFRAME
# =============================================================================
def build_analysis_df(results, unstd):
    print("\n" + "=" * 60)
    print("Building analysis dataframe...")

    # Pull diabetes flags and visit dates from unstandardized df
    cols_needed = ["person_id"] + DIABETES_COLS + ["first_visit_date", "last_visit_date"]
    cols_needed = [c for c in cols_needed if c in unstd.columns]
    unstd_sub   = unstd[cols_needed].copy()

    df = results.merge(unstd_sub, on="person_id", how="left")

    # Diabetes flag: either condition
    df["has_diabetes"] = (
        df[[c for c in DIABETES_COLS if c in df.columns]].sum(axis=1) > 0
    ).astype(int)

    # Compute gap_tier from gap_percentile if not already present
    if "gap_tier" not in df.columns:
        df["gap_tier"] = pd.cut(
            df["gap_percentile"],
            bins=[-0.001, 10, 25, 75, 100.001],
            labels=["High", "Low-Medium", "Medium", "Low"]
        ).astype(str)
        print(f"  gap_tier computed from gap_percentile (not yet in patient_results.csv)")

    # Parse visit dates
    df["first_visit_date"] = pd.to_datetime(df["first_visit_date"], errors="coerce")
    df["last_visit_date"]  = pd.to_datetime(df["last_visit_date"],  errors="coerce")
    df["first_visit_year"] = df["first_visit_date"].dt.year.astype("Int64")
    df["last_visit_year"]  = df["last_visit_date"].dt.year.astype("Int64")

    n_diabetic    = df["has_diabetes"].sum()
    n_nondiabetic = len(df) - n_diabetic
    print(f"\n  Diabetic patients     : {n_diabetic:,}  ({n_diabetic/len(df):.1%})")
    print(f"  Non-diabetic patients : {n_nondiabetic:,}  ({n_nondiabetic/len(df):.1%})")
    print(f"\n  Race breakdown by diabetes status:")
    for race in RACE_GROUPS:
        mask      = df["race"] == race
        n_diab    = (df.loc[mask, "has_diabetes"] == 1).sum()
        n_total   = mask.sum()
        pct_diab  = n_diab / n_total if n_total > 0 else 0
        print(f"    {race:40s}  n={n_total:6,}  diabetes={n_diab:5,}  ({pct_diab:.1%})")

    return df


# =============================================================================
# 3. COMPUTE RULE-BASED COMPLIANCE
# =============================================================================
def compute_compliance(df, measures):
    print("\n" + "=" * 60)
    print("Computing rule-based calendar year compliance...")
    print("  Standard: >= 1 A1c test per calendar year within visit span")

    measures["measurement_year"] = pd.to_datetime(
        measures["measurement_date"], utc=True, errors="coerce"
    ).dt.tz_localize(None).dt.year

    # Per patient: set of years with at least one A1c test
    a1c_years = (measures.groupby("person_id")["measurement_year"]
                 .apply(set).reset_index()
                 .rename(columns={"measurement_year": "a1c_test_years"}))

    df = df.merge(a1c_years, on="person_id", how="left")
    df["a1c_test_years"] = df["a1c_test_years"].apply(
        lambda x: x if isinstance(x, set) else set()
    )

    # Compute compliance per patient
    def patient_compliance(row):
        fy = row["first_visit_year"]
        ly = row["last_visit_year"]
        if pd.isna(fy) or pd.isna(ly):
            return np.nan, np.nan, np.nan
        span_years    = list(range(int(fy), int(ly) + 1))
        n_span        = len(span_years)
        n_tested      = sum(1 for y in span_years if y in row["a1c_test_years"])
        compliance    = n_tested / n_span if n_span > 0 else np.nan
        return n_span, n_tested, compliance

    results_list = df.apply(patient_compliance, axis=1)
    df["n_years_in_span"] = [r[0] for r in results_list]
    df["n_years_tested"]  = [r[1] for r in results_list]
    df["compliance_rate"] = [r[2] for r in results_list]

    # Compliance tier
    df["compliance_tier"] = pd.cut(
        df["compliance_rate"],
        bins=[-0.001, 0.0, 0.5, 0.99, 1.01],
        labels=["Never tested", "Below standard", "Partial", "Fully compliant"]
    )

    diab = df[df["has_diabetes"] == 1]
    print(f"\n  Diabetic patients compliance summary:")
    print(f"    Mean compliance rate   : {diab['compliance_rate'].mean():.1%}")
    print(f"    Median compliance rate : {diab['compliance_rate'].median():.1%}")
    print(f"\n  Diabetic patients by compliance tier:")
    for tier, cnt in diab["compliance_tier"].value_counts().items():
        print(f"    {str(tier):20s}  n={cnt:6,}  ({cnt/len(diab):.1%})")

    return df


# =============================================================================
# 4. GAP ANALYSIS BY DIABETES STATUS
# =============================================================================
def plot_gap_by_diabetes(df):
    print("\n" + "=" * 60)
    print("Plotting gap distributions by diabetes status...")

    # ── Plot 1: Cohort breakdown ──────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), facecolor=BG)
    fig.suptitle("Cohort Breakdown by Diabetes Status",
                 fontsize=12, fontweight="bold")

    # Overall split
    counts = df["has_diabetes"].value_counts().sort_index()
    labels = ["Non-Diabetic", "Diabetic"]
    colors = [ACCENT, WARN]
    axes[0].bar(labels, [counts.get(0, 0), counts.get(1, 0)],
                color=colors, edgecolor="white", alpha=0.85)
    for i, (label, n) in enumerate(zip(labels, [counts.get(0, 0), counts.get(1, 0)])):
        axes[0].text(i, n + 50, f"{n:,}\n({n/len(df):.1%})",
                     ha="center", fontsize=9)
    axes[0].set_ylabel("# Patients")
    axes[0].set_title("Diabetes Status — Full Cohort")

    # Race breakdown by diabetes status
    race_diab = (df[df["race"].isin(RACE_GROUPS)]
                 .groupby(["race", "has_diabetes"])["person_id"]
                 .count().unstack(fill_value=0))
    race_diab.columns = ["Non-Diabetic", "Diabetic"]
    race_diab = race_diab.loc[RACE_GROUPS]

    x   = np.arange(len(race_diab))
    w   = 0.4
    axes[1].bar(x - w/2, race_diab["Non-Diabetic"],
                width=w, color=ACCENT, alpha=0.85, label="Non-Diabetic")
    axes[1].bar(x + w/2, race_diab["Diabetic"],
                width=w, color=WARN,  alpha=0.85, label="Diabetic")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([r.replace(" or ", "\nor ") for r in race_diab.index],
                             fontsize=8)
    axes[1].set_ylabel("# Patients")
    axes[1].set_title("Diabetes Status by Race Group")
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    _save(fig, "1_cohort_breakdown")

    # ── Plots 2a and 2b: Violin plots per diabetes status ─────────────────────
    for flag, label, fname in [
        (1, "Diabetic Patients",     "2a_gap_by_race_diabetic"),
        (0, "Non-Diabetic Patients", "2b_gap_by_race_nondiabetic"),
    ]:
        sub    = df[df["has_diabetes"] == flag]
        race_s = sub["race"]

        groups = [g for g in RACE_GROUPS if g in race_s.values]
        data   = [sub.loc[race_s == g, "gap"].dropna().values for g in groups]
        ns     = [len(sub.loc[race_s == g]) for g in groups]
        means  = [d.mean() for d in data if len(d) > 0]
        groups = [g for g, d in zip(groups, data) if len(d) > 0]
        ns     = [n for n, d in zip(ns,     data) if len(d) > 0]
        data   = [d for d in data if len(d) > 0]

        if not data:
            print(f"  ⚠ No data for {label} — skipping violin plot")
            continue

        y_min = np.percentile(df["gap"], 1)
        y_max = np.percentile(df["gap"], 99)

        fig, ax = plt.subplots(figsize=(10, 6), facecolor=BG)
        fig.suptitle(
            f"A1c Testing Gap by Race  ·  {label}\n"
            f"negative gap = group tested less than their clinically similar peers",
            fontsize=12, fontweight="bold"
        )

        parts = ax.violinplot(data, positions=range(len(groups)),
                              showmedians=True, showextrema=False, widths=0.7)

        for body, m in zip(parts["bodies"], means):
            body.set_facecolor(NEG if m < 0 else POS)
            body.set_alpha(0.50)
            body.set_edgecolor("#444444")
            body.set_linewidth(0.8)
        parts["cmedians"].set_color(WARN)
        parts["cmedians"].set_linewidth(2)

        median_proxy = mlines.Line2D([], [], color=WARN, lw=2, label="Median")
        ax.scatter(range(len(groups)), means, color="black", s=40, zorder=5, label="Mean")
        ax.axhline(0, color="black", lw=1.2, ls="--", alpha=0.5,
                   label="Gap = 0  (matches peers)")
        ax.set_ylim(y_min, y_max)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels(
            [f"{g}\n(n={n:,})" for g, n in zip(groups, ns)],
            rotation=35, ha="right", fontsize=9
        )
        ax.set_ylabel("Gap  (y − ŷ)")
        ax.text(0.01, 0.99,
                f"y-axis clipped to 1st–99th pct  ({y_min:.2f} to {y_max:.2f})",
                transform=ax.transAxes, va="top", fontsize=7, color=GRAY)
        ax.legend(
            handles=[ax.collections[-1], median_proxy,
                     plt.Line2D([0], [0], color="black", lw=1.2, ls="--",
                                alpha=0.5, label="Gap = 0  (matches peers)")],
            labels=["Mean", "Median", "Gap = 0  (matches peers)"],
            fontsize=9, loc="upper right"
        )

        gap_arrays = [d for d in data if len(d) > 1]
        if len(gap_arrays) >= 2:
            try:
                _, kw_p = stats.kruskal(*gap_arrays)
                _pbox(ax, kw_p)
            except Exception:
                pass

        # Print gap stats
        print(f"\n  {label} — gap by race:")
        for g, d in zip(groups, data):
            print(f"    {g:40s}  n={len(d):6,}  "
                  f"mean={d.mean():+.3f}  median={np.median(d):+.3f}")

        plt.tight_layout()
        _save(fig, fname)


# =============================================================================
# 5. COMPLIANCE DISTRIBUTION
# =============================================================================
def plot_compliance_distribution(df):
    print("\n" + "=" * 60)
    print("Plotting compliance distribution...")

    diab = df[(df["has_diabetes"] == 1) & df["compliance_rate"].notna()].copy()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor=BG)
    fig.suptitle(
        "Rule-Based A1c Compliance — Diabetic Patients\n"
        "Compliance = proportion of calendar years with at least 1 A1c test",
        fontsize=12, fontweight="bold"
    )

    # Histogram of compliance rate
    axes[0].hist(diab["compliance_rate"], bins=40,
                 color=ACCENT, edgecolor="white", alpha=0.85)
    axes[0].axvline(diab["compliance_rate"].mean(), color=WARN, lw=1.8, ls="--",
                    label=f"Mean: {diab['compliance_rate'].mean():.2f}")
    axes[0].axvline(diab["compliance_rate"].median(), color=POS, lw=1.8, ls="--",
                    label=f"Median: {diab['compliance_rate'].median():.2f}")
    axes[0].set_xlabel("Compliance Rate (years tested / years in span)")
    axes[0].set_ylabel("# Patients")
    axes[0].set_title(f"Distribution of Compliance Rate  (n={len(diab):,})")
    axes[0].legend(fontsize=8)

    # Compliance tier bar chart
    tier_counts = diab["compliance_tier"].value_counts()
    colors_tier = [NEG, WARN, ACCENT, POS]
    bars = axes[1].bar(range(len(tier_counts)), tier_counts.values,
                       color=colors_tier[:len(tier_counts)],
                       edgecolor="white", alpha=0.85)
    for bar, n in zip(bars, tier_counts.values):
        axes[1].text(bar.get_x() + bar.get_width()/2, n + 20,
                     f"{n:,}\n({n/len(diab):.1%})",
                     ha="center", fontsize=8)
    axes[1].set_xticks(range(len(tier_counts)))
    axes[1].set_xticklabels(tier_counts.index, fontsize=9)
    axes[1].set_ylabel("# Diabetic Patients")
    axes[1].set_title("Compliance Tier Breakdown")

    plt.tight_layout()
    _save(fig, "3_compliance_distribution")


# =============================================================================
# 6. GAP VS COMPLIANCE VALIDATION
# =============================================================================
def plot_gap_compliance_validation(df):
    print("\n" + "=" * 60)
    print("Plotting gap vs compliance validation...")

    diab = df[(df["has_diabetes"] == 1) & df["compliance_rate"].notna()].copy()

    # ── Compliance calculation diagnostic ─────────────────────────────────────
    # The jagged distribution is expected: compliance = n_tested / n_span, so
    # possible values are constrained by the integer denominator.
    # e.g. span=3 can only produce 0.0, 0.333, 0.667, 1.0 — not 0.1.
    # This check verifies that is indeed what's happening.
    print(f"\n  Compliance calculation diagnostic:")
    print(f"  {'Span (yrs)':<12} {'N patients':<12} {'Possible values (examples)'}")
    print(f"  {'-'*55}")
    for span_len in sorted(diab["n_years_in_span"].dropna().unique())[:8]:
        n     = (diab["n_years_in_span"] == span_len).sum()
        vals  = sorted(set(round(i/span_len, 4) for i in range(int(span_len)+1)))
        print(f"  {str(int(span_len))+'yr':<12} {n:<12,} {vals}")

    print(f"\n  Span distribution:")
    span_counts = diab["n_years_in_span"].value_counts().sort_index()
    for span, n in span_counts.items():
        pct = n / len(diab)
        bar = "█" * int(pct * 40)
        print(f"    {str(int(span))+'yr':<6} n={n:5,} ({pct:.1%}) {bar}")

    # ── Edge case check: zero compliance should be Never tested ───────────────
    zero_comp = diab[diab["compliance_rate"] == 0.0]
    tiers_at_zero = zero_comp["compliance_tier"].value_counts()
    print(f"\n  Edge case check — patients with compliance_rate == 0.0:")
    print(f"    n={len(zero_comp):,} patients with zero compliance")
    if len(tiers_at_zero) == 1 and "Never tested" in tiers_at_zero.index:
        print(f"    ✓ All correctly assigned to 'Never tested'")
    else:
        print(f"    ⚠ Tier assignment at zero:")
        for tier, n in tiers_at_zero.items():
            print(f"      {tier}: {n:,}")

    pearson_r,  pearson_p  = stats.pearsonr(diab["gap"], diab["compliance_rate"])
    spearman_r, spearman_p = stats.spearmanr(diab["gap"], diab["compliance_rate"])

    print(f"\n  Correlation — KNN gap vs rule-based compliance (diabetic patients):")
    print(f"    Pearson  r={pearson_r:+.3f}  p={pearson_p:.4f}")
    print(f"    Spearman r={spearman_r:+.3f}  p={spearman_p:.4f}")

    # ── Plot 4a: Scatter ──────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(9, 6), facecolor=BG)
    fig.suptitle(
        "KNN Gap vs Rule-Based Compliance — Diabetic Patients\n"
        "Validation: does peer-relative gap recover the clinical standard signal?",
        fontsize=12, fontweight="bold"
    )

    # Sample for visibility if large
    plot_df = diab.sample(min(5000, len(diab)), random_state=RANDOM_STATE)
    colors  = [GROUP_COLORS.get(r, GRAY) for r in plot_df["race"]]

    ax.scatter(plot_df["gap"], plot_df["compliance_rate"],
               c=colors, alpha=0.25, s=12, linewidths=0)
    ax.axvline(0,   color="black", lw=1.0, ls="--", alpha=0.4)
    ax.axhline(1.0, color=POS,     lw=1.2, ls="--", alpha=0.6,
               label="Fully compliant (1.0)")
    ax.axhline(0.5, color=WARN,    lw=1.0, ls=":",  alpha=0.5,
               label="50% compliant")

    # Add trend line
    z   = np.polyfit(diab["gap"], diab["compliance_rate"], 1)
    x_  = np.linspace(diab["gap"].quantile(0.01), diab["gap"].quantile(0.99), 200)
    ax.plot(x_, np.polyval(z, x_), color="black", lw=1.8, label="Trend")

    ax.set_xlabel("KNN Gap  (y − ŷ)")
    ax.set_ylabel("Rule-Based Compliance Rate")
    ax.set_title(
        f"Pearson r={pearson_r:+.3f}  ·  Spearman r={spearman_r:+.3f}",
        fontsize=9
    )

    # Legend with race colors
    handles = [mlines.Line2D([0], [0], marker="o", color="w",
                              markerfacecolor=c, markersize=7, label=g)
               for g, c in GROUP_COLORS.items() if g in diab["race"].values]
    handles += [
        mlines.Line2D([0], [0], color=POS,   lw=1.5, ls="--", label="Fully compliant"),
        mlines.Line2D([0], [0], color=WARN,  lw=1.0, ls=":",  label="50% compliant"),
        mlines.Line2D([0], [0], color="black", lw=1.8, label="Trend"),
    ]
    ax.legend(handles=handles, fontsize=8, loc="lower right")
    plt.tight_layout()
    _save(fig, "4a_gap_vs_compliance_scatter")

    # ── Plot 4b: Gap tier × compliance tier crosstab ───────────────────────────
    tier_order = ["High", "Low-Medium", "Medium", "Low"]
    comp_order = ["Never tested", "Below standard", "Partial", "Fully compliant"]

    # Restrict to patients with gap_tier populated
    diab_tier = diab[diab["gap_tier"].notna()].copy()
    diab_tier["gap_tier"]        = pd.Categorical(diab_tier["gap_tier"],
                                                   categories=tier_order, ordered=True)
    diab_tier["compliance_tier"] = pd.Categorical(diab_tier["compliance_tier"],
                                                   categories=comp_order, ordered=True)

    cross = pd.crosstab(diab_tier["gap_tier"], diab_tier["compliance_tier"],
                        normalize="index")

    fig, ax = plt.subplots(figsize=(9, 5), facecolor=BG)
    fig.suptitle(
        "Gap Tier vs Compliance Tier — Diabetic Patients\n"
        "Row-normalized: proportion of each gap tier in each compliance category",
        fontsize=12, fontweight="bold"
    )

    bottom = np.zeros(len(cross))
    bar_colors = [NEG, WARN, ACCENT, POS]
    for col, color in zip(comp_order, bar_colors):
        if col not in cross.columns:
            continue
        vals = cross[col].reindex(tier_order).fillna(0).values
        bars = ax.bar(tier_order, vals, bottom=bottom,
                      color=color, edgecolor="white", alpha=0.85, label=col)
        for i, (v, b) in enumerate(zip(vals, bottom)):
            if v > 0.04:
                ax.text(i, b + v/2, f"{v:.0%}", ha="center",
                        va="center", fontsize=8, color="white", fontweight="bold")
        bottom += vals

    ax.set_ylabel("Proportion of Patients")
    ax.set_xlabel("KNN Gap Tier")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8, bbox_to_anchor=(1.01, 1), loc="upper left")
    plt.tight_layout()
    _save(fig, "4b_gap_tier_compliance_crosstab")

    # Print key validation numbers
    if "High" in cross.index:
        high_row = cross.loc["High"]
        print(f"\n  High-gap diabetic patients compliance breakdown:")
        for tier in comp_order:
            if tier in high_row:
                print(f"    {tier:20s}  {high_row[tier]:.1%}")

    return {
        "pearson_r":   round(float(pearson_r),  3),
        "pearson_p":   round(float(pearson_p),  4),
        "spearman_r":  round(float(spearman_r), 3),
        "spearman_p":  round(float(spearman_p), 4),
    }


# =============================================================================
# 7. COMPLIANCE BY RACE
# =============================================================================
def plot_compliance_by_race(df):
    print("\n" + "=" * 60)
    print("Plotting compliance by race...")

    diab = df[(df["has_diabetes"] == 1) & df["compliance_rate"].notna()].copy()
    cohort_mean = diab["compliance_rate"].mean()

    race_stats = []
    for g in RACE_GROUPS:
        sub = diab[diab["race"] == g]["compliance_rate"]
        if len(sub) < 5:
            continue
        race_stats.append({
            "race":         g,
            "n":            len(sub),
            "mean":         sub.mean(),
            "median":       sub.median(),
            "pct_compliant": (sub >= 1.0).mean(),
        })

    race_df = pd.DataFrame(race_stats)

    print(f"\n  Cohort mean compliance rate: {cohort_mean:.1%}")
    print(f"\n  Compliance by race — diabetic patients:")
    for _, row in race_df.iterrows():
        print(f"    {row['race']:40s}  n={row['n']:5,}  "
              f"mean={row['mean']:.1%}  "
              f"fully_compliant={row['pct_compliant']:.1%}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor=BG)
    fig.suptitle(
        "Rule-Based A1c Compliance by Race — Diabetic Patients\n"
        "Does rule-based standard corroborate KNN gap findings?",
        fontsize=12, fontweight="bold"
    )

    colors = [GROUP_COLORS.get(r, GRAY) for r in race_df["race"]]

    # Mean compliance rate
    bars = axes[0].bar(range(len(race_df)), race_df["mean"],
                       color=colors, edgecolor="white", alpha=0.85)
    axes[0].axhline(cohort_mean, color="black", lw=1.5, ls="--",
                    label=f"Cohort mean: {cohort_mean:.1%}")
    for bar, row in zip(bars, race_df.itertuples()):
        axes[0].text(bar.get_x() + bar.get_width()/2,
                     bar.get_height() + 0.005,
                     f"{row.mean:.1%}\n(n={row.n:,})",
                     ha="center", fontsize=8)
    axes[0].set_xticks(range(len(race_df)))
    axes[0].set_xticklabels([r.replace(" or ", "\nor ") for r in race_df["race"]],
                              fontsize=8)
    axes[0].set_ylabel("Mean Compliance Rate")
    axes[0].set_title("Mean Compliance Rate by Race")
    axes[0].set_ylim(0, min(1.1, race_df["mean"].max() * 1.2))
    axes[0].legend(fontsize=8)

    # Proportion fully compliant
    bars2 = axes[1].bar(range(len(race_df)), race_df["pct_compliant"],
                        color=colors, edgecolor="white", alpha=0.85)
    cohort_full = (diab["compliance_rate"] >= 1.0).mean()
    axes[1].axhline(cohort_full, color="black", lw=1.5, ls="--",
                    label=f"Cohort mean: {cohort_full:.1%}")
    for bar, row in zip(bars2, race_df.itertuples()):
        axes[1].text(bar.get_x() + bar.get_width()/2,
                     bar.get_height() + 0.005,
                     f"{row.pct_compliant:.1%}",
                     ha="center", fontsize=8)
    axes[1].set_xticks(range(len(race_df)))
    axes[1].set_xticklabels([r.replace(" or ", "\nor ") for r in race_df["race"]],
                              fontsize=8)
    axes[1].set_ylabel("Proportion Fully Compliant (all years tested)")
    axes[1].set_title("Proportion Fully Compliant by Race")
    axes[1].set_ylim(0, min(1.1, race_df["pct_compliant"].max() * 1.2))
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    _save(fig, "5_compliance_by_race")

    return race_df


# =============================================================================
# 8. SAVE OUTPUTS
# =============================================================================
def save_outputs(df, race_df, corr_stats):
    print("\n" + "=" * 60)
    print("Saving outputs...")

    # Per-patient results
    out_cols = [
        "person_id", "race", "gender", "has_diabetes",
        "a1c_per_year", "gap", "gap_percentile", "gap_tier",
        "n_years_in_span", "n_years_tested", "compliance_rate", "compliance_tier",
        "first_visit_year", "last_visit_year",
    ]
    out_df = df[[c for c in out_cols if c in df.columns]]
    out_df.to_csv(f"{OUTPUT_DIR}/diabetes_results.csv", index=False)
    print(f"  ✓ diabetes_results.csv  ({len(out_df):,} patients)")

    # Group-level summary
    rows = []
    for flag, label in [(1, "Diabetic"), (0, "Non-Diabetic"), (-1, "All")]:
        sub = df if flag == -1 else df[df["has_diabetes"] == flag]
        for race in RACE_GROUPS + ["All"]:
            rsub = sub if race == "All" else sub[sub["race"] == race]
            if len(rsub) == 0:
                continue
            rows.append({
                "diabetes_status": label,
                "race":            race,
                "n":               len(rsub),
                "gap_mean":        round(float(rsub["gap"].mean()),    4),
                "gap_median":      round(float(rsub["gap"].median()),  4),
                "gap_std":         round(float(rsub["gap"].std()),     4),
                "compliance_mean": round(float(rsub["compliance_rate"].mean()), 4)
                                   if rsub["compliance_rate"].notna().any() else None,
            })
    pd.DataFrame(rows).to_csv(f"{OUTPUT_DIR}/diabetes_summary.csv", index=False)
    print(f"  ✓ diabetes_summary.csv")

    # Report JSON
    diab = df[df["has_diabetes"] == 1]
    report = {
        "n_diabetic":          int(diab["has_diabetes"].sum()),
        "n_nondiabetic":       int((df["has_diabetes"] == 0).sum()),
        "pct_diabetic":        round(float(diab["has_diabetes"].sum() / len(df)), 4),
        "validation": {
            "method":          "KNN gap vs rule-based calendar year compliance",
            "standard":        ">=1 A1c test per calendar year",
            "population":      "Diabetic patients only",
            **corr_stats,
        },
        "compliance_summary":  {
            "mean_compliance":   round(float(diab["compliance_rate"].mean()), 4),
            "median_compliance": round(float(diab["compliance_rate"].median()), 4),
            "pct_fully_compliant": round(float((diab["compliance_rate"] >= 1.0).mean()), 4),
        },
        "race_compliance": race_df.round(4).to_dict(orient="records"),
    }

    with open(f"{OUTPUT_DIR}/diabetes_report.json", "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"  ✓ diabetes_report.json")


# =============================================================================
# MAIN
# =============================================================================
def main():
    results, unstd, measures = load_data()
    df                        = build_analysis_df(results, unstd)
    df                        = compute_compliance(df, measures)

    print("\n" + "=" * 60)
    print("Generating plots...")
    plot_gap_by_diabetes(df)
    plot_compliance_distribution(df)
    corr_stats = plot_gap_compliance_validation(df)
    race_df    = plot_compliance_by_race(df)

    save_outputs(df, race_df, corr_stats)

    print(f"\n{'=' * 60}")
    print(f"✓ Diabetes stratification complete")
    print(f"  Plots   → {OUTPUT_DIR}/plots/")
    print(f"  Results → {OUTPUT_DIR}/diabetes_results.csv")
    print(f"  Report  → {OUTPUT_DIR}/diabetes_report.json")


if __name__ == "__main__":
    main()