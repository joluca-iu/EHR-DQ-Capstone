"""
diabetes_stratification.py — Diabetes Stratification & Rule-Based Validation
=============================================================================
Two purposes:

1. STRATIFICATION: Does the racial documentation gap persist within the
   diabetes subgroup, where A1c testing is most clearly clinically indicated?

2. RULE-BASED VALIDATION: Does the KNN peer-relative gap correlate with
   rule-based non-compliance? Validated using a two-tier clinical standard:
     - With Complications : >= 2 A1c tests per calendar year
     - Mild/Moderate      : >= 1 A1c test per calendar year

Diabetes tiers (mutually exclusive, complications takes precedence):
  "With Complications" — diabetes_with_chronic_complications flag set
  "Mild/Moderate"      — only diabetes_mild_to_moderate flag set
  "None"               — neither flag

Compliance definitions:
  compliance_1    : proportion of calendar years with >= 1 A1c test
  compliance_2    : proportion of calendar years with >= 2 A1c tests
  tier_compliance : each patient's tier-appropriate compliance

Pipeline position: Run AFTER knn_analysis.py
  Reads: outputs/analysis/results/patient_results.csv
         interim/knn_df_unstandardized.csv
         raw_data_tables/measurement_data.csv

Outputs:
  outputs/diabetes_analysis/plots/
    1_cohort_breakdown.png
    2a_gap_by_race_complications.png
    2b_gap_by_race_mild.png
    2c_gap_by_race_none.png
    3_compliance_distribution.png
    4a_gap_vs_compliance_combined.png
    4b_gap_vs_compliance_mild.png
    4c_gap_vs_compliance_complications.png
    4d_gap_tier_compliance_crosstab.png
    5a_compliance_by_race_overall.png
    5b_compliance_by_race_mild.png
    5c_compliance_by_race_complications.png
  diabetes_results.csv
  diabetes_summary.csv
  diabetes_report.json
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

RESULTS_PATH     = "outputs/analysis/results/patient_results.csv"
UNSTD_PATH       = "interim/knn_df_unstandardized.csv"
MEASUREMENT_PATH = "raw_data_tables/measurement_data.csv"
OUTPUT_DIR       = "outputs/diabetes_analysis"

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(f"{OUTPUT_DIR}/plots", exist_ok=True)

RANDOM_STATE = 42

DIABETES_COLS = [
    "diabetes_mild_to_moderate",
    "diabetes_with_chronic_complications",
]

RACE_GROUPS = ["White", "Black or African American", "Other Race", "Unknown"]

TIER_COLORS = {
    "With Complications": "#d73027",
    "Mild/Moderate":      "#2171b5",
    "None":               "#888888",
}
GROUP_COLORS = {
    "White":                     "#4393c3",
    "Black or African American": "#1a9850",
    "Other Race":                "#d73027",
    "Unknown":                   "#e6550d",
}

BG    = "#f9f9f9"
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

def _pbox(ax, p):
    sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
    ax.text(0.99, 0.01, f"KW p={p:.3f} {sig}",
            transform=ax.transAxes, ha="right", va="bottom",
            fontsize=8, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc"))


def load_data():
    print("=" * 60)
    print("Loading data...")
    results  = pd.read_csv(RESULTS_PATH)
    unstd    = pd.read_csv(UNSTD_PATH, low_memory=False)
    measures = pd.read_csv(MEASUREMENT_PATH)
    for df in [results, unstd, measures]:
        df["person_id"] = df["person_id"].apply(
            lambda x: str(int(float(x))) if pd.notna(x) else ""
        )
    print(f"  patient_results       : {len(results):,} patients")
    print(f"  knn_df_unstandardized : {len(unstd):,} rows x {unstd.shape[1]} cols")
    print(f"  measurement_data      : {len(measures):,} A1c records")
    found = [c for c in DIABETES_COLS if c in unstd.columns]
    missing = [c for c in DIABETES_COLS if c not in unstd.columns]
    if missing:
        diag_cols = [c for c in unstd.columns if "diab" in c.lower()]
        raise ValueError(f"Expected diabetes columns not found: {missing}\nAvailable: {diag_cols}")
    print(f"  Diabetes columns found: {found}")
    return results, unstd, measures


def build_analysis_df(results, unstd):
    print("\n" + "=" * 60)
    print("Building analysis dataframe...")
    cols_needed = (["person_id"] + DIABETES_COLS + ["first_visit", "last_visit"])
    cols_needed = [c for c in cols_needed if c in unstd.columns]
    df = results.merge(unstd[cols_needed], on="person_id", how="left")

    df["has_mild"]  = df["diabetes_mild_to_moderate"].fillna(0).astype(int)
    df["has_compl"] = df["diabetes_with_chronic_complications"].fillna(0).astype(int)
    df["diabetes_tier"] = "None"
    df.loc[df["has_mild"]  == 1, "diabetes_tier"] = "Mild/Moderate"
    df.loc[df["has_compl"] == 1, "diabetes_tier"] = "With Complications"

    if "gap_tier" not in df.columns:
        df["gap_tier"] = pd.cut(
            df["gap_percentile"],
            bins=[-0.001, 10, 25, 75, 100.001],
            labels=["High", "Low-Medium", "Medium", "Low"]
        ).astype(str)
        print("  gap_tier computed from gap_percentile")

    df["first_visit"] = pd.to_datetime(df["first_visit"], errors="coerce")
    df["last_visit"]  = pd.to_datetime(df["last_visit"],  errors="coerce")
    df["first_visit_year"] = df["first_visit"].dt.year.astype("Int64")
    df["last_visit_year"]  = df["last_visit"].dt.year.astype("Int64")

    print(f"\n  Diabetes tier breakdown:")
    for tier in ["With Complications", "Mild/Moderate", "None"]:
        n = (df["diabetes_tier"] == tier).sum()
        print(f"    {tier:<30}  n={n:,}  ({n/len(df):.1%})")
    print(f"\n  Race breakdown by diabetes tier:")
    for race in RACE_GROUPS:
        mask = df["race"] == race
        n_tot  = mask.sum()
        n_comp = ((df["diabetes_tier"] == "With Complications") & mask).sum()
        n_mild = ((df["diabetes_tier"] == "Mild/Moderate") & mask).sum()
        print(f"    {race:40s}  n={n_tot:6,}  complications={n_comp:5,}  mild={n_mild:5,}")
    return df


def compute_compliance(df, measures):
    print("\n" + "=" * 60)
    print("Computing rule-based calendar year compliance...")
    measures["measurement_year"] = pd.to_datetime(
        measures["measurement_date"], utc=True, errors="coerce"
    ).dt.tz_localize(None).dt.year

    a1c_years = (measures.groupby("person_id")["measurement_year"]
                 .apply(set).reset_index()
                 .rename(columns={"measurement_year": "a1c_test_years"}))
    df = df.merge(a1c_years, on="person_id", how="left")
    df["a1c_test_years"] = df["a1c_test_years"].apply(
        lambda x: x if isinstance(x, set) else set()
    )

    meas_per_year = (measures.groupby(["person_id", "measurement_year"])
                     .size().reset_index(name="tests_in_year"))

    def _c1(row):
        fy, ly = row["first_visit_year"], row["last_visit_year"]
        if pd.isna(fy) or pd.isna(ly): return np.nan, np.nan, np.nan
        span = list(range(int(fy), int(ly) + 1))
        n = sum(1 for y in span if y in row["a1c_test_years"])
        return len(span), n, n / len(span) if span else np.nan

    def _c2(row):
        fy, ly = row["first_visit_year"], row["last_visit_year"]
        if pd.isna(fy) or pd.isna(ly): return np.nan
        span = list(range(int(fy), int(ly) + 1))
        counts = meas_per_year[meas_per_year["person_id"] == row["person_id"]
                               ].set_index("measurement_year")["tests_in_year"]
        n = sum(1 for y in span if counts.get(y, 0) >= 2)
        return n / len(span) if span else np.nan

    r = df.apply(_c1, axis=1)
    df["n_years_in_span"] = [x[0] for x in r]
    df["n_years_tested"]  = [x[1] for x in r]
    df["compliance_1"]    = [x[2] for x in r]

    diab_mask = df["diabetes_tier"] != "None"
    print("  Computing compliance_2 (>=2/yr) for diabetic patients...")
    df.loc[diab_mask, "compliance_2"] = df[diab_mask].apply(_c2, axis=1)

    df["tier_compliance"] = np.nan
    df.loc[df["diabetes_tier"] == "Mild/Moderate",      "tier_compliance"] = \
        df.loc[df["diabetes_tier"] == "Mild/Moderate",  "compliance_1"]
    df.loc[df["diabetes_tier"] == "With Complications", "tier_compliance"] = \
        df.loc[df["diabetes_tier"] == "With Complications", "compliance_2"]

    print(f"\n  Compliance summary by tier:")
    for tier, col in [("With Complications", "compliance_2"), ("Mild/Moderate", "compliance_1")]:
        sub = df[(df["diabetes_tier"] == tier) & df[col].notna()]
        print(f"\n    {tier}  (n={len(sub):,})")
        print(f"      Mean  : {sub[col].mean():.1%}")
        print(f"      Median: {sub[col].median():.1%}")
        print(f"      Zero  : {(sub[col]==0).mean():.1%}")
    return df


def _violin_plot(df, tier, fname, subtitle=""):
    sub    = df[df["diabetes_tier"] == tier]
    race_s = sub["race"]
    grouped = [(g, sub.loc[race_s==g,"gap"].dropna().values,
                len(sub.loc[race_s==g]))
               for g in RACE_GROUPS if g in race_s.values]
    grouped = [(g, d, n) for g, d, n in grouped if len(d) > 0]
    if not grouped:
        print(f"  ⚠ No data for {tier} — skipping")
        return
    groups, data, ns = zip(*grouped)
    means = [d.mean() for d in data]
    y_min = np.percentile(df["gap"], 1)
    y_max = np.percentile(df["gap"], 99)

    fig, ax = plt.subplots(figsize=(10, 6), facecolor=BG)
    fig.suptitle(f"A1c Testing Gap by Race  ·  {tier} Patients\n"
                 f"{subtitle or 'negative gap = tested less than clinically similar peers'}",
                 fontsize=12, fontweight="bold")
    parts = ax.violinplot(data, positions=range(len(groups)),
                          showmedians=True, showextrema=False, widths=0.7)
    for body, m in zip(parts["bodies"], means):
        body.set_facecolor(NEG if m < 0 else POS)
        body.set_alpha(0.5)
        body.set_edgecolor("#444444")
        body.set_linewidth(0.8)
    parts["cmedians"].set_color(WARN)
    parts["cmedians"].set_linewidth(2)
    ax.scatter(range(len(groups)), means, color="black", s=40, zorder=5)
    ax.axhline(0, color="black", lw=1.2, ls="--", alpha=0.5)
    ax.set_ylim(y_min, y_max)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([f"{g}\n(n={n:,})" for g, n in zip(groups, ns)],
                       rotation=35, ha="right", fontsize=9)
    ax.set_ylabel("Gap  (y − ŷ)")
    ax.text(0.01, 0.99, f"y-axis clipped to 1st–99th pct  ({y_min:.2f} to {y_max:.2f})",
            transform=ax.transAxes, va="top", fontsize=7, color=GRAY)
    ax.legend(handles=[
        mlines.Line2D([0],[0],marker="o",color="w",markerfacecolor="black",markersize=6,label="Mean"),
        mlines.Line2D([0],[0],color=WARN,lw=2,label="Median"),
        mlines.Line2D([0],[0],color="black",lw=1.2,ls="--",alpha=0.5,label="Gap = 0 (peer expectation)"),
    ], fontsize=9, loc="upper right")
    gap_arrays = [d for d in data if len(d) > 1]
    if len(gap_arrays) >= 2:
        try:
            _, kw_p = stats.kruskal(*gap_arrays)
            _pbox(ax, kw_p)
        except Exception:
            pass
    print(f"\n  {tier} — gap by race:")
    for g, d in zip(groups, data):
        print(f"    {g:40s}  n={len(d):6,}  mean={d.mean():+.3f}  median={np.median(d):+.3f}")
    plt.tight_layout()
    _save(fig, fname)


def plot_gap_by_tier(df):
    print("\n" + "=" * 60)
    print("Plotting gap distributions by diabetes tier...")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), facecolor=BG)
    fig.suptitle("Cohort Breakdown by Diabetes Tier", fontsize=12, fontweight="bold")
    tiers  = ["With Complications", "Mild/Moderate", "None"]
    counts = [(df["diabetes_tier"] == t).sum() for t in tiers]
    bars   = axes[0].bar(tiers, counts,
                         color=[TIER_COLORS[t] for t in tiers],
                         edgecolor="white", alpha=0.85)
    for bar, n in zip(bars, counts):
        axes[0].text(bar.get_x() + bar.get_width()/2, n + 80,
                     f"{n:,}\n({n/len(df):.1%})", ha="center", fontsize=9)
    axes[0].set_ylabel("# Patients")
    axes[0].set_title("Diabetes Tier — Full Cohort")
    axes[0].set_xticklabels(["With\nComplications", "Mild/\nModerate", "None"], fontsize=9)

    x = np.arange(len(RACE_GROUPS))
    w = 0.25
    for i, (tier, color) in enumerate(TIER_COLORS.items()):
        vals = [((df["diabetes_tier"]==tier) & (df["race"]==r)).sum() for r in RACE_GROUPS]
        axes[1].bar(x + (i-1)*w, vals, width=w, color=color, alpha=0.85,
                    label=tier, edgecolor="white")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([r.replace(" or ", "\nor ") for r in RACE_GROUPS], fontsize=8)
    axes[1].set_ylabel("# Patients")
    axes[1].set_title("Diabetes Tier by Race Group")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    _save(fig, "1_cohort_breakdown")

    _violin_plot(df, "With Complications", "2a_gap_by_race_complications",
                 "Clinical standard: ≥2 A1c tests per year")
    _violin_plot(df, "Mild/Moderate",      "2b_gap_by_race_mild",
                 "Clinical standard: ≥1 A1c test per year")
    _violin_plot(df, "None",               "2c_gap_by_race_none",
                 "Non-diabetic patients — no rule-based standard applied")


def plot_compliance_distribution(df):
    print("\n" + "=" * 60)
    print("Plotting compliance distributions...")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor=BG)
    fig.suptitle("Rule-Based A1c Compliance by Diabetes Tier\n"
                 "Mild/Moderate: ≥1/yr  |  With Complications: ≥2/yr",
                 fontsize=12, fontweight="bold")
    for ax, (tier, col) in zip(axes, [
        ("Mild/Moderate",      "compliance_1"),
        ("With Complications", "compliance_2"),
    ]):
        sub = df[(df["diabetes_tier"] == tier) & df[col].notna()]
        ax.hist(sub[col], bins=40, color=TIER_COLORS[tier], edgecolor="white", alpha=0.85)
        ax.axvline(sub[col].mean(),   color=WARN, lw=1.8, ls="--",
                   label=f"Mean: {sub[col].mean():.2f}")
        ax.axvline(sub[col].median(), color=POS,  lw=1.8, ls=":",
                   label=f"Median: {sub[col].median():.2f}")
        ax.set_xlabel(f"Compliance Rate ({col})")
        ax.set_ylabel("# Patients")
        ax.set_title(f"{tier}  (n={len(sub):,})")
        ax.legend(fontsize=8)
    plt.tight_layout()
    _save(fig, "3_compliance_distribution")


def plot_validation(df):
    print("\n" + "=" * 60)
    print("Plotting validation scatter plots...")

    mild  = df[(df["diabetes_tier"]=="Mild/Moderate")      & df["compliance_1"].notna()].copy()
    compl = df[(df["diabetes_tier"]=="With Complications") & df["compliance_2"].notna()].copy()
    all_d = df[df["tier_compliance"].notna()].copy()

    r_mild,  p_mild  = stats.spearmanr(mild["gap"],  mild["compliance_1"])
    r_compl, p_compl = stats.spearmanr(compl["gap"], compl["compliance_2"])
    r_all,   p_all   = stats.spearmanr(all_d["gap"], all_d["tier_compliance"])

    print(f"\n  Spearman correlations:")
    print(f"    Mild/Moderate      compliance_1  r={r_mild:+.3f}  p={p_mild:.4f}")
    print(f"    With Complications compliance_2  r={r_compl:+.3f}  p={p_compl:.4f}")
    print(f"    Combined overall                 r={r_all:+.3f}  p={p_all:.4f}")

    # 4a — Combined
    fig, ax = plt.subplots(figsize=(9, 6), facecolor=BG)
    fig.suptitle("KNN Gap vs Tier-Appropriate Compliance — All Diabetic Patients\n"
                 "Each patient plotted against their tier's clinical standard",
                 fontsize=12, fontweight="bold")
    for tier, sub, col in [("Mild/Moderate",mild,"compliance_1"),
                            ("With Complications",compl,"compliance_2")]:
        s = sub.sample(min(3000, len(sub)), random_state=RANDOM_STATE)
        ax.scatter(s["gap"], s[col], c=TIER_COLORS[tier], alpha=0.20, s=10,
                   linewidths=0, label=tier)
        z  = np.polyfit(sub["gap"], sub[col], 1)
        x_ = np.linspace(sub["gap"].quantile(0.01), sub["gap"].quantile(0.99), 200)
        ax.plot(x_, np.polyval(z, x_), color=TIER_COLORS[tier], lw=2.0)
    ax.axvline(0,   color="black", lw=1.0, ls="--", alpha=0.4)
    ax.axhline(1.0, color=POS,  lw=1.2, ls="--", alpha=0.5, label="Fully compliant")
    ax.axhline(0.5, color=WARN, lw=1.0, ls=":",  alpha=0.5, label="50% compliant")
    ax.set_xlabel("KNN Gap  (y − ŷ)")
    ax.set_ylabel("Tier-Appropriate Compliance Rate")
    handles = [mlines.Line2D([0],[0],marker="o",color="w",
                              markerfacecolor=TIER_COLORS[t],markersize=7,label=t)
               for t in ["Mild/Moderate","With Complications"]] + [
        mlines.Line2D([0],[0],color=POS, lw=1.5,ls="--",label="Fully compliant"),
        mlines.Line2D([0],[0],color=WARN,lw=1.0,ls=":", label="50% compliant"),
    ]
    ax.legend(handles=handles, fontsize=8, loc="lower right")
    ax.text(0.02, 0.98,
            f"Overall Spearman r={r_all:+.3f}  (n={len(all_d):,} diabetic patients)",
            transform=ax.transAxes, va="top", fontsize=9, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#cccccc"))
    plt.tight_layout()
    _save(fig, "4a_gap_vs_compliance_combined")

    # 4b and 4c — per tier
    for tier, sub, col, fname, std_label in [
        ("Mild/Moderate",mild,"compliance_1","4b_gap_vs_compliance_mild","≥1 test/year"),
        ("With Complications",compl,"compliance_2","4c_gap_vs_compliance_complications","≥2 tests/year"),
    ]:
        r = r_mild if tier == "Mild/Moderate" else r_compl
        fig, ax = plt.subplots(figsize=(8, 6), facecolor=BG)
        fig.suptitle(f"KNN Gap vs Compliance — {tier}\n{std_label} standard",
                     fontsize=12, fontweight="bold")
        s = sub.sample(min(5000, len(sub)), random_state=RANDOM_STATE)
        ax.scatter(s["gap"], s[col], c="black", alpha=0.15, s=10, linewidths=0)
        ax.axvline(0,   color="black", lw=1.0, ls="--", alpha=0.4)
        ax.axhline(1.0, color=POS,  lw=1.2, ls="--", alpha=0.6, label="Fully compliant")
        ax.axhline(0.5, color=WARN, lw=1.0, ls=":",  alpha=0.5, label="50% compliant")
        z  = np.polyfit(sub["gap"], sub[col], 1)
        x_ = np.linspace(sub["gap"].quantile(0.01), sub["gap"].quantile(0.99), 200)
        ax.plot(x_, np.polyval(z, x_), color=TIER_COLORS[tier], lw=2.0, label="Trend")
        ax.set_xlabel("KNN Gap  (y − ŷ)")
        ax.set_ylabel(f"Compliance Rate ({col})")
        ax.set_title(f"Spearman r={r:+.3f}  p<0.001  (n={len(sub):,})", fontsize=9)
        ax.legend(fontsize=8, loc="lower right")
        plt.tight_layout()
        _save(fig, fname)

    # 4d — Crosstab (side by side)
    tier_order = ["High", "Low-Medium", "Medium", "Low"]
    comp_order = ["Never tested", "Below standard", "Partial", "Fully compliant"]
    bar_colors = [NEG, WARN, ACCENT, POS]

    fig, axes = plt.subplots(1, 2, figsize=(16, 5), facecolor=BG)
    fig.suptitle("Gap Tier × Compliance Tier — By Diabetes Tier\n"
                 "Row-normalized: proportion of each gap tier in each compliance category",
                 fontsize=12, fontweight="bold")
    for ax, (tier, sub, col, std_label) in zip(axes, [
        ("Mild/Moderate",mild,"compliance_1","≥1/yr"),
        ("With Complications",compl,"compliance_2","≥2/yr"),
    ]):
        sub = sub[sub["gap_tier"].notna()].copy()
        sub["compliance_tier"] = pd.cut(sub[col], bins=[-0.001,0.0,0.5,0.99,1.01],
                                         labels=comp_order)
        sub["gap_tier"]        = pd.Categorical(sub["gap_tier"],
                                                 categories=tier_order, ordered=True)
        sub["compliance_tier"] = pd.Categorical(sub["compliance_tier"],
                                                 categories=comp_order, ordered=True)
        cross  = pd.crosstab(sub["gap_tier"], sub["compliance_tier"], normalize="index")
        bottom = np.zeros(len(tier_order))
        for col_name, color in zip(comp_order, bar_colors):
            if col_name not in cross.columns: continue
            vals = cross[col_name].reindex(tier_order).fillna(0).values
            ax.bar(tier_order, vals, bottom=bottom,
                   color=color, edgecolor="white", alpha=0.85, label=col_name)
            for i, (v, b) in enumerate(zip(vals, bottom)):
                if v > 0.04:
                    ax.text(i, b + v/2, f"{v:.0%}", ha="center", va="center",
                            fontsize=8, color="white", fontweight="bold")
            bottom += vals
        ax.set_title(f"{tier}  ({std_label} standard)")
        ax.set_ylabel("Proportion of Patients")
        ax.set_xlabel("KNN Gap Tier")
        ax.set_ylim(0, 1.05)
        if "High" in cross.index:
            print(f"\n  High-gap {tier} compliance breakdown:")
            for t in comp_order:
                if t in cross.columns:
                    print(f"    {t:20s}  {cross.loc['High', t]:.1%}")
    axes[1].legend(fontsize=8, bbox_to_anchor=(1.01, 1), loc="upper left")
    plt.tight_layout()
    _save(fig, "4d_gap_tier_compliance_crosstab")

    return {
        "spearman_mild_r":    round(float(r_mild),  3),
        "spearman_mild_p":    round(float(p_mild),  4),
        "spearman_compl_r":   round(float(r_compl), 3),
        "spearman_compl_p":   round(float(p_compl), 4),
        "spearman_overall_r": round(float(r_all),   3),
        "spearman_overall_p": round(float(p_all),   4),
    }


def _compliance_race_bar(df_sub, col, tier_label, cohort_mean, title, fname):
    rows = []
    for g in RACE_GROUPS:
        sub = df_sub[df_sub["race"] == g][col].dropna()
        if len(sub) < 5: continue
        rows.append({"race": g, "n": len(sub), "mean": sub.mean()})
    if not rows: return
    race_df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(9, 5), facecolor=BG)
    fig.suptitle(title, fontsize=12, fontweight="bold")
    colors = [GROUP_COLORS.get(r, GRAY) for r in race_df["race"]]
    bars   = ax.bar(range(len(race_df)), race_df["mean"],
                    color=colors, edgecolor="white", alpha=0.85)
    ax.axhline(cohort_mean, color="black", lw=1.5, ls="--",
               label=f"Tier mean: {cohort_mean:.1%}")
    for bar, row in zip(bars, race_df.itertuples()):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.008,
                f"{row.mean:.1%}\n(n={row.n:,})", ha="center", fontsize=8)
    ax.set_xticks(range(len(race_df)))
    ax.set_xticklabels([r.replace(" or ", "\nor ") for r in race_df["race"]], fontsize=8)
    ax.set_ylabel("Mean Compliance Rate")
    ax.set_ylim(0, min(1.1, race_df["mean"].max() * 1.25))
    ax.legend(fontsize=8)
    print(f"\n  {tier_label} — compliance by race ({col}):")
    for _, row in race_df.iterrows():
        print(f"    {row['race']:40s}  n={row['n']:5,}  mean={row['mean']:.1%}")
    plt.tight_layout()
    _save(fig, fname)


def plot_compliance_by_race(df):
    print("\n" + "=" * 60)
    print("Plotting compliance by race (three figures)...")
    all_diab = df[df["tier_compliance"].notna()]
    mild     = df[df["diabetes_tier"] == "Mild/Moderate"]
    compl    = df[df["diabetes_tier"] == "With Complications"]

    _compliance_race_bar(all_diab, "tier_compliance", "Overall",
                         all_diab["tier_compliance"].mean(),
                         "Tier-Appropriate Compliance by Race — All Diabetic Patients\n"
                         "Each patient measured against their tier's clinical standard",
                         "5a_compliance_by_race_overall")
    _compliance_race_bar(mild, "compliance_1", "Mild/Moderate",
                         mild["compliance_1"].mean(),
                         "Compliance by Race — Mild/Moderate Patients  (≥1 test/year standard)",
                         "5b_compliance_by_race_mild")
    _compliance_race_bar(compl, "compliance_2", "With Complications",
                         compl["compliance_2"].mean(),
                         "Compliance by Race — With Complications Patients  (≥2 tests/year standard)",
                         "5c_compliance_by_race_complications")


def save_outputs(df, corr_stats):
    print("\n" + "=" * 60)
    print("Saving outputs...")

    out_cols = ["person_id","race","gender","diabetes_tier",
                "a1c_per_year","gap","gap_percentile","gap_tier",
                "n_years_in_span","n_years_tested",
                "compliance_1","compliance_2","tier_compliance",
                "first_visit_year","last_visit_year"]
    df[[c for c in out_cols if c in df.columns]].to_csv(
        f"{OUTPUT_DIR}/diabetes_results.csv", index=False)
    print(f"  ✓ diabetes_results.csv  ({len(df):,} patients)")

    rows = []
    for tier in ["With Complications","Mild/Moderate","None","All"]:
        sub = df if tier == "All" else df[df["diabetes_tier"] == tier]
        col = ("compliance_2" if tier=="With Complications" else
               "compliance_1" if tier=="Mild/Moderate" else
               "tier_compliance" if tier=="All" else None)
        for race in RACE_GROUPS + ["All"]:
            rsub = sub if race == "All" else sub[sub["race"] == race]
            if len(rsub) == 0: continue
            row = {"diabetes_tier": tier, "race": race, "n": len(rsub),
                   "gap_mean":   round(float(rsub["gap"].mean()),   4),
                   "gap_median": round(float(rsub["gap"].median()), 4),
                   "gap_std":    round(float(rsub["gap"].std()),    4)}
            if col and col in rsub.columns:
                c = rsub[col].dropna()
                row["compliance_mean"]   = round(float(c.mean()),   4) if len(c) else None
                row["compliance_median"] = round(float(c.median()), 4) if len(c) else None
            rows.append(row)
    pd.DataFrame(rows).to_csv(f"{OUTPUT_DIR}/diabetes_summary.csv", index=False)
    print(f"  ✓ diabetes_summary.csv")

    compl_sub = df[df["diabetes_tier"] == "With Complications"]
    mild_sub  = df[df["diabetes_tier"] == "Mild/Moderate"]
    report = {
        "tier_counts": {t: int((df["diabetes_tier"]==t).sum())
                        for t in ["With Complications","Mild/Moderate","None"]},
        "validation": {
            "method": "KNN gap vs tier-appropriate rule-based compliance",
            "standards": {"With Complications": ">=2 A1c/year",
                          "Mild/Moderate":      ">=1 A1c/year"},
            **corr_stats,
        },
        "compliance_summary": {
            "With Complications": {
                "mean":   round(float(compl_sub["compliance_2"].mean()), 4),
                "median": round(float(compl_sub["compliance_2"].median()), 4),
                "pct_zero": round(float((compl_sub["compliance_2"]==0).mean()), 4),
            },
            "Mild/Moderate": {
                "mean":   round(float(mild_sub["compliance_1"].mean()), 4),
                "median": round(float(mild_sub["compliance_1"].median()), 4),
                "pct_zero": round(float((mild_sub["compliance_1"]==0).mean()), 4),
            },
        },
    }
    with open(f"{OUTPUT_DIR}/diabetes_report.json", "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"  ✓ diabetes_report.json")


def main():
    results, unstd, measures = load_data()
    df         = build_analysis_df(results, unstd)
    df         = compute_compliance(df, measures)

    print("\n" + "=" * 60)
    print("Generating plots...")
    plot_gap_by_tier(df)
    plot_compliance_distribution(df)
    corr_stats = plot_validation(df)
    plot_compliance_by_race(df)
    save_outputs(df, corr_stats)

    print(f"\n{'=' * 60}")
    print(f"✓ Diabetes stratification complete")
    print(f"  Plots   → {OUTPUT_DIR}/plots/")
    print(f"  Results → {OUTPUT_DIR}/diabetes_results.csv")
    print(f"  Report  → {OUTPUT_DIR}/diabetes_report.json")


if __name__ == "__main__":
    main()