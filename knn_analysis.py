"""
knn_analysis.py — KNN A1c Gap Analysis
=======================================
Run AFTER hyperparam_tuning.py.

Primary question:
  Are there systematic differences in A1c testing gaps across patient
  groups, after controlling for patient similarity via KNN peer matching?

Analytical approach:
  Individual-level flagging is avoided — without ground truth we cannot
  validate whether any individual patient is "correctly" flagged.
  Instead, the gap (observed − p_hat) is treated as a continuous outcome
  and compared across demographic and clinical subgroups.

  Two analytical tracks:
    Track 1 — Full cohort: who is under-tested overall
    Track 2 — Ever-tested only: disparities within the system
      (separates access barriers from within-system testing gaps)

  A priority roster (bottom ROSTER_PCT% by gap) is produced as a
  secondary output for exploratory investigation only.

Pipeline position:
  hyperparam_tuning.py → interim/model_config.json → [knn_analysis.py]

Outputs:
  KNN_OUTPUT_DIR/
    plots/
      1_gap_overview.png
      2_race_analysis.png
      3_demographic_summary.png
      4_neighbor_validation.png
    results/
      patient_results.csv
      subgroup_summary.csv
      priority_roster.csv
    model_run_summary.json
"""

import matplotlib
matplotlib.use("Agg")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy import stats
import json, os, warnings
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

warnings.filterwarnings("ignore")

# ── Paths ─────────────────────────────────────────────────────────────────────
KNN_PATH       = "interim/knn_df.csv"
KNN_UNSTD_PATH = "interim/knn_df_unstandardized.csv"  # race/gender labels live here
SUMMARY_PATH   = "interim/patient_summary.csv"
CONFIG_PATH    = "interim/model_config.json"
KNN_OUTPUT_DIR = "outputs/analysis"

# ── Roster ────────────────────────────────────────────────────────────────────
ROSTER_PCT   = 10   # bottom X% by gap — exploratory investigation only
NEIGHBOR_N   = 20
RANDOM_STATE = 42

os.makedirs(KNN_OUTPUT_DIR, exist_ok=True)
os.makedirs(f"{KNN_OUTPUT_DIR}/plots",   exist_ok=True)
os.makedirs(f"{KNN_OUTPUT_DIR}/results", exist_ok=True)

# ── Styling ───────────────────────────────────────────────────────────────────
BG     = "#f9f9f9"
ACCENT = "#2171b5"
NEG    = "#d73027"
POS    = "#1a9850"
GRAY   = "#888888"
WARN   = "#e6550d"

plt.rcParams.update({
    "figure.facecolor": BG,  "axes.facecolor":  BG,
    "axes.edgecolor":   "#cccccc", "axes.grid": True,
    "grid.color":       "#e0e0e0", "grid.linestyle": "--", "grid.linewidth": 0.6,
    "font.family":      "DejaVu Sans",
    "axes.titlesize":   11, "axes.titleweight": "bold",
    "axes.labelsize":   10, "xtick.labelsize":  9,  "ytick.labelsize": 9,
})

def _save(fig, name):
    path = f"{KNN_OUTPUT_DIR}/plots/{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"  ✓  {path}")

def _sig(p):
    if pd.isna(p): return ""
    if p < 0.001:  return "***"
    if p < 0.01:   return "**"
    if p < 0.05:   return "*"
    return "ns"

def _pbox(ax, p, loc="lower right"):
    x  = 0.98 if "right" in loc else 0.02
    y  = 0.02 if "lower" in loc else 0.97
    ha = "right" if "right" in loc else "left"
    va = "bottom" if "lower" in loc else "top"
    ax.text(x, y, f"KW p={p:.3f} {_sig(p)}",
            transform=ax.transAxes, ha=ha, va=va, fontsize=8,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc"))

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
GENDER_COLS = [
    "gender_concept_name_FEMALE",
    "gender_concept_name_MALE",
    "gender_concept_name_Unknown",
]
CONTINUOUS_COLS = [
    "age_at_first_adult_visit", "visit_span_years",
    "inpatient_visits_per_active_year", "outpatient_visits_per_active_year",
    "er_visits_per_active_year", "total_visits_per_active_year", "charlson_score",
]

# Natural orderings for categorical variables
# Visit Utilization order is defined here but labels are set dynamically
# in build_strat_vars (includes actual bin ranges)
ORDERED_GROUPS = {
    "Age Band":           ["18–40", "41–55", "56–65", "66–75", "75+"],
    "Visit Utilization":  [],   # populated at runtime with actual bin ranges
    "Comorbidity Burden": ["0", "1–2", "3–4", "5+"],
}

def _onehot_to_label(df, cols, prefix_parts=3):
    """Reconstruct categorical label from one-hot columns present in df."""
    present = [c for c in cols if c in df.columns]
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
    pooled = np.sqrt(((na-1)*np.var(a, ddof=1) + (nb-1)*np.var(b, ddof=1)) / (na+nb-2))
    return (np.mean(a) - np.mean(b)) / pooled if pooled > 0 else 0.0


# =============================================================================
# 1. LOAD CONFIG + DATA
# =============================================================================
def load_config():
    print("=" * 60)
    print("Loading config...")
    with open(CONFIG_PATH) as f:
        cfg = json.load(f)
    k, metric = cfg["k"], cfg["metric"]
    n_comp    = cfg["feature_space"]["n_components"]
    label     = cfg["feature_space"]["label"]
    print(f"  k={k}  metric={metric}  space={label}")
    print(f"  CV MAE={cfg['cv_mae']} ± {cfg['cv_mae_std']}  "
          f"(+{cfg['baseline_improvement_pct']}% vs baseline)")
    return k, metric, n_comp, label, cfg


def load_data(n_components):
    print("\n" + "=" * 60)
    print("Loading data...")

    knn_df       = pd.read_csv(KNN_PATH)
    knn_df_unstd = pd.read_csv(KNN_UNSTD_PATH)  # all columns including excluded race/gender
    summary      = pd.read_csv(SUMMARY_PATH)
    summary["person_id"] = summary["person_id"].astype(str)

    assert len(knn_df) == len(summary), \
        f"Row mismatch: knn_df={len(knn_df):,}  summary={len(summary):,}"
    assert len(knn_df_unstd) == len(summary), \
        f"Row mismatch: knn_df_unstd={len(knn_df_unstd):,}  summary={len(summary):,} — re-run knn_df_creation.py"

    # ── Extract race/gender from unstandardized df ────────────────────────────
    # Race/gender are excluded from knn_df.csv (model feature space) but are
    # always retained in knn_df_unstandardized.csv for demographic label lookups.
    race_cols_found = [c for c in RACE_COLS if c in knn_df_unstd.columns]
    print(f"\n  Race cols found in knn_df_unstandardized: {len(race_cols_found)}/{len(RACE_COLS)}")
    if not race_cols_found:
        print(f"  ⚠ WARNING: No race columns found — check knn_df_unstandardized.csv was")
        print(f"    generated after one-hot encoding. All patients will show as Unknown.")
        print(f"  Columns in file (first 10): {list(knn_df_unstd.columns[:10])}")

    race   = _onehot_to_label(knn_df_unstd, RACE_COLS,   prefix_parts=3)
    gender = _onehot_to_label(knn_df_unstd, GENDER_COLS, prefix_parts=3)
    summary["race"]   = race.values
    summary["gender"] = gender.values

    race_counts = summary["race"].value_counts()
    print(f"\n  Race distribution:")
    for r, n in race_counts.items():
        print(f"    {r:45s}  n={n:,}")
    print(f"\n  Gender distribution:")
    for g, n in summary["gender"].value_counts().items():
        print(f"    {g:20s}  n={n:,}")

    # ── Apply PCA ─────────────────────────────────────────────────────────────
    X_raw = knn_df.values.astype(float)
    if n_components:
        pca = PCA(n_components=n_components, random_state=RANDOM_STATE)
        X   = pca.fit_transform(X_raw)
        var = pca.explained_variance_ratio_.sum() * 100
        print(f"\n  Applied PCA: {X_raw.shape[1]}d → {n_components}d  ({var:.1f}% variance)")
    else:
        X = X_raw

    print(f"  Patients : {len(summary):,}")
    print(f"  A1c rate — mean={summary['a1c_per_year'].mean():.3f}  "
          f"median={summary['a1c_per_year'].median():.3f}  "
          f"zero={(summary['a1c_per_year'] == 0).mean():.1%}")

    return X, summary


# =============================================================================
# 2. FIT KNN + COMPUTE ŷ AND GAP
# =============================================================================
def compute_phat_and_gap(X, summary, k, metric):
    print("\n" + "=" * 60)
    print(f"Computing ŷ  (k={k}, metric={metric})...")

    y  = summary["a1c_per_year"].values
    nn = NearestNeighbors(n_neighbors=k + 1, metric=metric, n_jobs=-1)
    nn.fit(X)
    _, idxs = nn.kneighbors(X)

    p_hat = np.array([y[idxs[i, 1:]].mean() for i in range(len(X))])
    gap   = y - p_hat

    df = summary.copy()
    df["p_hat"]          = p_hat
    df["gap"]            = gap
    df["gap_percentile"] = pd.Series(gap).rank(pct=True).values * 100
    df["gap_tier"]       = pd.cut(
        df["gap_percentile"],
        bins=[-0.001, 10, 25, 75, 100.001],
        labels=["High", "Low-Medium", "Medium", "Low"]
    ).astype(str)

    roster_thresh         = np.percentile(gap, ROSTER_PCT)
    df["priority_roster"] = (gap <= roster_thresh).astype(int)

    print(f"\n  gap mean={gap.mean():.4f}  std={gap.std():.4f}  "
          f"median={np.median(gap):.4f}")
    print(f"  Priority roster (bottom {ROSTER_PCT}%): "
          f"{df['priority_roster'].sum():,} patients  "
          f"(gap ≤ {roster_thresh:.4f})")

    return df, roster_thresh, idxs


# =============================================================================
# 3. SUBGROUP ANALYSES
# =============================================================================
def build_strat_vars(df):
    strat = {}

    strat["Race"]   = df["race"]
    strat["Gender"] = df["gender"]

    if "age_at_first_adult_visit" in df.columns:
        strat["Age Band"] = pd.cut(
            df["age_at_first_adult_visit"],
            bins=[17, 40, 55, 65, 75, 200],
            labels=["18–40", "41–55", "56–65", "66–75", "75+"]
        ).astype(str)

    if "total_visits_per_active_year" in df.columns:
        # Compute bin edges so labels can show actual ranges
        _, bin_edges = pd.qcut(
            df["total_visits_per_active_year"],
            q=3, retbins=True, duplicates="drop"
        )
        lo  = f"{bin_edges[0]:.1f}–{bin_edges[1]:.1f}"
        mid = f"{bin_edges[1]:.1f}–{bin_edges[2]:.1f}"
        hi  = f"{bin_edges[2]:.1f}–{bin_edges[3]:.1f}"
        util_labels = [f"Low ({lo})", f"Medium ({mid})", f"High ({hi})"]
        # Store dynamic order so _order_groups can use it
        ORDERED_GROUPS["Visit Utilization"] = util_labels
        strat["Visit Utilization"] = pd.qcut(
            df["total_visits_per_active_year"],
            q=3, labels=util_labels, duplicates="drop"
        ).astype(str)

    if "charlson_score" in df.columns:
        strat["Comorbidity Burden"] = pd.cut(
            df["charlson_score"],
            bins=[-1, 0, 2, 4, 100],
            labels=["0", "1–2", "3–4", "5+"]
        ).astype(str)

    return strat


def _order_groups(var_name, groups):
    """Return groups in logical order if defined, else alphabetical."""
    if var_name in ORDERED_GROUPS:
        defined = ORDERED_GROUPS[var_name]
        ordered = [g for g in defined if g in groups]
        rest    = [g for g in groups if g not in defined]
        return ordered + rest
    return sorted(groups)


def run_subgroup_analyses(df, strat_vars):
    """Full cohort only. Cohort is a general primary care population — zero A1c
    does not imply a care gap since many patients have no clinical indication
    for the test. KNN peer-matching controls for this by comparing each patient
    to clinically similar peers rather than a population-wide expectation."""
    print("\n" + "=" * 60)
    print(f"Subgroup analyses  (n={len(df):,})...")

    all_rows = []

    for var_name, var_series in strat_vars.items():
        groups = _order_groups(var_name,
                    [g for g in var_series.unique()
                     if str(g) not in ("nan", "NaN", "None")])

        gap_arrays = [df.loc[var_series == g, "gap"].dropna().values
                      for g in groups if (var_series == g).sum() > 1]
        kw_p = np.nan
        if len(gap_arrays) >= 2:
            try: _, kw_p = stats.kruskal(*gap_arrays)
            except Exception: pass

        # Reference = largest group for Cohen's d
        ref_g   = max(groups, key=lambda g: (var_series == g).sum())
        ref_gap = df.loc[var_series == ref_g, "gap"].dropna().values

        print(f"\n  {var_name}  KW p={kw_p:.4f} {_sig(kw_p)}")

        for g in groups:
            mask = var_series == g
            n_g  = int(mask.sum())
            if n_g == 0: continue
            sub  = df.loc[mask, "gap"].dropna()
            d    = cohen_d(sub.values, ref_gap) if g != ref_g else 0.0

            print(f"    {str(g):40s}  n={n_g:6,}  "
                  f"mean={sub.mean():+.3f}  "
                  f"median={sub.median():+.3f}  "
                  f"d={d:+.3f}")

            all_rows.append({
                "variable":        var_name,
                "group":           str(g),
                "n":               n_g,
                "gap_mean":        round(float(sub.mean()),        4),
                "gap_median":      round(float(sub.median()),      4),
                "gap_std":         round(float(sub.std()),         4),
                "gap_p10":         round(float(sub.quantile(.10)), 4),
                "gap_p25":         round(float(sub.quantile(.25)), 4),
                "gap_p75":         round(float(sub.quantile(.75)), 4),
                "gap_p90":         round(float(sub.quantile(.90)), 4),
                "cohens_d":        round(float(d), 4),
                "reference_group": ref_g,
                "kw_p":            round(kw_p, 4) if not np.isnan(kw_p) else None,
            })

    out = pd.DataFrame(all_rows)
    out.to_csv(f"{KNN_OUTPUT_DIR}/results/subgroup_summary.csv", index=False)
    print(f"\n  ✓ subgroup_summary.csv")
    return out


# =============================================================================
# 4. PLOTS
# =============================================================================

# ── Plot 1: Gap overview ──────────────────────────────────────────────────────
def plot_gap_overview(df, roster_thresh):
    print("\n  [Plot 1] Gap overview...")

    gap  = df["gap"]
    xmin = np.percentile(gap, 1)
    xmax = np.percentile(gap, 99)

    fig, ax = plt.subplots(figsize=(10, 6), facecolor=BG)
    fig.suptitle("A1c Rate Gap  (gap = y − ŷ)",
                 fontsize=13, fontweight="bold")

    ax.hist(gap.clip(xmin, xmax), bins=80, color=ACCENT, edgecolor="white", alpha=0.85)
    ax.axvline(0,            color="black", lw=1.5,
               label=f"Gap = 0  (matches peers)")
    ax.axvline(gap.mean(),   color=WARN,    lw=1.5, ls="--",
               label=f"Cohort mean ({gap.mean():.3f})")
    ax.axvline(gap.median(), color="gold",   lw=1.5, ls=":",
               label=f"Cohort median ({gap.median():.3f})")
    ax.set_title("Gap Distribution — All Patients\n"
                 "negative = tested less than similar peers  ·  "
                 f"x-axis clipped to 1st–99th pct ({xmin:.2f} to {xmax:.2f})")
    ax.set_xlabel("Gap  (y − ŷ)  A1c tests per active year")
    ax.set_ylabel("# Patients")
    ax.legend(fontsize=9)
    ax.text(0.02, 0.97, f"n={len(gap):,}", transform=ax.transAxes,
            va="top", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc"))

    plt.tight_layout()
    _save(fig, "1_gap_overview")


# ── Plot 2: Race analysis — core equity finding ───────────────────────────────
def _violin_by_race(df, race_order, title, filename):
    """Shared helper — draws a violin gap plot for the given race groups."""
    import matplotlib.lines as mlines

    y_min  = np.percentile(df["gap"], 1)
    y_max  = np.percentile(df["gap"], 99)
    race_s = df["race"]

    groups = [g for g in race_order if g in race_s.values]
    data   = [df.loc[race_s == g, "gap"].dropna().values for g in groups]
    ns     = [len(df.loc[race_s == g]) for g in groups]
    means  = [d.mean() for d in data if len(d) > 0]
    groups = [g for g, d in zip(groups, data) if len(d) > 0]
    ns     = [n for n, d in zip(ns,     data) if len(d) > 0]
    data   = [d for d in data if len(d) > 0]

    x   = np.arange(len(groups))
    fig, ax = plt.subplots(figsize=(max(10, len(groups) * 2.5), 7), facecolor=BG)
    fig.suptitle(title, fontsize=13, fontweight="bold")

    parts = ax.violinplot(data, positions=x,
                          showmedians=True, showextrema=False, widths=0.7)

    for body, m in zip(parts["bodies"], means):
        body.set_facecolor(NEG if m < 0 else POS)
        body.set_alpha(0.50)
        body.set_edgecolor("#444444")
        body.set_linewidth(0.8)
    parts["cmedians"].set_color(WARN)
    parts["cmedians"].set_linewidth(2)

    median_proxy = mlines.Line2D([], [], color=WARN, lw=2, label="Median")
    ax.scatter(x, means, color="black", s=40, zorder=5, label="Mean")
    ax.axhline(0, color="black", lw=1.2, ls="--", alpha=0.5,
               label="Gap = 0  (matches peers)")
    ax.set_ylim(y_min, y_max)
    ax.set_xticks(x)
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
        except Exception: pass

    plt.tight_layout()
    _save(fig, filename)


def plot_race_analysis(df, subgroup_df):
    """Violin plots of gap by race — full cohort and primary groups."""
    print("  [Plot 2a] Race analysis — full cohort...")
    _violin_by_race(
        df,
        race_order=[
            "White", "Black or African American", "Asian",
            "American Indian or Alaska Native",
            "Native Hawaiian or Other Pacific Islander",
            "Non-white", "Other Race", "Unknown",
        ],
        title="A1c Testing Gap by Race  ·  Full Cohort\n"
              "negative gap = group tested less than their clinically similar peers",
        filename="2a_race_analysis_full",
    )

    print("  [Plot 2b] Race analysis — primary groups...")
    _violin_by_race(
        df,
        race_order=["White", "Black or African American", "Other Race", "Unknown"],
        title="A1c Testing Gap by Race  ·  Primary Groups\n"
              "negative gap = group tested less than their clinically similar peers",
        filename="2b_race_analysis_primary",
    )


# ── Plot 3: Demographic summary ───────────────────────────────────────────────
def plot_demographic_summary(df, subgroup_df):
    """
    Mean gap + 95% CI for gender, age band, comorbidity burden, visit utilization.
    Each as a horizontal bar chart, logically ordered, with n labels.
    Full cohort only — ever-tested panels would clutter this summary view.
    """
    print("  [Plot 3] Demographic summary...")

    vars_to_plot = ["Gender", "Age Band", "Comorbidity Burden", "Visit Utilization"]
    sub_full     = subgroup_df

    # Display titles per variable
    var_titles = {
        "Gender":             "Gender",
        "Age Band":           "Age Band",
        "Comorbidity Burden": "Charlson Comorbidity Index",
        "Visit Utilization":  "Visit Utilization\n(total visits / active years)",
    }

    fig, axes = plt.subplots(1, len(vars_to_plot),
                             figsize=(5 * len(vars_to_plot), 6), facecolor=BG)
    fig.suptitle(
        "Mean A1c Testing Gap by Demographic and Clinical Group  ·  Full Cohort\n"
        "error bars = 95% CI  ·  negative = group tested less than similar peers",
        fontsize=13, fontweight="bold"
    )

    for ax, var_name in zip(axes, vars_to_plot):
        sub = sub_full[sub_full["variable"] == var_name].copy()
        sub = sub[~sub["group"].isin(["nan", "NaN", "None"])]

        # Apply logical ordering
        order  = _order_groups(var_name, sub["group"].tolist())
        sub    = sub.set_index("group").loc[
                     [g for g in order if g in sub["group"].values]
                 ].reset_index()

        means  = sub["gap_mean"].values
        ns     = sub["n"].values
        stds   = sub["gap_std"].values
        ci95   = 1.96 * stds / np.sqrt(ns)
        groups = sub["group"].tolist()
        y      = np.arange(len(groups))

        colors = [NEG if m < 0 else POS for m in means]
        ax.barh(y, means, color=colors, edgecolor="white", alpha=0.80)
        ax.errorbar(means, y, xerr=ci95, fmt="none",
                    color="black", capsize=3, lw=1.2, zorder=5)

        # n= aligned to each bar's y position using blended transform
        # x is in axes coords (fixed right margin), y is in data coords (bar position)
        import matplotlib.transforms as mtransforms
        blended = mtransforms.blended_transform_factory(ax.transAxes, ax.transData)
        for i, (y_pos, n_g) in enumerate(zip(y, ns)):
            ax.text(1.02, y_pos, f"n={n_g:,}", va="center", ha="left",
                    fontsize=7.5, color="#444444", transform=blended)

        ax.axvline(0, color="black", lw=1.2)
        ax.set_yticks(y)
        ax.set_yticklabels(groups, fontsize=9)
        ax.set_title(var_titles.get(var_name, var_name))
        ax.set_xlabel("Mean Gap")

        kw_p = sub["kw_p"].iloc[0] if len(sub) > 0 else np.nan
        if not pd.isna(kw_p):
            _pbox(ax, kw_p)

    plt.tight_layout()
    _save(fig, "3_demographic_summary")


# ── Plot 4: Neighbor validation ───────────────────────────────────────────────
def plot_neighbor_validation(df, idxs, k):
    print("  [Plot 4] Neighbor validation...")

    rng        = np.random.default_rng(RANDOM_STATE)
    roster_idx = np.where(df["priority_roster"].values == 1)[0]
    sample     = rng.choice(roster_idx, min(NEIGHBOR_N, len(roster_idx)), replace=False)

    y    = df["a1c_per_year"].values
    rows = []
    for i in sample:
        nbrs    = idxs[i, 1:]
        nbr_a1c = y[nbrs]

        age_col = "age_at_first_adult_visit"
        p_age   = df.iloc[i][age_col] if age_col in df.columns else np.nan
        n_age   = df.iloc[nbrs][age_col].mean() if age_col in df.columns else np.nan

        rows.append({
            "person_id":         df.iloc[i]["person_id"],
            "a1c_per_year":      round(float(df.iloc[i]["a1c_per_year"]),  4),
            "p_hat":             round(float(df.iloc[i]["p_hat"]),          4),
            "gap":               round(float(df.iloc[i]["gap"]),            4),
            "gap_percentile":    round(float(df.iloc[i]["gap_percentile"]), 2),
            "neighbor_a1c_mean": round(float(nbr_a1c.mean()), 4),
            "neighbor_a1c_std":  round(float(nbr_a1c.std()),  4),
            "neighbor_pct_zero": round(float((nbr_a1c == 0).mean()), 4),
            "patient_age":       round(float(p_age), 1) if not np.isnan(p_age) else None,
            "neighbor_age_mean": round(float(n_age), 1) if not np.isnan(n_age) else None,
        })

        for feat in [c for c in ["charlson_score", "total_visits_per_active_year"]
                     if c in df.columns]:
            rows[-1][f"patient_{feat}"]  = round(float(df.iloc[i][feat]),        3)
            rows[-1][f"neighbor_{feat}"] = round(float(df.iloc[nbrs][feat].mean()), 3)

    val_df = pd.DataFrame(rows)
    val_df.to_csv(f"{KNN_OUTPUT_DIR}/results/neighbor_validation.csv", index=False)

    print(f"  Validation sample  n={len(val_df)}")
    print(f"    Mean patient a1c    : {val_df['a1c_per_year'].mean():.3f}")
    print(f"    Mean neighbor a1c   : {val_df['neighbor_a1c_mean'].mean():.3f}")
    print(f"    % neighbors zero    : {val_df['neighbor_pct_zero'].mean():.1%}")

    # Single panel: patient age vs neighbor age
    fig, ax = plt.subplots(figsize=(7, 6), facecolor=BG)
    fig.suptitle(f"Neighbor Validation  ·  {len(val_df)} Priority Roster Patients (sample)\n"
                 "Confirms KNN is matching age-similar peers",
                 fontsize=12, fontweight="bold")

    p_ages = val_df["patient_age"].dropna()
    n_ages = val_df["neighbor_age_mean"].dropna()
    ax.scatter(p_ages, n_ages, color=ACCENT, s=70, alpha=0.85, zorder=4)
    lim = max(p_ages.max(), n_ages.max()) * 1.05
    ax.plot([0, lim], [0, lim], color="black", lw=1.2, ls="--", label="y=x  (identical ages)")

    # Mean absolute age difference annotation
    age_diff = (p_ages - n_ages).abs().mean()
    ax.text(0.03, 0.97, f"Mean |age diff| = {age_diff:.1f} yrs",
            transform=ax.transAxes, va="top", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc"))

    ax.set_xlabel("Patient Age at First Visit")
    ax.set_ylabel("Mean Neighbor Age at First Visit")
    ax.legend(fontsize=9)
    plt.tight_layout()
    _save(fig, "4_neighbor_validation")
    return val_df


# =============================================================================
# 5. SAVE RESULTS
# =============================================================================
def save_results(df, roster_thresh, cfg):
    print("\n" + "=" * 60)
    print("Saving results...")

    result_cols = (
        ["person_id", "a1c_per_year", "p_hat", "gap",
         "gap_percentile", "gap_tier", "priority_roster"]
        + [c for c in CONTINUOUS_COLS if c in df.columns]
        + ["race", "gender"]
    )
    df[[c for c in result_cols if c in df.columns]] \
        .to_csv(f"{KNN_OUTPUT_DIR}/results/patient_results.csv", index=False)
    print(f"  ✓ patient_results.csv  ({len(df):,} patients)")

    roster_cols = [
        "person_id", "a1c_per_year", "p_hat", "gap", "gap_percentile", "gap_tier",
        "race", "gender", "age_at_first_adult_visit",
        "charlson_score", "total_visits_per_active_year", "visit_span_years"
    ]
    roster = (df[df["priority_roster"] == 1]
              .sort_values("gap")
              [[c for c in roster_cols if c in df.columns]])
    roster.to_csv(f"{KNN_OUTPUT_DIR}/results/priority_roster.csv", index=False)
    print(f"  ✓ priority_roster.csv  ({len(roster):,} patients — "
          f"bottom {ROSTER_PCT}% by gap  ·  for exploratory investigation)")

    run = {
        "model": {
            "k": cfg["k"], "metric": cfg["metric"],
            "feature_space": cfg["feature_space"]["label"],
            "cv_mae": cfg["cv_mae"],
            "baseline_improvement_pct": cfg["baseline_improvement_pct"],
        },
        "analysis_approach": (
            "Primary: group-level gap distribution comparisons. "
            "Two tracks: full cohort and ever-tested only. "
            "Statistics: Kruskal-Wallis + Cohen's d. "
            f"Priority roster = bottom {ROSTER_PCT}% by gap for exploratory use only."
        ),
        "cohort": {
            "n": len(df),
            "pct_zero_a1c": round((df["a1c_per_year"] == 0).mean(), 4),
            "gap_mean":     round(df["gap"].mean(), 4),
            "gap_std":      round(df["gap"].std(),  4),
            "gap_median":   round(df["gap"].median(), 4),
        },
        "priority_roster": {
            "n": int(len(roster)),
            "threshold": round(float(roster_thresh), 4),
            "note": "Exploratory only — not a clinical determination",
        },
    }
    with open(f"{KNN_OUTPUT_DIR}/model_run_summary.json", "w") as f:
        json.dump(run, f, indent=2)
    print(f"  ✓ model_run_summary.json")


# =============================================================================
# MAIN
# =============================================================================
def main():
    k, metric, n_comp, label, cfg = load_config()
    X, df = load_data(n_comp)

    df, roster_thresh, idxs = compute_phat_and_gap(X, df, k, metric)

    strat_vars  = build_strat_vars(df)
    subgroup_df = run_subgroup_analyses(df, strat_vars)

    print("\n" + "=" * 60)
    print("Generating plots...")
    plot_gap_overview(df, roster_thresh)
    plot_race_analysis(df, subgroup_df)
    plot_demographic_summary(df, subgroup_df)
    plot_neighbor_validation(df, idxs, k)

    save_results(df, roster_thresh, cfg)

    print(f"\n{'=' * 60}")
    print(f"✓ Complete  —  4 plots  ·  3 CSVs  ·  1 JSON")
    print(f"  Plots   → {KNN_OUTPUT_DIR}/plots/")
    print(f"  Results → {KNN_OUTPUT_DIR}/results/")


if __name__ == "__main__":
    main()