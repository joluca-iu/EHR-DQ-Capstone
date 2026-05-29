"""
dq_integration_analysis.py
===========================
Cross-model data quality integration analysis.

Produces two sets of 5 plots:
  Set A — all_models: Completeness, Plausibility, Temporal Timing, COCI
  Set B — no_coci:    Completeness, Plausibility, Temporal Timing

Inputs (from outputs/integration/):
  completeness_patient_risk.csv
  plausibility_patient_risk_full.csv
  DG_temporal_timing_patient_risk.csv
  coci_patient_risk.csv
  completeness_race_subgroup.csv
  plausibility_race_subgroup_full.csv
  DG_temporal_timing_race_subgroup.csv
  coci_race_subgroup.csv

Outputs (to outputs/integration_output/):
  all_models/   — 5 plots with all 4 models
  no_coci/      — 5 plots with 3 models (no COCI)
  patient_overlap_all_models.csv
  patient_overlap_no_coci.csv
  spearman_all_models.csv
  spearman_no_coci.csv
  race_comparison_all_models.csv
  race_comparison_no_coci.csv
"""

import matplotlib
matplotlib.use("Agg")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from scipy import stats
from itertools import combinations

INPUT_DIR  = "outputs/integration"
OUTPUT_DIR = "outputs/integration_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(f"{OUTPUT_DIR}/all_models", exist_ok=True)
os.makedirs(f"{OUTPUT_DIR}/no_coci",    exist_ok=True)

# ── Model definitions ─────────────────────────────────────────────────────────
# key = file prefix, value = display label
ALL_MODELS = {
    "completeness":            "Completeness",
    "plausibility_full":       "Plausibility",
    "DG_temporal_timing":      "Temporal Timing",
    "coci":                    "COCI",
}

NO_COCI_MODELS = {
    "completeness":            "Completeness",
    "plausibility_full":       "Plausibility",
    "DG_temporal_timing":      "Temporal Timing",
}

# Custom filenames for models whose file prefix differs from key
FILE_OVERRIDES = {
    "plausibility_full": "plausibility_patient_risk_full",
}
RACE_FILE_OVERRIDES = {
    "plausibility_full": "plausibility_race_subgroup_full",
}

MODEL_COLORS = {
    "Completeness":    "#2171b5",
    "Plausibility":    "#d73027",
    "Temporal Timing": "#1a9850",
    "COCI":            "#e6550d",
}

RACE_CONCEPT_MAP = {
    8527:  "White",
    8516:  "Black or African American",
    8657:  "American Indian or Alaska Native",
    8515:  "Asian",
    8557:  "Native Hawaiian or Other Pacific Islander",
    0:     "Unknown",
}

RACE_GROUPS = ["White", "Black or African American", "Other Race", "Unknown"]

def harmonize_race(df):
    """Convert race_concept_id to label string if needed, and normalize variant labels."""

    RACE_LABEL_MAP = {
        "Black":   "Black or African American",
        "Other":   "Other Race",
        "White":   "White",
        "Unknown": "Unknown",
        "Black or African American": "Black or African American",
        "Other Race": "Other Race",
    }

    # If column is named race_concept_id, rename to race first
    if "race" not in df.columns and "race_concept_id" in df.columns:
        df = df.rename(columns={"race_concept_id": "race"})

    if "race" in df.columns:
        if pd.api.types.is_numeric_dtype(df["race"]):
            # True numeric concept IDs — map via RACE_CONCEPT_MAP
            df["race"] = df["race"].map(RACE_CONCEPT_MAP).fillna("Unknown")
        else:
            # String labels — normalize via RACE_LABEL_MAP
            df["race"] = df["race"].astype(str).str.strip().map(
                lambda x: RACE_LABEL_MAP.get(x, x)
            )

    return df
GROUP_COLORS = {
    "White":                     "#4393c3",
    "Black or African American": "#1a9850",
    "Other Race":                "#d73027",
    "Unknown":                   "#e6550d",
}

BG    = "#f9f9f9"
GRAY  = "#888888"
HIGH_RISK_THRESHOLD = 90

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG,
    "axes.edgecolor":   "#cccccc", "axes.grid": True,
    "grid.color":       "#e0e0e0", "grid.linestyle": "--", "grid.linewidth": 0.6,
    "font.family":      "DejaVu Sans",
    "axes.titlesize":   11, "axes.titleweight": "bold",
    "axes.labelsize":   10, "xtick.labelsize":  9, "ytick.labelsize": 9,
})

def _save(fig, name, plot_dir):
    path = f"{OUTPUT_DIR}/{plot_dir}/{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"  ✓  {path}")


# =============================================================================
# 1. LOAD DATA
# =============================================================================
def load_patient_data(models):
    print("=" * 60)
    print("Loading patient-level data...")

    dfs = {}
    for key, label in models.items():
        fname = FILE_OVERRIDES.get(key, f"{key}_patient_risk")
        path  = f"{INPUT_DIR}/{fname}.csv"
        if not os.path.exists(path):
            print(f"  ⚠ Missing: {path} — skipping {label}")
            continue
        df = pd.read_csv(path)
        df["person_id"] = df["person_id"].apply(
            lambda x: str(int(float(x))) if pd.notna(x) else ""
        )
        if "race" in df.columns:
            raw_vals = df["race"].value_counts(dropna=False).to_dict()
            print(f"  {label:<20}  raw race values: {raw_vals}")
        elif "race_concept_id" in df.columns:
            raw_vals = df["race_concept_id"].value_counts(dropna=False).to_dict()
            print(f"  {label:<20}  raw race_concept_id values: {raw_vals}")
        df = harmonize_race(df)
        df["race"] = df["race"].str.strip()
        dfs[label] = df
        print(f"  {label:<20}  n={len(df):,}  "
              f"high_risk={df['is_high_risk'].sum():,} ({df['is_high_risk'].mean():.1%})")

    return dfs


def load_race_data(models):
    print("\nLoading race subgroup data...")
    dfs = {}
    for key, label in models.items():
        fname = RACE_FILE_OVERRIDES.get(key, f"{key}_race_subgroup")
        path  = f"{INPUT_DIR}/{fname}.csv"
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path)
        df = harmonize_race(df)
        dfs[label] = df
        print(f"  {label:<20}  {len(df)} race groups")
    return dfs


# =============================================================================
# 2. BUILD INTERSECTION COHORT
# =============================================================================
def build_intersection(dfs):
    print("\n" + "=" * 60)
    print("Building cohort intersection...")

    id_sets = {label: set(df["person_id"]) for label, df in dfs.items()}
    common  = set.intersection(*id_sets.values())

    smallest_label = min(id_sets, key=lambda k: len(id_sets[k]))
    smallest_n     = len(id_sets[smallest_label])

    print(f"  {'Model':<22}  {'n patients':>12}")
    print(f"  {'-'*22}  {'-'*12}")
    for label, ids in id_sets.items():
        print(f"  {label:<22}  {len(ids):>12,}")
    print(f"  {'INTERSECTION':<22}  {len(common):>12,}")
    print(f"\n  Smallest cohort : {smallest_label} (n={smallest_n:,})")
    if len(common) == smallest_n:
        print(f"  ✓ Intersection matches smallest cohort — all patients accounted for")
    else:
        diff = smallest_n - len(common)
        print(f"  ⚠ Intersection is {diff:,} smaller than smallest cohort "
              f"— {diff:,} patients in {smallest_label} not found in other models")

    # ── Person ID format diagnostic ───────────────────────────────────────────
    print(f"\n  Person ID format check (first 5 per model):")
    for label, df in dfs.items():
        samples = df["person_id"].head(5).tolist()
        print(f"    {label:<22}  {samples}")

    # Check for IDs in each model not present in others
    print(f"\n  IDs in each model not in intersection (sample of up to 5):")
    for label, ids in id_sets.items():
        missing = list(ids - common)[:5]
        n_missing = len(ids - common)
        if n_missing > 0:
            print(f"    {label:<22}  {n_missing:,} not in intersection — sample: {missing}")
        else:
            print(f"    {label:<22}  ✓ all IDs in intersection")

    # Restrict all to intersection
    filtered = {
        label: df[df["person_id"].isin(common)].copy()
        for label, df in dfs.items()
    }
    return filtered, common


# =============================================================================
# 3. PATIENT-LEVEL OVERLAP
# =============================================================================
def patient_overlap(dfs, common_ids, run_label):
    print("\n" + "=" * 60)
    print(f"Computing patient-level overlap [{run_label}]...")

    base = pd.DataFrame({"person_id": list(common_ids)})
    for label, df in dfs.items():
        sub = df[["person_id", "score_percentile", "is_high_risk"]].copy()
        sub.columns = ["person_id", f"{label}_pct", f"{label}_high_risk"]
        base = base.merge(sub, on="person_id", how="left")

    for label, df in dfs.items():
        if "race" in df.columns:
            base = base.merge(df[["person_id", "race"]], on="person_id", how="left")
            break

    high_risk_cols = [f"{label}_high_risk" for label in dfs]
    base["n_flags"] = base[high_risk_cols].sum(axis=1)

    print(f"\n  Patients flagged by N models:")
    for n in range(len(dfs) + 1):
        count = (base["n_flags"] == n).sum()
        print(f"    {n} models: {count:,}  ({count/len(base):.1%})")

    pct_cols  = [f"{label}_pct"        for label in dfs]
    flag_cols = [f"{label}_high_risk"  for label in dfs]
    out = base[["person_id", "race", "n_flags"] + pct_cols + flag_cols]
    out.to_csv(f"{OUTPUT_DIR}/patient_overlap_{run_label}.csv", index=False)
    print(f"\n  ✓ patient_overlap_{run_label}.csv  ({len(out):,} patients)")
    return base


# =============================================================================
# 4. SPEARMAN CORRELATION MATRIX
# =============================================================================
def spearman_matrix(base, dfs, run_label):
    print("\n" + "=" * 60)
    print(f"Computing Spearman correlation matrix [{run_label}]...")

    labels   = list(dfs.keys())
    pct_cols = [f"{label}_pct" for label in labels]
    n        = len(labels)
    r_matrix = np.ones((n, n))
    p_matrix = np.zeros((n, n))

    rows = []
    for i, j in combinations(range(n), 2):
        valid = base[[pct_cols[i], pct_cols[j]]].dropna()
        r, p  = stats.spearmanr(valid[pct_cols[i]], valid[pct_cols[j]])
        r_matrix[i, j] = r_matrix[j, i] = r
        p_matrix[i, j] = p_matrix[j, i] = p
        rows.append({"model_a": labels[i], "model_b": labels[j],
                     "spearman_r": round(float(r), 4),
                     "p_value":    round(float(p), 6),
                     "n":          len(valid)})
        print(f"  {labels[i]:<22} × {labels[j]:<22}  r={r:+.3f}  p={p:.4f}  n={len(valid):,}")

    pd.DataFrame(rows).to_csv(f"{OUTPUT_DIR}/spearman_{run_label}.csv", index=False)
    print(f"\n  ✓ spearman_{run_label}.csv")

    fig, ax = plt.subplots(figsize=(max(6, n*1.8), max(5, n*1.5)), facecolor=BG)
    fig.suptitle(f"Spearman Correlation — Risk Percentile Across DQ Dimensions\n"
                 f"({run_label.replace('_', ' ').title()})",
                 fontsize=11, fontweight="bold")
    im = ax.imshow(r_matrix, cmap="RdYlGn", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)
    for i in range(n):
        for j in range(n):
            val = r_matrix[i, j]; pval = p_matrix[i, j]
            sig = "***" if pval < 0.001 else "**" if pval < 0.01 else "*" if pval < 0.05 else ""
            ax.text(j, i, f"{val:.3f}{sig}", ha="center", va="center", fontsize=9,
                    color="white" if abs(val) > 0.6 else "black", fontweight="bold")
    plt.colorbar(im, ax=ax, label="Spearman r", shrink=0.8)
    ax.text(0.99, 0.01, "* p<0.05  ** p<0.01  *** p<0.001",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color=GRAY,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc", alpha=0.8))
    plt.tight_layout()
    _save(fig, "3_spearman_correlation_heatmap", run_label)
    return r_matrix, labels


# =============================================================================
# 5. HIGH-RISK OVERLAP PLOTS
# =============================================================================
def plot_overlap(base, dfs, run_label):
    print("\n" + "=" * 60)
    print(f"Plotting high-risk overlap [{run_label}]...")

    labels = list(dfs.keys())

    # ── Plot 1: Distribution of flag count ───────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5), facecolor=BG)
    fig.suptitle(f"High-Risk Patient Overlap Across DQ Dimensions\n"
                 f"High-risk = score_percentile ≥ 90 within each model  ({run_label.replace('_',' ').title()})",
                 fontsize=11, fontweight="bold")
    flag_counts = base["n_flags"].value_counts().sort_index()
    colors_bar  = ["#cccccc", "#fdcc8a", "#fc8d59", "#b30000"]
    bars = ax.bar(flag_counts.index, flag_counts.values,
                  color=colors_bar[:len(flag_counts)], edgecolor="white", alpha=0.9)
    for bar, n in zip(bars, flag_counts.values):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + len(base) * 0.003,
                f"{n:,}\n({n/len(base):.1%})", ha="center", fontsize=9)
    ax.set_xlabel("Number of Models Flagging Patient as High-Risk")
    ax.set_ylabel("# Patients")
    ax.set_title(f"Flag Count Distribution  (n={len(base):,} intersection)")
    ax.set_xticks(range(len(dfs) + 1))
    plt.tight_layout()
    _save(fig, "1_high_risk_overlap_counts", run_label)

    # ── Plot 2: Per-model flag rate by race ───────────────────────────────────
    fig, ax = plt.subplots(figsize=(11, 6), facecolor=BG)
    fig.suptitle(f"High-Risk Rate by Race Group — Per Model  ({run_label.replace('_',' ').title()})\n"
                 f"Proportion of each race group flagged as high-risk (≥90th pct) per model",
                 fontsize=11, fontweight="bold")
    x = np.arange(len(RACE_GROUPS))
    w = 0.2
    for i, label in enumerate(labels):
        col  = f"{label}_high_risk"
        vals = [(base[(base["race"] == r) & base[col].notna()][col].mean()
                 if base[(base["race"] == r) & base[col].notna()].shape[0] > 0 else 0)
                for r in RACE_GROUPS]
        ax.bar(x + (i - len(labels)/2 + 0.5) * w, vals, width=w,
               color=MODEL_COLORS[label], edgecolor="white", alpha=0.85, label=label)
    ax.axhline(0.10, color="black", lw=1.2, ls="--", alpha=0.5,
               label="Expected rate (10th pct threshold)")
    ax.set_xticks(x)
    ax.set_xticklabels([r.replace(" or ", "\nor ") for r in RACE_GROUPS], fontsize=9)
    ax.set_ylabel("Proportion High-Risk")
    ax.legend(fontsize=8, bbox_to_anchor=(1.01, 1), loc="upper left")
    plt.tight_layout()
    _save(fig, "2_high_risk_overlap_by_race", run_label)


# =============================================================================
# 6. RACE SUBGROUP COMPARISON
# =============================================================================
def race_comparison(race_dfs, base, run_label):
    print("\n" + "=" * 60)
    print(f"Computing race subgroup comparison [{run_label}]...")

    n_intersection = len(base)
    labels = list(race_dfs.keys())
    x = np.arange(len(RACE_GROUPS))
    w = 0.2

    # ── Build intersection-based stats per model per race ─────────────────────
    intersection_rows = []
    for label in labels:
        pct_col  = f"{label}_pct"
        flag_col = f"{label}_high_risk"
        if pct_col not in base.columns:
            continue
        for r in RACE_GROUPS:
            sub = base[(base["race"] == r) & base[pct_col].notna()]
            if len(sub) == 0:
                continue
            intersection_rows.append({
                "model_label":           label,
                "race":                  r,
                "n":                     len(sub),
                "mean_score_percentile": round(float(sub[pct_col].mean()), 4),
                "pct_high_risk":         round(float(sub[flag_col].mean()), 4)
                                         if flag_col in sub.columns else None,
            })
    inter_df = pd.DataFrame(intersection_rows)
    inter_df.to_csv(f"{OUTPUT_DIR}/race_comparison_{run_label}.csv", index=False)
    print(f"  ✓ race_comparison_{run_label}.csv  (intersection-based)")

    # ── Build full-cohort stats from race subgroup CSVs ───────────────────────
    all_rows = []
    for label, df in race_dfs.items():
        df = df.copy(); df["model_label"] = label
        all_rows.append(df)
    full_df = pd.concat(all_rows, ignore_index=True)
    full_df["race"] = full_df["race"].str.strip()
    full_df = full_df[full_df["race"].isin(RACE_GROUPS)].copy()

    def _bar_plot(df, pct_col, hr_col, title_suffix, fname, note):
        """Generic helper for plots 4, 5, 4b, 5b."""
        return df, pct_col, hr_col, title_suffix, fname, note

    # ── Plot 4: Mean percentile — INTERSECTION ────────────────────────────────
    fig, ax = plt.subplots(figsize=(11, 6), facecolor=BG)
    fig.suptitle(
        f"Mean Risk Percentile by Race Group — Intersection Cohort\n"
        f"{run_label.replace('_',' ').title()}  |  n={n_intersection:,} (all models, same patients)",
        fontsize=11, fontweight="bold"
    )
    for i, label in enumerate(labels):
        sub  = inter_df[inter_df["model_label"] == label]
        vals = [float(sub[sub["race"]==r]["mean_score_percentile"].values[0])
                if len(sub[sub["race"]==r]) > 0 else np.nan for r in RACE_GROUPS]
        offset = (i - len(labels)/2 + 0.5) * w
        ax.bar(x + offset, vals, width=w,
               color=MODEL_COLORS[label], edgecolor="white", alpha=0.85, label=label)
        for xi, v in zip(x + offset, vals):
            if not np.isnan(v):
                ax.text(xi, v + 0.5, f"{v:.1f}", ha="center", fontsize=7)
    ax.axhline(50, color="black", lw=1.2, ls="--", alpha=0.4,
               label="Expected (50th pct = cohort average)")
    ax.set_xticks(x)
    ax.set_xticklabels([r.replace(" or ", "\nor ") for r in RACE_GROUPS], fontsize=9)
    ax.set_ylabel("Mean Risk Percentile (0–100)")
    ax.set_ylim(0, 80)
    ax.legend(fontsize=8, bbox_to_anchor=(1.01, 1), loc="upper left")
    plt.tight_layout()
    _save(fig, "4_race_mean_percentile_intersection", run_label)

    # ── Plot 5: Pct high-risk — INTERSECTION ──────────────────────────────────
    fig, ax = plt.subplots(figsize=(11, 6), facecolor=BG)
    fig.suptitle(
        f"Proportion High-Risk by Race Group — Intersection Cohort\n"
        f"{run_label.replace('_',' ').title()}  |  n={n_intersection:,} (all models, same patients)",
        fontsize=11, fontweight="bold"
    )
    for i, label in enumerate(labels):
        sub  = inter_df[inter_df["model_label"] == label]
        vals = [float(sub[sub["race"]==r]["pct_high_risk"].values[0])
                if len(sub[sub["race"]==r]) > 0 else np.nan for r in RACE_GROUPS]
        offset = (i - len(labels)/2 + 0.5) * w
        ax.bar(x + offset, vals, width=w,
               color=MODEL_COLORS[label], edgecolor="white", alpha=0.85, label=label)
        for xi, v in zip(x + offset, vals):
            if not np.isnan(v):
                ax.text(xi, v + 0.002, f"{v:.1%}", ha="center", fontsize=7)
    ax.axhline(0.10, color="black", lw=1.2, ls="--", alpha=0.4,
               label="Expected rate (10%)")
    ax.set_xticks(x)
    ax.set_xticklabels([r.replace(" or ", "\nor ") for r in RACE_GROUPS], fontsize=9)
    ax.set_ylabel("Proportion High-Risk")
    ax.legend(fontsize=8, bbox_to_anchor=(1.01, 1), loc="upper left")
    plt.tight_layout()
    _save(fig, "5_race_pct_high_risk_intersection", run_label)

    # ── Plot 4b: Mean percentile — FULL COHORT ────────────────────────────────
    fig, ax = plt.subplots(figsize=(11, 6), facecolor=BG)
    fig.suptitle(
        f"Mean Risk Percentile by Race Group — Full Model Cohorts\n"
        f"{run_label.replace('_',' ').title()}  |  Each model evaluated on its own full cohort (n varies)",
        fontsize=11, fontweight="bold"
    )
    for i, label in enumerate(labels):
        sub  = full_df[full_df["model_label"] == label]
        vals = [float(sub[sub["race"]==r]["mean_score_percentile"].values[0])
                if len(sub[sub["race"]==r]) > 0 else np.nan for r in RACE_GROUPS]
        offset = (i - len(labels)/2 + 0.5) * w
        ax.bar(x + offset, vals, width=w,
               color=MODEL_COLORS[label], edgecolor="white", alpha=0.85, label=label)
        for xi, v in zip(x + offset, vals):
            if not np.isnan(v):
                ax.text(xi, v + 0.5, f"{v:.1f}", ha="center", fontsize=7)
    ax.axhline(50, color="black", lw=1.2, ls="--", alpha=0.4,
               label="Expected (50th pct = cohort average)")
    ax.set_xticks(x)
    ax.set_xticklabels([r.replace(" or ", "\nor ") for r in RACE_GROUPS], fontsize=9)
    ax.set_ylabel("Mean Risk Percentile (0–100)")
    ax.set_ylim(0, 80)
    ax.legend(fontsize=8, bbox_to_anchor=(1.01, 1), loc="upper left")
    plt.tight_layout()
    _save(fig, "4b_race_mean_percentile_full_cohort", run_label)

    # ── Plot 5b: Pct high-risk — FULL COHORT ─────────────────────────────────
    fig, ax = plt.subplots(figsize=(11, 6), facecolor=BG)
    fig.suptitle(
        f"Proportion High-Risk by Race Group — Full Model Cohorts\n"
        f"{run_label.replace('_',' ').title()}  |  Each model evaluated on its own full cohort (n varies)",
        fontsize=11, fontweight="bold"
    )
    for i, label in enumerate(labels):
        sub  = full_df[full_df["model_label"] == label]
        vals = [float(sub[sub["race"]==r]["pct_high_risk"].values[0])
                if len(sub[sub["race"]==r]) > 0 else np.nan for r in RACE_GROUPS]
        offset = (i - len(labels)/2 + 0.5) * w
        ax.bar(x + offset, vals, width=w,
               color=MODEL_COLORS[label], edgecolor="white", alpha=0.85, label=label)
        for xi, v in zip(x + offset, vals):
            if not np.isnan(v):
                ax.text(xi, v + 0.002, f"{v:.1%}", ha="center", fontsize=7)
    ax.axhline(0.10, color="black", lw=1.2, ls="--", alpha=0.4,
               label="Expected rate (10%)")
    ax.set_xticks(x)
    ax.set_xticklabels([r.replace(" or ", "\nor ") for r in RACE_GROUPS], fontsize=9)
    ax.set_ylabel("Proportion High-Risk")
    ax.legend(fontsize=8, bbox_to_anchor=(1.01, 1), loc="upper left")
    plt.tight_layout()
    _save(fig, "5b_race_pct_high_risk_full_cohort", run_label)

    return inter_df


# =============================================================================
# MAIN
# =============================================================================
def run_analysis(models, run_label):
    print(f"\n{'#' * 60}")
    print(f"  RUNNING: {run_label.upper().replace('_', ' ')}")
    print(f"{'#' * 60}")

    patient_dfs = load_patient_data(models)
    race_dfs    = load_race_data(models)

    if len(patient_dfs) < 2:
        print(f"⚠ Need at least 2 models. Check input files for {run_label}.")
        return

    os.makedirs(f"{OUTPUT_DIR}/{run_label}", exist_ok=True)

    filtered, common_ids = build_intersection(patient_dfs)
    base                 = patient_overlap(filtered, common_ids, run_label)
    spearman_matrix(base, filtered, run_label)
    plot_overlap(base, filtered, run_label)
    race_comparison(race_dfs, base, run_label)


def main():
    run_analysis(ALL_MODELS,    "all_models")
    run_analysis(NO_COCI_MODELS, "no_coci")

    print(f"\n{'=' * 60}")
    print(f"✓ Both integration analyses complete")
    print(f"  all_models/ → {OUTPUT_DIR}/all_models/")
    print(f"  no_coci/    → {OUTPUT_DIR}/no_coci/")


if __name__ == "__main__":
    main()