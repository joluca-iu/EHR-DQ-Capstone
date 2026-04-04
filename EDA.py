"""
eda.py — Exploratory Data Analysis
====================================
Pipeline position: STEP 3 of 8

Generates descriptive plots and summary CSVs for the encoded feature
space. Reads from knn_df_unstandardized.csv so all demographic and
diagnosis columns are available regardless of what is excluded from
the model feature space.

Plots cover:
  1. Cohort basics     — age, visit span, visit rates, active patients per year
  2. Race and gender   — distributions and cross-tabulation
  3. Charlson          — score distribution and diagnosis prevalence
  4. A1c testing       — rate distribution, by race, by Charlson score
  5. Calendar trends   — cohort entry and A1c rate over time

Inputs:
  interim/knn_df_unstandardized.csv

Outputs:
  outputs/eda/
    1_cohort_basics.png
    2_race_gender.png
    3_charlson.png
    4_a1c.png
    5_calendar_trends.png
    cohort_basics_summary.csv
    race_summary.csv
    gender_summary.csv
    gender_by_race_counts.csv
    charlson_score_summary.csv
    diagnosis_prevalence.csv
    a1c_summary.csv
    a1c_by_race.csv
    a1c_by_charlson.csv
    cohort_entry_by_year.csv
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import os

OUTPUT_DIR = "outputs/eda"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Column definitions ────────────────────────────────────────────────────────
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
    "myocardial_infarction", "congestive_heart_failure",
    "peripheral_vascular_disease", "cerebrovascular_disease",
    "dementia", "chronic_pulmonary_disease", "rheumatologic_disease",
    "peptic_ulcer_disease", "mild_liver_disease",
    "diabetes_mild_to_moderate", "diabetes_with_chronic_complications",
    "hemoplegia_or_paralegia", "renal_disease", "any_malignancy",
    "moderate_to_severe_liver_disease", "metastatic_solid_tumor", "aids",
]
VISIT_RATE_COLS = [
    "inpatient_visits_per_active_year",
    "outpatient_visits_per_active_year",
    "er_visits_per_active_year",
    "total_visits_per_active_year",
]
VISIT_RATE_LABELS = {
    "inpatient_visits_per_active_year":  "Inpatient",
    "outpatient_visits_per_active_year": "Outpatient",
    "er_visits_per_active_year":         "ER",
    "total_visits_per_active_year":      "Total",
}

# ── Style ─────────────────────────────────────────────────────────────────────
ACCENT  = "#2171b5"
ACCENT2 = "#6baed6"
WARN    = "#e6550d"
BG      = "#f9f9f9"
GRID    = "#e0e0e0"
DPI     = 180

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG, "axes.edgecolor": "#cccccc",
    "axes.grid": True, "grid.color": GRID, "grid.linestyle": "--",
    "grid.linewidth": 0.6, "font.family": "DejaVu Sans",
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.labelsize": 10,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
})


# ── Helpers ───────────────────────────────────────────────────────────────────
def _save(fig, name):
    path = f"{OUTPUT_DIR}/{name}.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"  ✓  {path}")

def _n_label(ax, n):
    ax.text(0.98, 0.97, f"n = {n:,}", transform=ax.transAxes,
            ha="right", va="top", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc", alpha=0.8))

def _main_title(ax, text):
    ax.set_title(text, fontsize=12, fontweight="bold", loc="center", pad=28)

def _subtitle(ax, text):
    ax.text(0.0, 1.01, text, transform=ax.transAxes,
            fontsize=8.5, color="#555555", ha="left", va="bottom",
            style="italic", wrap=True)

def _onehot_to_series(df, cols):
    """
    Convert one-hot encoded columns back to a single categorical Series.
    Strips the column prefix to get clean category labels.
    Patients with all flags = 0 are labeled Unknown.
    """
    present = [c for c in cols if c in df.columns]
    if not present:
        return None
    # Determine prefix length from first column
    # e.g. race_concept_name_White -> strip "race_concept_name_"
    prefix    = "_".join(present[0].split("_")[:3]) + "_"
    label_map = {c: c.replace(prefix, "", 1) for c in present}
    result    = df[present].idxmax(axis=1).map(label_map)
    all_zero  = (df[present].sum(axis=1) == 0)
    result[all_zero] = "Unknown"
    return result


# ─────────────────────────────────────────────────────────────────────────────
# 1. COHORT BASICS — Age, visit span, visit rates, active patients per year
# ─────────────────────────────────────────────────────────────────────────────
def eda_cohort_basics(df):
    print("\n[1] Cohort basics...")

    present_rate_cols = [c for c in VISIT_RATE_COLS if c in df.columns]

    fig = plt.figure(figsize=(20, 12), facecolor=BG)
    fig.suptitle("Cohort Basics — Age, Visit Span & Visit Rates",
                 fontsize=15, fontweight="bold", y=1.01)
    axes = fig.subplot_mosaic([["age", "span", "timeline"],
                                ["inp", "out",  "er"]])
    for ax in axes.values():
        ax.set_facecolor(BG)

    # Age
    ax  = axes["age"]
    age = df["age_at_first_adult_visit"].dropna()
    ax.hist(age, bins=40, color=ACCENT, edgecolor="white")
    ax.axvline(age.median(), color=WARN, lw=1.8, ls="--",
               label=f"Median: {age.median():.0f} yrs")
    _main_title(ax, "Age at First Adult Visit")
    _subtitle(ax, f"Mean {age.mean():.1f}  ·  SD {age.std():.1f}  ·  "
              f"Range {int(age.min())}–{int(age.max())} yrs")
    ax.set_xlabel("Age (years)")
    ax.set_ylabel("# Patients")
    ax.legend()
    _n_label(ax, len(age))

    # Visit span
    ax       = axes["span"]
    span     = df["visit_span_years"].dropna()
    clip_max = 20
    outliers = span[span > clip_max]
    clipped  = span[span <= clip_max]
    ax.hist(clipped, bins=40, color=ACCENT, edgecolor="white")
    ax.axvline(span.median(), color=WARN, lw=1.8, ls="--",
               label=f"Median: {span.median():.1f} yrs")
    ax.set_xlim(0, clip_max)
    outlier_note = (
        f"  ·  {len(outliers):,} outliers >20 yrs hidden"
        if len(outliers) > 0 else ""
    )
    _main_title(ax, "Visit Span (First to Last Visit)")
    _subtitle(ax, f"Mean {span.mean():.1f} yrs  ·  SD {span.std():.1f}"
              f"{outlier_note}")
    ax.set_xlabel("Years")
    ax.set_ylabel("# Patients")
    ax.legend()
    _n_label(ax, len(span))

    # Active patients per calendar year
    ax = axes["timeline"]
    if "first_visit_date" in df.columns and "last_visit_date" in df.columns:
        first = pd.to_datetime(df["first_visit_date"], errors="coerce").dt.year
        last  = pd.to_datetime(df["last_visit_date"],  errors="coerce").dt.year
        year_counts = {}
        for f, l in zip(first.dropna(), last.dropna()):
            for y in range(int(f), int(l) + 1):
                year_counts[y] = year_counts.get(y, 0) + 1
        yc = pd.Series(year_counts).sort_index()
        ax.bar(yc.index, yc.values, color=ACCENT, edgecolor="white", width=0.85)
        _main_title(ax, "Patients Active per Calendar Year")
        _subtitle(ax, "Patient counted for each year between first and last visit date")
        ax.set_xlabel("Calendar Year")
        ax.set_ylabel("# Active Patients")
        ax.set_xlim(yc.index.min() - 0.5, 2026.5)
        ax.xaxis.set_major_locator(mticker.MultipleLocator(2))
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: str(int(x))))
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
        _n_label(ax, len(df))

    # Visit rate subplots
    rate_axes = {
        "inpatient_visits_per_active_year":  "inp",
        "outpatient_visits_per_active_year": "out",
        "er_visits_per_active_year":         "er",
    }
    for col, axkey in rate_axes.items():
        if col not in df.columns:
            continue
        ax      = axes[axkey]
        data    = df[col].dropna()
        p99     = data.quantile(0.99)
        clipped = data[data <= p99]
        ax.hist(clipped, bins=40, color=ACCENT, edgecolor="white")
        ax.axvline(data.median(), color=WARN, lw=1.8, ls="--",
                   label=f"Median: {data.median():.2f}")
        _main_title(ax, f"{VISIT_RATE_LABELS[col]} Visits / Active Year")
        _subtitle(ax, f"Mean {data.mean():.2f}  ·  Clipped at 99th pct "
                  f"({p99:.1f})  ·  {(data > p99).sum():,} outliers hidden")
        ax.set_xlabel("Visits per Active Year")
        ax.set_ylabel("# Patients")
        ax.legend()
        _n_label(ax, len(data))

    plt.tight_layout()
    _save(fig, "1_cohort_basics")

    summary_cols = ["age_at_first_adult_visit", "visit_span_years"] + present_rate_cols
    df[[c for c in summary_cols if c in df.columns]].describe().round(3) \
        .to_csv(f"{OUTPUT_DIR}/cohort_basics_summary.csv")


# ─────────────────────────────────────────────────────────────────────────────
# 2. RACE AND GENDER
# ─────────────────────────────────────────────────────────────────────────────
def eda_race_gender(df):
    print("\n[2] Race and gender...")

    race   = _onehot_to_series(df, RACE_COLS)
    gender = _onehot_to_series(df, GENDER_COLS)

    fig, axes = plt.subplots(1, 3, figsize=(24, 7), facecolor=BG)
    fig.suptitle("Cohort Composition — Race and Gender",
                 fontsize=15, fontweight="bold")
    for ax in axes:
        ax.set_facecolor(BG)

    # Race
    ax = axes[0]
    rc = race.value_counts()
    bars = ax.barh(rc.index[::-1], rc.values[::-1], color=ACCENT,
                   edgecolor="white", height=0.65)
    for bar in bars:
        w   = bar.get_width()
        pct = w / len(df) * 100
        ax.text(w + len(df) * 0.005, bar.get_y() + bar.get_height() / 2,
                f"{int(w):,}  ({pct:.1f}%)", va="center", ha="left", fontsize=8)
    _main_title(ax, "Race Distribution")
    _subtitle(ax, "Count and % of total cohort per race group")
    ax.set_xlabel("# Patients")
    ax.set_xlim(0, rc.max() * 1.3)
    _n_label(ax, len(df))

    # Gender
    ax = axes[1]
    gc = gender.value_counts()
    bars = ax.bar(gc.index, gc.values, color=ACCENT, edgecolor="white", width=0.5)
    for bar in bars:
        h   = bar.get_height()
        pct = h / len(df) * 100
        ax.text(bar.get_x() + bar.get_width() / 2, h + len(df) * 0.003,
                f"{int(h):,}\n({pct:.1f}%)", va="bottom", ha="center", fontsize=9)
    _main_title(ax, "Gender Distribution")
    _subtitle(ax, "Count and % of total cohort per gender")
    ax.set_ylabel("# Patients")
    ax.set_ylim(0, gc.max() * 1.2)
    _n_label(ax, len(df))

    # Gender breakdown by race
    ax  = axes[2]
    tmp = pd.DataFrame({"race": race, "gender": gender})
    gr  = tmp.groupby(["race", "gender"]).size().unstack(fill_value=0)
    race_ns = gr.sum(axis=1)
    gr_pct  = gr.div(race_ns, axis=0) * 100
    gr_pct.plot(kind="barh", stacked=True, ax=ax,
                color=[ACCENT, ACCENT2, "#c6dbef"], edgecolor="white")
    for i, race_label in enumerate(gr_pct.index):
        ax.text(101, i, f"n = {race_ns[race_label]:,}", va="center",
                ha="left", fontsize=8)
    _main_title(ax, "Gender Breakdown by Race")
    _subtitle(ax, "% within each race group  ·  n = total patients per race")
    ax.set_xlabel("% within Race Group")
    ax.xaxis.set_major_formatter(mticker.PercentFormatter())
    ax.set_xlim(0, 122)
    ax.legend(title="Gender", bbox_to_anchor=(1.13, 1), loc="upper left")

    plt.tight_layout()
    _save(fig, "2_race_gender")

    rc.reset_index().rename(columns={"index": "race",   "count": "n"}) \
        .to_csv(f"{OUTPUT_DIR}/race_summary.csv",   index=False)
    gc.reset_index().rename(columns={"index": "gender", "count": "n"}) \
        .to_csv(f"{OUTPUT_DIR}/gender_summary.csv", index=False)
    gr.to_csv(f"{OUTPUT_DIR}/gender_by_race_counts.csv")


# ─────────────────────────────────────────────────────────────────────────────
# 3. CHARLSON SCORE AND DIAGNOSES
# ─────────────────────────────────────────────────────────────────────────────
def eda_charlson(df):
    print("\n[3] Charlson...")

    present_diag = [c for c in DIAG_COLS if c in df.columns]
    diag_labels  = {c: c.replace("_", " ").title() for c in present_diag}

    fig, axes = plt.subplots(1, 2, figsize=(22, 9), facecolor=BG)
    fig.suptitle("Charlson Comorbidity — Score Distribution and Diagnosis Prevalence",
                 fontsize=15, fontweight="bold")
    for ax in axes:
        ax.set_facecolor(BG)

    # Score distribution
    ax = axes[0]
    if "charlson_score" in df.columns:
        sc   = df["charlson_score"].value_counts().sort_index()
        bars = ax.bar(sc.index.astype(str), sc.values, color=ACCENT, edgecolor="white")
        for bar in bars:
            h   = bar.get_height()
            pct = h / len(df) * 100
            ax.text(bar.get_x() + bar.get_width() / 2, h + len(df) * 0.002,
                    f"{int(h):,}\n{pct:.1f}%", va="bottom", ha="center", fontsize=7)
        _main_title(ax, "Charlson Severity Score Distribution")
        _subtitle(ax, f"Mean {df['charlson_score'].mean():.2f}  ·  "
                  f"Median {df['charlson_score'].median():.0f}  ·  "
                  f"Higher = greater comorbidity burden")
        ax.set_xlabel("Charlson Score")
        ax.set_ylabel("# Patients")
        _n_label(ax, len(df))

    # Diagnosis prevalence
    ax = axes[1]
    if present_diag:
        prev = (df[present_diag].mean() * 100).sort_values(ascending=True)
        prev.index = [diag_labels[c] for c in prev.index]
        bars = ax.barh(prev.index, prev.values, color=ACCENT,
                       edgecolor="white", height=0.65)
        for bar in bars:
            w = bar.get_width()
            n = int(w / 100 * len(df))
            ax.text(w + 0.3, bar.get_y() + bar.get_height() / 2,
                    f"{w:.1f}%  (n = {n:,})", va="center", ha="left", fontsize=8)
        _main_title(ax, "Diagnosis Prevalence Across Cohort")
        _subtitle(ax, f"% of patients with each Charlson diagnosis  ·  "
                  f"Total cohort: {len(df):,}")
        ax.set_xlabel("% of Cohort")
        ax.xaxis.set_major_formatter(mticker.PercentFormatter())
        ax.set_xlim(0, prev.max() * 1.35)
        _n_label(ax, len(df))

    plt.tight_layout()
    _save(fig, "3_charlson")

    if "charlson_score" in df.columns:
        df["charlson_score"].describe().round(3).to_frame() \
            .to_csv(f"{OUTPUT_DIR}/charlson_score_summary.csv")
    if present_diag:
        prev_out = (df[present_diag].mean() * 100).round(2).reset_index()
        prev_out.columns = ["diagnosis", "pct_prevalence"]
        prev_out["n_patients"] = (
            prev_out["pct_prevalence"] / 100 * len(df)
        ).round(0).astype(int)
        prev_out.sort_values("pct_prevalence", ascending=False) \
            .to_csv(f"{OUTPUT_DIR}/diagnosis_prevalence.csv", index=False)


# ─────────────────────────────────────────────────────────────────────────────
# 4. A1C TESTING RATE
# ─────────────────────────────────────────────────────────────────────────────
def eda_a1c(df):
    print("\n[4] A1c...")

    if "a1c_per_year" not in df.columns:
        print("  Skipping — no a1c_per_year column.")
        return

    df         = df.copy()
    df["race"] = _onehot_to_series(df, RACE_COLS)
    tested     = df[df["a1c_per_year"] > 0].copy()
    n_tested   = len(tested)
    p99        = tested["a1c_per_year"].quantile(0.99)

    fig, axes = plt.subplots(2, 2, figsize=(20, 13), facecolor=BG)
    fig.suptitle("A1c Testing Rate Analysis", fontsize=15, fontweight="bold")
    for ax in axes.flat:
        ax.set_facecolor(BG)

    # Overall distribution among tested
    ax      = axes[0, 0]
    clipped = tested["a1c_per_year"].clip(upper=p99)
    ax.hist(clipped, bins=40, color=ACCENT, edgecolor="white")
    ax.axvline(clipped.median(), color=WARN, lw=1.8, ls="--",
               label=f"Median: {clipped.median():.2f} tests/yr")
    _main_title(ax, "A1c Tests / Active Year  (Among Tested Patients)")
    _subtitle(ax, f"Mean {clipped.mean():.2f}  ·  SD {clipped.std():.2f}  ·  "
              f"Clipped at 99th pct ({p99:.1f})  ·  "
              f"{(df['a1c_per_year'] == 0).sum():,} never-tested patients excluded")
    ax.set_xlabel("A1c Tests per Active Year")
    ax.set_ylabel("# Patients")
    ax.legend()
    _n_label(ax, n_tested)

    # % tested by race
    ax         = axes[0, 1]
    race_grp   = df.groupby("race")
    pct_tested = race_grp.apply(
        lambda x: (x["a1c_per_year"] > 0).mean() * 100
    ).sort_values()
    ns_race    = race_grp.size()
    bars = ax.barh(pct_tested.index, pct_tested.values, color=ACCENT,
                   edgecolor="white", height=0.65)
    for bar, race_label in zip(bars, pct_tested.index):
        w = bar.get_width()
        n = ns_race[race_label]
        ax.text(w + 0.5, bar.get_y() + bar.get_height() / 2,
                f"{w:.1f}%  (n = {n:,})", va="center", ha="left", fontsize=8)
    _main_title(ax, "% of Patients with 1+ A1c Test, by Race")
    _subtitle(ax, "Measures testing access across racial groups  ·  "
              "n = total patients in race group")
    ax.set_xlabel("% Tested")
    ax.xaxis.set_major_formatter(mticker.PercentFormatter())
    ax.set_xlim(0, pct_tested.max() * 1.28)
    _n_label(ax, len(df))

    # Mean A1c rate by race (among tested)
    ax         = axes[1, 0]
    tested_grp = tested.groupby("race")["a1c_per_year"]
    mean_rate  = tested_grp.mean().sort_values()
    ns_tested  = tested_grp.count()
    bars = ax.barh(mean_rate.index, mean_rate.values, color=ACCENT,
                   edgecolor="white", height=0.65)
    for bar, race_label in zip(bars, mean_rate.index):
        w = bar.get_width()
        n = ns_tested[race_label]
        ax.text(w + 0.02, bar.get_y() + bar.get_height() / 2,
                f"{w:.2f}  (n = {n:,})", va="center", ha="left", fontsize=8)
    _main_title(ax, "Mean A1c Rate by Race  (Among Tested)")
    _subtitle(ax, "Tests per active year  ·  Only patients with 1+ A1c  ·  "
              "n = tested patients per group")
    ax.set_xlabel("Mean A1c Tests / Active Year")
    ax.set_xlim(0, mean_rate.max() * 1.3)
    _n_label(ax, n_tested)

    # Mean A1c rate by Charlson score (among tested)
    ax = axes[1, 1]
    if "charlson_score" in df.columns:
        cs_grp  = tested.groupby("charlson_score")["a1c_per_year"]
        mean_cs = cs_grp.mean()
        ns_cs   = cs_grp.count()
        bars = ax.bar(mean_cs.index.astype(str), mean_cs.values,
                      color=ACCENT, edgecolor="white")
        for bar, (score, n) in zip(bars, ns_cs.items()):
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01,
                    f"n={n:,}", va="bottom", ha="center", fontsize=7)
        _main_title(ax, "Mean A1c Rate by Charlson Score  (Among Tested)")
        _subtitle(ax, "Tests per active year  ·  Among patients with 1+ A1c  ·  "
                  "n = tested patients per score group")
        ax.set_xlabel("Charlson Score")
        ax.set_ylabel("Mean A1c Tests / Active Year")
        _n_label(ax, n_tested)

    plt.tight_layout()
    _save(fig, "4_a1c")

    tested["a1c_per_year"].describe().round(3).to_frame() \
        .to_csv(f"{OUTPUT_DIR}/a1c_summary.csv")
    tested.groupby("race")["a1c_per_year"] \
        .agg(["mean", "median", "count"]).round(3) \
        .to_csv(f"{OUTPUT_DIR}/a1c_by_race.csv")
    if "charlson_score" in df.columns:
        tested.groupby("charlson_score")["a1c_per_year"] \
            .agg(["mean", "median", "count"]).round(3) \
            .to_csv(f"{OUTPUT_DIR}/a1c_by_charlson.csv")


# ─────────────────────────────────────────────────────────────────────────────
# 5. CALENDAR TIME TRENDS
# ─────────────────────────────────────────────────────────────────────────────
def eda_calendar_trends(df):
    print("\n[5] Calendar time trends...")

    if "first_visit_date" not in df.columns:
        print("  Skipping — no first_visit_date column.")
        return

    df = df.copy()
    df["first_visit_year"] = pd.to_datetime(
        df["first_visit_date"], errors="coerce"
    ).dt.year

    fig, axes = plt.subplots(1, 2, figsize=(20, 7), facecolor=BG)
    fig.suptitle("Calendar Time Trends — Measurement Bias Check",
                 fontsize=15, fontweight="bold")
    for ax in axes:
        ax.set_facecolor(BG)

    # New patients per year
    ax             = axes[0]
    cohort_by_year = df["first_visit_year"].value_counts().sort_index()
    ax.bar(cohort_by_year.index, cohort_by_year.values,
           color=ACCENT, edgecolor="white", width=0.8)
    _main_title(ax, "New Patients Entering Cohort by Year")
    _subtitle(ax, "Year of each patient's first visit  ·  "
              "Sudden drops or spikes may indicate data pipeline issues")
    ax.set_xlabel("Year of First Visit")
    ax.set_ylabel("# New Patients")
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    _n_label(ax, len(df))

    # A1c testing rate over time
    ax = axes[1]
    if "a1c_per_year" in df.columns:
        tested_by_year = df[df["a1c_per_year"] > 0]
        yr_a1c = tested_by_year.groupby("first_visit_year")["a1c_per_year"].mean()
        yr_n   = tested_by_year.groupby("first_visit_year").size()
        ax.bar(yr_a1c.index, yr_a1c.values,
               color=ACCENT, edgecolor="white", width=0.8, alpha=0.75)
        ax2 = ax.twinx()
        ax2.plot(yr_n.index, yr_n.values, color=WARN, lw=2, marker="o",
                 ms=5, label="# Tested patients (right axis)")
        ax2.set_ylabel("# Tested Patients", color=WARN, fontsize=10)
        ax2.tick_params(axis="y", labelcolor=WARN)
        _main_title(ax, "Mean A1c Rate and Volume by First-Visit Year")
        _subtitle(ax, "Blue bars = mean rate  ·  Orange line = volume  ·  "
                  "Rising rate may reflect increased testing or coding changes")
        ax.set_xlabel("Year of First Visit")
        ax.set_ylabel("Mean A1c Tests / Active Year")
        ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines2, labels2, loc="upper left", fontsize=8)
        _n_label(ax, int(yr_n.sum()))

    plt.tight_layout()
    _save(fig, "5_calendar_trends")

    cohort_by_year.reset_index() \
        .rename(columns={"first_visit_year": "year", "count": "n_new_patients"}) \
        .to_csv(f"{OUTPUT_DIR}/cohort_entry_by_year.csv", index=False)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("Loading data...")
    df = pd.read_csv("interim/knn_df_unstandardized.csv", low_memory=False)
    print(f"  {len(df):,} patients  x  {df.shape[1]} columns")

    eda_cohort_basics(df)
    eda_race_gender(df)
    eda_charlson(df)
    eda_a1c(df)
    eda_calendar_trends(df)

    print("\n" + "=" * 60)
    print(f"EDA complete")
    print(f"  Plots and CSVs -> {OUTPUT_DIR}/")
    print(f"  Next step: feature_diagnostics.py")


if __name__ == "__main__":
    main()