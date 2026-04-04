"""
chart_review_roster.py — Clinician Chart Review Package
=========================================================
Generates a structured per-patient summary for clinician review of
priority roster patients (bottom 10% by gap).

Purpose:
  Provide clinicians with sufficient clinical context to judge whether
  a patient's A1c testing pattern appears complete — i.e., whether
  the documented tests seem consistent with what would be expected
  given the patient's visit frequency and clinical profile.

  Clinicians review patients WITHOUT seeing gap/model output first
  to ensure independent clinical judgment. Model output is included
  in a separate blinded section revealed after rating.

Sampling strategy:
  20 patients sampled across gap tiers and racial groups.
  Clinician reviews all patients without knowing gap tier to prevent
  anchoring bias. After ratings, tier labels are revealed to test
  whether clinical indication ratings correlate with gap magnitude.

  Gap tiers:
    High gap   (bottom 10%)       : 12 patients — race stratified
    Medium gap (25th–75th pct)    :  4 patients — random
    Low gap    (top 25%)          :  4 patients — random

  Race targets within High gap tier (3 each):
    - Unknown                   :  3 patients
    - Other Race                :  3 patients
    - Black or African American :  3 patients
    - White                     :  3 patients (near-zero gap contrast)

Per-patient summary includes:
  - Observation window (years)
  - Age, diagnoses, Charlson score
  - Year-by-year visit breakdown by type
  - A1c test dates and years
  - Clinician rating prompt (1-5 scale)
  [Blinded section — revealed after rating]:
  - Gap, peer-expected rate, gap percentile, race

Inputs:
  outputs/analysis/results/priority_roster.csv
  outputs/analysis/results/patient_results.csv
  raw_data_tables/measurement_data.csv
  raw_data_tables/charlson_scores_per_person.csv
  raw_data_tables/patient_selection.csv

Outputs:
  outputs/chart_review/
    chart_review_roster.csv     — full data table for all sampled patients
    chart_review_summary.txt    — formatted per-patient summaries for clinician
    chart_review_blinded.csv    — model output revealed after rating
"""

import pandas as pd
import numpy as np
import os
import warnings
from datetime import datetime

warnings.filterwarnings("ignore")

# ── Config ────────────────────────────────────────────────────────────────────
ROSTER_PATH      = "outputs/analysis/results/priority_roster.csv"
RESULTS_PATH     = "outputs/analysis/results/patient_results.csv"
VISIT_PATH       = "raw_data_tables/visit_data.csv"
MEASUREMENT_PATH = "raw_data_tables/measurement_data.csv"
CHARLSON_PATH          = "raw_data_tables/charlson_scores_per_person.csv"
CHARLSON_TIMELINE_PATH = "raw_data_tables/charlson_scores_per_person_timeline.csv"
PATIENT_PATH     = "raw_data_tables/patient_selection.csv"

OUTPUT_DIR       = "outputs/chart_review"
RANDOM_STATE     = 42

# Gap tier definitions (percentile cutoffs)
# High  = bottom 10% (priority roster)
# Medium = 25th–75th percentile
# Low   = top 25% (positive/near-zero gap)
GAP_TIERS = {
    "High":   {"n": 12, "pct_lo":  0,  "pct_hi": 10},
    "Medium": {"n":  4, "pct_lo": 25,  "pct_hi": 75},
    "Low":    {"n":  4, "pct_lo": 75,  "pct_hi": 100},
}

# Race targets within the High gap tier (3 each = 12 total)
# Medium and Low tiers sampled randomly across all races
RACE_TARGETS_HIGH = {
    "Other Race":                 3,
    "Unknown":                    3,
    "Black or African American":  3,
    "White":                      3,
}

TOTAL_SAMPLE = sum(t["n"] for t in GAP_TIERS.values())

# Charlson condition names (matching knn_df_creation.py order)
CHARLSON_CONDITIONS = [
    "Myocardial infarction", "Congestive heart failure",
    "Peripheral vascular disease", "Cerebrovascular disease",
    "Dementia", "Chronic pulmonary disease", "Rheumatologic disease",
    "Peptic ulcer disease", "Mild liver disease",
    "Diabetes (mild to moderate)", "Diabetes with chronic complications",
    "Hemoplegia or paralegia", "Renal disease", "Any malignancy",
    "Moderate to severe liver disease", "Metastatic solid tumor", "AIDS"
]

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────────────────────────────────────
def load_data():
    print("=" * 60)
    print("Loading data...")

    roster   = pd.read_csv(ROSTER_PATH)
    results  = pd.read_csv(RESULTS_PATH)
    visits   = pd.read_csv(VISIT_PATH)
    measures = pd.read_csv(MEASUREMENT_PATH)
    charlson = pd.read_csv(CHARLSON_PATH)
    charlson_timeline = pd.read_csv(CHARLSON_TIMELINE_PATH)
    patients = pd.read_csv(PATIENT_PATH)

    # Standardize person_id to string — handle float IDs like 1.018e+15
    for df in [roster, results, visits, measures, charlson, charlson_timeline, patients]:
        df["person_id"] = df["person_id"].apply(
            lambda x: str(int(float(x))) if pd.notna(x) else ""
        )

    print(f"  Full results    : {len(results):,} patients")
    print(f"  Priority roster : {len(roster):,} patients")
    print(f"  Visit data      : {len(visits):,} rows")
    print(f"  Measurement data: {len(measures):,} rows")
    print(f"  Charlson timeline: {len(charlson_timeline):,} rows")
    print(f"  Sample person_id from results: {results['person_id'].iloc[0]}")
    print(f"  Sample person_id from visits : {visits['person_id'].iloc[0]}")

    # Parse dates — handle timezone suffix (e.g. 2018-03-27T04:00:00Z)
    def to_date(series):
        return pd.to_datetime(series, utc=True, errors="coerce").dt.tz_localize(None)

    visits["visit_start_date"]    = to_date(visits["visit_start_date"])
    measures["measurement_date"]  = to_date(measures["measurement_date"])
    patients["birth_datetime"]    = to_date(patients["birth_datetime"])

    return roster, results, visits, measures, charlson, charlson_timeline, patients


# ─────────────────────────────────────────────────────────────────────────────
# 2. SAMPLE PATIENTS
# ─────────────────────────────────────────────────────────────────────────────
def sample_patients(results):
    print("\n" + "=" * 60)
    print(f"Sampling {TOTAL_SAMPLE} patients across gap tiers and race groups...")

    selected = []

    for tier, cfg in GAP_TIERS.items():
        lo, hi, n = cfg["pct_lo"], cfg["pct_hi"], cfg["n"]
        tier_pool = results[
            (results["gap_percentile"] >= lo) &
            (results["gap_percentile"] <  hi)
        ].copy()
        tier_pool["gap_tier"] = tier

        print(f"\n  Tier: {tier}  (gap percentile {lo}–{hi})  "
              f"pool={len(tier_pool):,}  target={n}")

        if tier == "High":
            # Race-stratified sampling for high gap tier
            tier_selected = []
            for group, n_g in RACE_TARGETS_HIGH.items():
                sub         = tier_pool[tier_pool["race"] == group]
                n_available = len(sub)
                n_sample    = min(n_g, n_available)
                if n_sample == 0:
                    print(f"    {group:40s}: 0 available — skipping")
                    continue
                sampled = sub.sample(n=n_sample, random_state=RANDOM_STATE)
                tier_selected.append(sampled)
                print(f"    {group:40s}: {n_sample}/{n_available} sampled")
            if tier_selected:
                selected.append(pd.concat(tier_selected))
        else:
            # Random sampling for medium and low tiers
            n_sample = min(n, len(tier_pool))
            sampled  = tier_pool.sample(n=n_sample, random_state=RANDOM_STATE)
            selected.append(sampled)
            # Print race breakdown of what was sampled
            for g, cnt in sampled["race"].value_counts().items():
                print(f"    {g:40s}: {cnt} sampled")

    selected_df = pd.concat(selected).reset_index(drop=True)

    # Shuffle so gap tier and race order aren't obvious to clinician
    selected_df = selected_df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)
    selected_df["review_id"] = [f"P{i+1:03d}" for i in range(len(selected_df))]

    print(f"\n  Total sampled: {len(selected_df)} patients")
    print(f"  Gap tier breakdown:")
    for tier, cnt in selected_df["gap_tier"].value_counts().items():
        print(f"    {tier}: {cnt}")

    return selected_df


# ─────────────────────────────────────────────────────────────────────────────
# 3. BUILD VISIT TIMELINE PER PATIENT
# ─────────────────────────────────────────────────────────────────────────────
def build_visit_timeline(person_id, visits, measures):
    """Returns year-by-year visit counts and A1c test years."""
    p_visits = visits[visits["person_id"] == person_id].copy()
    p_measures = measures[measures["person_id"] == person_id].copy()

    if len(p_visits) == 0:
        return {}, []

    p_visits = p_visits.dropna(subset=["visit_start_date"])
    p_visits["year"] = p_visits["visit_start_date"].dt.year

    # Visit type mapping
    type_map = {
        "Inpatient Visit":      "inpatient",
        "Outpatient Visit":     "outpatient",
        "Emergency Room Visit": "ER",
    }
    p_visits["visit_type_clean"] = p_visits["visit_concept_name"].map(type_map).fillna("other")

    # Deduplicate same type same day
    p_visits = p_visits.drop_duplicates(
        subset=["year", "visit_type_clean", "visit_start_date"]
    )

    # Year-by-year breakdown
    timeline = {}
    for year, grp in p_visits.groupby("year"):
        counts = grp["visit_type_clean"].value_counts().to_dict()
        timeline[int(year)] = {
            "total":     len(grp),
            "outpatient": counts.get("outpatient", 0),
            "inpatient":  counts.get("inpatient",  0),
            "er":         counts.get("ER",          0),
            "other":      counts.get("other",       0),
        }

    # A1c test dates — count per year and store measurement details
    a1c_years      = []
    a1c_per_year   = {}   # year -> count
    a1c_details    = {}   # year -> list of (concept_name, value, date_str)
    a1c_total      = 0

    if len(p_measures) > 0:
        p_measures = p_measures.dropna(subset=["measurement_date"])
        p_measures["a1c_year"] = p_measures["measurement_date"].dt.year
        a1c_per_year = p_measures.groupby("a1c_year").size().to_dict()
        a1c_years    = sorted(a1c_per_year.keys())
        a1c_total    = len(p_measures)

        for year, grp in p_measures.groupby("a1c_year"):
            details = []
            for _, mrow in grp.iterrows():
                concept = str(mrow.get("measurement_concept_name", "A1c"))
                value   = mrow.get("value_as_number", None)
                date    = mrow["measurement_date"].strftime("%Y-%m-%d")
                value_str = f"{value:.1f}" if pd.notna(value) else "N/A"
                details.append((concept, value_str, date))
            asc_details = sorted(details, key=lambda x: x[2])
            a1c_details[year] = asc_details

    return timeline, a1c_years, a1c_per_year, a1c_details, a1c_total


# ─────────────────────────────────────────────────────────────────────────────
# 4. PARSE DIAGNOSES
# ─────────────────────────────────────────────────────────────────────────────
def parse_diagnoses(person_id, charlson, charlson_timeline):
    """
    Returns list of (condition_name, first_diagnosis_date) tuples and
    Charlson score. Dates come from charlson_scores_per_person_timeline.csv
    which has one row per (patient, condition) with first_diagnosis_date.
    """
    row = charlson[charlson["person_id"] == person_id]
    if len(row) == 0:
        return [], 0

    diag_str = row.iloc[0].get("diag_category_names", "")
    score    = row.iloc[0].get("charlson_score", 0)

    if pd.isna(diag_str) or diag_str == "":
        return [], int(score)

    # Handle both | and ; separators
    diag_str  = str(diag_str).replace(";", "|")
    diag_names = [d.strip() for d in diag_str.split("|") if d.strip()]

    # Look up first_diagnosis_date for each condition from timeline
    p_timeline = charlson_timeline[charlson_timeline["person_id"] == person_id]
    date_lookup = {}
    if len(p_timeline) > 0:
        for _, trow in p_timeline.iterrows():
            name = trow.get("diag_category_name", "")
            date = trow.get("first_diagnosis_date", None)
            if pd.notna(date) and name:
                try:
                    date_lookup[name] = pd.to_datetime(date).strftime("%Y-%m-%d")
                except Exception:
                    date_lookup[name] = str(date)[:10]

    # Build list of (name, date) pairs — sorted by date then name
    diagnoses = []
    for name in diag_names:
        date_str = date_lookup.get(name, "date unknown")
        diagnoses.append((name, date_str))
    diagnoses.sort(key=lambda x: x[1])

    return diagnoses, int(score)


# ─────────────────────────────────────────────────────────────────────────────
# 5. FORMAT PATIENT SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
def format_patient_summary(row, timeline, a1c_years, a1c_per_year,
                           a1c_details, a1c_total, diagnoses, charlson_score):
    """Format a single patient's clinical summary for clinician review."""
    pid      = row["review_id"]
    age      = int(row["age_at_first_adult_visit"]) if "age_at_first_adult_visit" in row else "N/A"
    span     = round(float(row["visit_span_years"]), 1) if "visit_span_years" in row else "N/A"
    a1c_rate = round(float(row["a1c_per_year"]), 3) if "a1c_per_year" in row else "N/A"

    years     = sorted(timeline.keys()) if timeline else []
    obs_start = years[0] if years else "N/A"
    obs_end   = years[-1] if years else "N/A"

    lines = []
    lines.append("=" * 65)
    lines.append(f"PATIENT {pid}")
    lines.append("=" * 65)
    lines.append(f"Age at first visit : {age}")
    lines.append(f"Observation period : {obs_start} – {obs_end}  ({span} years)")
    lines.append(f"Charlson score     : {charlson_score}")
    lines.append("")

    # Diagnoses with first diagnosis date
    lines.append("DIAGNOSES:")
    if diagnoses:
        for name, date_str in diagnoses:
            lines.append(f"  • {name}  (first dx: {date_str})")
    else:
        lines.append("  None recorded")
    lines.append("")

    # Build a lookup: year -> list of diagnosis names first recorded that year
    dx_by_year = {}
    for name, date_str in diagnoses:
        try:
            dx_year = int(date_str[:4])
            dx_by_year.setdefault(dx_year, []).append(name)
        except (ValueError, TypeError):
            pass

    # Visit timeline — show A1c count per year and measurement details
    lines.append("VISIT HISTORY (by year):")
    if timeline:
        for year in years:
            t     = timeline[year]
            parts = []
            if t["outpatient"] > 0: parts.append(f"{t['outpatient']} outpatient")
            if t["inpatient"]  > 0: parts.append(f"{t['inpatient']} inpatient")
            if t["er"]         > 0: parts.append(f"{t['er']} ER")
            if t["other"]      > 0: parts.append(f"{t['other']} other")
            visit_str = ", ".join(parts) if parts else "0 visits"
            n_a1c     = a1c_per_year.get(year, 0)
            if n_a1c == 1:
                a1c_flag = "  ← A1c tested (1 test)"
            elif n_a1c > 1:
                a1c_flag = f"  ← A1c tested ({n_a1c} tests)"
            else:
                a1c_flag = ""
            lines.append(f"  {year}: {t['total']:2d} visits  ({visit_str}){a1c_flag}")
            # A1c measurement details
            for concept, value_str, date in a1c_details.get(year, []):
                lines.append(f"          A1c: {concept}: {value_str}  ({date})")
            # Diagnoses first recorded this year
            for dx_name in dx_by_year.get(year, []):
                lines.append(f"          New dx: {dx_name}")
    else:
        lines.append("  No visit data found")
    lines.append("")

    # A1c summary — use a1c_total not len(a1c_years)
    lines.append("A1c TESTING SUMMARY:")
    lines.append(f"  Total A1c tests    : {a1c_total}")
    lines.append(f"  A1c rate/year      : {a1c_rate}")
    if a1c_years:
        year_detail = ", ".join(
            f"{y} (x{a1c_per_year[y]})" if a1c_per_year.get(y, 1) > 1 else str(y)
            for y in a1c_years
        )
        lines.append(f"  Test years         : {year_detail}")
    else:
        lines.append("  Test years         : None")
    lines.append("")

    # Clinician rating prompt
    lines.append("─" * 65)
    lines.append("CLINICIAN RATING:")
    lines.append("Reviewing this patient's visit history and diagnoses, does")
    lines.append("the A1c testing pattern appear complete? Or do you notice")
    lines.append("gaps where a test would typically have been ordered but is")
    lines.append("not documented?")
    lines.append("")
    lines.append("  1 = Pattern looks complete — no obvious gaps")
    lines.append("  2 = Probably complete — minor uncertainty")
    lines.append("  3 = Uncertain — hard to tell")
    lines.append("  4 = Likely incomplete — gaps are noticeable")
    lines.append("  5 = Clearly incomplete — missing tests are evident")
    lines.append("")
    lines.append(f"  Rating for {pid}: ______")
    lines.append(f"  Notes          : ___________________________")
    lines.append("")
    lines.append("[MODEL OUTPUT — REVEAL AFTER RATING — see chart_review_blinded.csv]")
    lines.append("")

    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# 6. BUILD FULL DATASET
# ─────────────────────────────────────────────────────────────────────────────
def build_review_package(selected_df, visits, measures, charlson, charlson_timeline):
    print("\n" + "=" * 60)
    print(f"Building review package for {len(selected_df)} patients...")

    summaries    = []
    roster_rows  = []
    blinded_rows = []

    for i, row in selected_df.iterrows():
        pid       = str(row["person_id"])
        review_id = row["review_id"]

        timeline, a1c_years, a1c_per_year, a1c_details, a1c_total = build_visit_timeline(
            pid, visits, measures
        )
        diagnoses, chscore = parse_diagnoses(pid, charlson, charlson_timeline)

        summary_text = format_patient_summary(
            row, timeline, a1c_years, a1c_per_year,
            a1c_details, a1c_total, diagnoses, chscore
        )
        summaries.append(summary_text)

        # Roster row — clinical info only (no gap/race)
        years = sorted(timeline.keys()) if timeline else []
        roster_rows.append({
            "review_id":          review_id,
            "age_at_first_visit": int(row.get("age_at_first_adult_visit", 0)),
            "observation_start":  years[0] if years else None,
            "observation_end":    years[-1] if years else None,
            "visit_span_years":   round(float(row.get("visit_span_years", 0)), 1),
            "charlson_score":     chscore,
            "diagnoses":          " | ".join(
                f"{name} ({date_str})" for name, date_str in diagnoses
            ),
            "a1c_count":          a1c_total,
            "a1c_rate_per_year":  round(float(row.get("a1c_per_year", 0)), 3),
            "a1c_test_years":     ", ".join(
                f"{y}(x{a1c_per_year[y]})" if a1c_per_year.get(y, 1) > 1
                else str(y) for y in a1c_years
            ),
            "total_visits":       sum(t["total"] for t in timeline.values()),
        })

        # Blinded row — model output revealed after rating
        blinded_rows.append({
            "review_id":      review_id,
            "person_id":      pid,
            "race":           row.get("race", ""),
            "gender":         row.get("gender", ""),
            "gap_tier":       row.get("gap_tier", ""),
            "gap":            round(float(row.get("gap", 0)), 4),
            "p_hat":          round(float(row.get("p_hat", 0)), 4),
            "gap_percentile": round(float(row.get("gap_percentile", 0)), 1),
        })

        if (i + 1) % 5 == 0 or i == len(selected_df) - 1:
            print(f"  Processed {i + 1}/{len(selected_df)} patients...")

    return summaries, pd.DataFrame(roster_rows), pd.DataFrame(blinded_rows)


# ─────────────────────────────────────────────────────────────────────────────
# 7. SAVE OUTPUTS
# ─────────────────────────────────────────────────────────────────────────────
def save_outputs(summaries, roster_df, blinded_df):
    print("\n" + "=" * 60)
    print("Saving outputs...")

    # Full formatted text for clinician
    txt_path = f"{OUTPUT_DIR}/chart_review_summary.txt"
    header   = "\n".join([
        "=" * 65,
        "CHART REVIEW — A1c Documentation Gap Analysis",
        "=" * 65,
        "",
        "INSTRUCTIONS:",
        "Review each patient's visit history and diagnoses and rate",
        "whether the A1c testing pattern appears complete.",
        "Do NOT consult the blinded model output until after rating.",
        "Focus on the actual visit timeline — do the documented A1c",
        "tests seem consistent with what you would expect given the",
        "patient's visit frequency and clinical profile?",
        "",
        "RATING SCALE:",
        "  1 = Pattern looks complete — no obvious gaps",
        "  2 = Probably complete — minor uncertainty",
        "  3 = Uncertain — hard to tell",
        "  4 = Likely incomplete — gaps are noticeable",
        "  5 = Clearly incomplete — missing tests are evident",
        "",
        f"Total patients: {len(summaries)}",
        f"Generated: {datetime.now().strftime('%Y-%m-%d')}",
        "",
    ])

    with open(txt_path, "w") as f:
        f.write(header)
        f.write("\n\n".join(summaries))
    print(f"  ✓ chart_review_summary.txt  ({len(summaries)} patients)")

    # Clinical data CSV
    csv_path = f"{OUTPUT_DIR}/chart_review_roster.csv"
    roster_df.to_csv(csv_path, index=False)
    print(f"  ✓ chart_review_roster.csv")

    # Blinded model output CSV
    blind_path = f"{OUTPUT_DIR}/chart_review_blinded.csv"
    blinded_df.to_csv(blind_path, index=False)
    print(f"  ✓ chart_review_blinded.csv  (reveal after rating)")

    print(f"\n  Output directory: {OUTPUT_DIR}/")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    roster, results, visits, measures, charlson, charlson_timeline, patients = load_data()
    selected_df = sample_patients(results)
    summaries, roster_df, blinded_df = build_review_package(
        selected_df, visits, measures, charlson, charlson_timeline
    )
    save_outputs(summaries, roster_df, blinded_df)

    print(f"\n{'=' * 60}")
    print(f"✓ Chart review package complete")
    print(f"  {len(summaries)} patient summaries generated")
    print(f"\n  Files:")
    print(f"  chart_review_summary.txt  — give to clinician for rating")
    print(f"  chart_review_roster.csv   — clinical data table")
    print(f"  chart_review_blinded.csv  — reveal after clinician ratings")


if __name__ == "__main__":
    main()