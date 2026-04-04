"""
patient_df_creation.py — Cohort Definition and Feature Construction
====================================================================
Pipeline position: STEP 1 of 6

Reads raw OMOP tables and builds the patient-level summary used by
all downstream scripts. Applies cohort inclusion filters, computes
visit features, A1c testing rates, and merges Charlson comorbidity
scores.

Inputs (raw_data_tables/):
  patient_selection.csv          — demographics and death date
  visit_data.csv                 — visit occurrences per patient
  measurement_data.csv           — A1c measurements per patient
  charlson_scores_per_person.csv — Charlson scores (from charlson_scoring.R)

Cohort filters applied:
  1. Has birth_datetime
  2. Has at least one recorded visit
  3. Visit span (last − first visit) >= 1 year
  4. Age >= 18 at first visit

Flagged patients exported to flagged_for_filtering/:
  removed_no_visit_history.csv   — no visits found
  removed_short_visit_span.csv   — visit span < 1 year
  flagged_death_before_visit.csv — death date before last visit (not removed)

Output:
  interim/patient_summary.csv
"""

import pandas as pd
import numpy as np

# ── Config ────────────────────────────────────────────────────────────────────
MIN_VISIT_SPAN_YEARS = 1


# ─────────────────────────────────────────────────────────────────────────────
# 1. DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────
def read_data():
    charlson_data     = pd.read_csv("raw_data_tables/charlson_scores_per_person.csv")
    measurement_data  = pd.read_csv("raw_data_tables/measurement_data.csv")
    patient_selection = pd.read_csv("raw_data_tables/patient_selection.csv")
    visit_data        = pd.read_csv("raw_data_tables/visit_data.csv")
    return charlson_data, measurement_data, patient_selection, visit_data


def get_table_info(charlson_data, measurement_data, patient_selection, visit_data):
    """Print shape and dtypes for each input table — for debugging."""
    for name, df in {
        "charlson_data":     charlson_data,
        "measurement_data":  measurement_data,
        "patient_selection": patient_selection,
        "visit_data":        visit_data,
    }.items():
        print(f"\n{'='*40}")
        print(f"{name}: {df.shape[0]} rows x {df.shape[1]} cols")
        print(df.dtypes)


# ─────────────────────────────────────────────────────────────────────────────
# 2. DATE PARSING
# ─────────────────────────────────────────────────────────────────────────────
def parse_dates(charlson_data, measurement_data, patient_selection, visit_data):
    """Convert all date columns to timezone-naive datetime."""
    def to_date(series):
        return pd.to_datetime(series, utc=True).dt.tz_localize(None)

    measurement_data["measurement_date"]     = to_date(measurement_data["measurement_date"])
    measurement_data["measurement_datetime"] = to_date(measurement_data["measurement_datetime"])
    measurement_data["first_visit_date"]     = to_date(measurement_data["first_visit_date"])
    measurement_data["last_visit_date"]      = to_date(measurement_data["last_visit_date"])

    patient_selection["birth_datetime"] = to_date(patient_selection["birth_datetime"])
    patient_selection["death_date"]     = to_date(patient_selection["death_date"])

    visit_data["visit_start_date"] = to_date(visit_data["visit_start_date"])
    visit_data["visit_end_date"]   = to_date(visit_data["visit_end_date"])
    visit_data["first_visit_date"] = to_date(visit_data["first_visit_date"])
    visit_data["last_visit_date"]  = to_date(visit_data["last_visit_date"])

    return charlson_data, measurement_data, patient_selection, visit_data


# ─────────────────────────────────────────────────────────────────────────────
# 3. COHORT DEFINITION
# ─────────────────────────────────────────────────────────────────────────────
def build_patient_summary(patient_selection, visit_data):
    """
    Apply inclusion filters and compute visit span and age.
    Filters (in order):
      1. Must have birth_datetime
      2. Must have visit history
      3. Visit span >= MIN_VISIT_SPAN_YEARS
      4. Age >= 18 at first visit
    """

    # Filter 1: Must have birth_datetime
    before = len(patient_selection)
    patient_selection = patient_selection.dropna(subset=["birth_datetime"])
    print(f"Removed {before - len(patient_selection):,} patients without birth_datetime")

    # Merge first/last visit dates (one row per patient)
    visit_start_end_date = visit_data.drop_duplicates(subset="person_id")[
        ["person_id", "first_visit_date", "last_visit_date"]
    ]
    patient_summary = patient_selection.merge(
        visit_start_end_date, on="person_id", how="left"
    )

    # Filter 2: Must have visit history
    before = len(patient_summary)
    no_visit_history = patient_summary[
        patient_summary["first_visit_date"].isna() |
        patient_summary["last_visit_date"].isna()
    ]
    no_visit_history.to_csv(
        "flagged_for_filtering/removed_no_visit_history.csv", index=False
    )
    patient_summary = patient_summary.dropna(
        subset=["first_visit_date", "last_visit_date"]
    )
    print(f"Removed {before - len(patient_summary):,} patients without visit history "
          f"-> removed_no_visit_history.csv")

    # Compute visit span
    patient_summary["visit_span_years"] = (
        (patient_summary["last_visit_date"] - patient_summary["first_visit_date"]).dt.days
        / 365.25
    )

    # Filter 3: Visit span >= MIN_VISIT_SPAN_YEARS
    # Short windows produce extreme annualized rates that are data artifacts
    before = len(patient_summary)
    short_span = patient_summary[
        patient_summary["visit_span_years"] < MIN_VISIT_SPAN_YEARS
    ]
    short_span.to_csv(
        "flagged_for_filtering/removed_short_visit_span.csv", index=False
    )
    patient_summary = patient_summary[
        patient_summary["visit_span_years"] >= MIN_VISIT_SPAN_YEARS
    ]
    print(f"Removed {before - len(patient_summary):,} patients with visit span "
          f"< {MIN_VISIT_SPAN_YEARS} year ({(before - len(patient_summary)) / before:.1%}) "
          f"-> removed_short_visit_span.csv")
    print(f"  Visit span — min: {patient_summary['visit_span_years'].min():.2f}  "
          f"median: {patient_summary['visit_span_years'].median():.2f}  "
          f"max: {patient_summary['visit_span_years'].max():.2f} years")

    # Flag: death date before last visit (not removed — data quality note)
    death_before_visit = patient_summary[
        patient_summary["death_date"].notna() &
        (patient_summary["death_date"] < patient_summary["last_visit_date"])
    ]
    death_before_visit.to_csv(
        "flagged_for_filtering/flagged_death_before_visit.csv", index=False
    )
    print(f"  Flagged {len(death_before_visit):,} patients with death_date before "
          f"last_visit_date -> flagged_death_before_visit.csv")

    # Compute age at first adult visit
    patient_summary["age_at_first_adult_visit"] = (
        (patient_summary["first_visit_date"] - patient_summary["birth_datetime"]).dt.days
        / 365.25
    ).astype(int)

    # Filter 4: Age >= 18 at first visit — adult cohort only
    before = len(patient_summary)
    patient_summary = patient_summary[
        patient_summary["age_at_first_adult_visit"] >= 18
    ]
    print(f"Removed {before - len(patient_summary):,} patients under 18 at first visit")

    print(f"\nFinal cohort: {len(patient_summary):,} patients")
    return patient_summary


# ─────────────────────────────────────────────────────────────────────────────
# 4. VISIT FEATURES
# ─────────────────────────────────────────────────────────────────────────────
def add_visit_features(patient_summary, visit_data):
    """
    Compute annualized visit counts by type per patient.
    Deduplicates same visit type on same day before counting.
    Normalizes by visit_span_years (already computed in build_patient_summary).
    """
    visit_span_years = patient_summary.set_index("person_id")["visit_span_years"]

    visit_counts = (
        visit_data.drop_duplicates(
            subset=["person_id", "visit_concept_name", "visit_start_date"]
        )
        .groupby(["person_id", "visit_concept_name"])
        .size()
        .unstack(fill_value=0)
    )

    inpatient  = visit_counts.get("Inpatient Visit",      pd.Series(0, index=visit_counts.index))
    outpatient = visit_counts.get("Outpatient Visit",     pd.Series(0, index=visit_counts.index))
    er         = visit_counts.get("Emergency Room Visit", pd.Series(0, index=visit_counts.index))

    visit_counts = pd.DataFrame({
        "inpatient_visits":  inpatient,
        "outpatient_visits": outpatient,
        "er_visits":         er,
        "total_visits":      visit_counts.sum(axis=1),
    })

    # Normalize by visit span — all patients have span >= 1 year so no edge cases
    visit_counts = visit_counts.divide(visit_span_years, axis=0).fillna(0)
    visit_counts = visit_counts.rename(columns={
        "inpatient_visits":  "inpatient_visits_per_active_year",
        "outpatient_visits": "outpatient_visits_per_active_year",
        "er_visits":         "er_visits_per_active_year",
        "total_visits":      "total_visits_per_active_year",
    })

    patient_summary = patient_summary.merge(
        visit_counts.reset_index(), on="person_id", how="left"
    )
    patient_summary[
        ["inpatient_visits_per_active_year", "outpatient_visits_per_active_year",
         "er_visits_per_active_year", "total_visits_per_active_year"]
    ] = patient_summary[
        ["inpatient_visits_per_active_year", "outpatient_visits_per_active_year",
         "er_visits_per_active_year", "total_visits_per_active_year"]
    ].fillna(0)

    return patient_summary


# ─────────────────────────────────────────────────────────────────────────────
# 5. A1c MEASUREMENT FEATURES
# ─────────────────────────────────────────────────────────────────────────────
def add_measurement_features(patient_summary, measurement_data):
    """
    Compute total A1c test count and annualized rate per patient.
    Rate = a1c_count / visit_span_years (the outcome variable for KNN).
    """
    a1c_counts = (
        measurement_data.groupby("person_id")["measurement_id"]
        .count()
        .rename("a1c_count")
        .reset_index()
    )

    patient_summary = patient_summary.merge(a1c_counts, on="person_id", how="left")
    patient_summary["a1c_count"] = patient_summary["a1c_count"].fillna(0).astype(int)

    # Normalize by visit span
    patient_summary["a1c_per_year"] = (
        patient_summary["a1c_count"] /
        patient_summary["visit_span_years"].replace(0, np.nan)
    ).fillna(0)

    # Summary stats
    n_total    = len(patient_summary)
    n_with_a1c = (patient_summary["a1c_count"] > 0).sum()
    tested     = patient_summary[patient_summary["a1c_count"] > 0]

    print(f"  Patients with any A1c in raw data : {measurement_data['person_id'].nunique():,}")
    print(f"  Patients with A1c in cohort        : {n_with_a1c:,}  ({n_with_a1c/n_total:.1%})")
    print(f"  Patients with zero A1c             : {n_total - n_with_a1c:,}  "
          f"({(n_total - n_with_a1c)/n_total:.1%})")
    print(f"  Mean A1c/year (full cohort)        : {patient_summary['a1c_per_year'].mean():.3f}")
    print(f"  Mean A1c/year (among tested only)  : {tested['a1c_per_year'].mean():.3f}")
    print(f"  Median A1c/year (full cohort)      : {patient_summary['a1c_per_year'].median():.3f}")

    return patient_summary


# ─────────────────────────────────────────────────────────────────────────────
# 6. CHARLSON FEATURES
# ─────────────────────────────────────────────────────────────────────────────
def add_charlson_features(patient_summary, charlson_data):
    """
    Merge Charlson comorbidity score and diagnosis category names.
    charlson_data produced by charlson_scoring.R — see that script for
    scoring methodology and exclusion rules.
    Separator standardized from ';' to '|' for consistency with downstream parsing.
    """
    patient_summary = patient_summary.merge(charlson_data, on="person_id", how="left")
    patient_summary["diag_category_names"] = (
        patient_summary["diag_category_names"].str.replace(";", "|")
    )
    return patient_summary


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    import os
    os.makedirs("interim",               exist_ok=True)
    os.makedirs("flagged_for_filtering", exist_ok=True)

    print("=" * 60)
    print("Step 1 — patient_df_creation.py")
    print("=" * 60)

    charlson_data, measurement_data, patient_selection, visit_data = read_data()

    charlson_data, measurement_data, patient_selection, visit_data = parse_dates(
        charlson_data, measurement_data, patient_selection, visit_data
    )

    print("\n--- Cohort filters ---")
    patient_summary = build_patient_summary(patient_selection, visit_data)

    print("\n--- Visit features ---")
    patient_summary = add_visit_features(patient_summary, visit_data)

    print("\n--- A1c measurement features ---")
    patient_summary = add_measurement_features(patient_summary, measurement_data)

    print("\n--- Charlson features ---")
    patient_summary = add_charlson_features(patient_summary, charlson_data)

    patient_summary.to_csv("interim/patient_summary.csv", index=False)

    print(f"\n✓ patient_summary.csv written  ({len(patient_summary):,} patients  "
          f"x {patient_summary.shape[1]} columns)")
    print("  Next step: run knn_df_creation.py")


if __name__ == "__main__":
    main()