"""
knn_df_creation.py — Feature Encoding and Standardization
==========================================================
Pipeline position: STEP 2 of 6

Reads patient_summary.csv and produces two feature matrices:
  - knn_df_unstandardized.csv  — all encoded columns, unscaled
                                  (used by knn_analysis.py for demographic labels)
  - knn_df.csv                 — model-ready, standardized, features excluded
                                  per FEATURES_TO_EXCLUDE (used by all model scripts)

Processing steps:
  1. Filter patients with implausible visit dates
  2. One-hot encode race and gender
  3. One-hot encode Charlson diagnoses
  4. Save unstandardized version (all columns retained)
  5. Drop metadata, target, and excluded feature columns
  6. Standardize continuous features (StandardScaler)
  7. Save model-ready version

Feature space is controlled by FEATURES_TO_EXCLUDE below.
Demographics are always retained in knn_df_unstandardized.csv so
knn_analysis.py can reconstruct subgroup labels independently of
what features are in the model.

Inputs:
  interim/patient_summary.csv

Outputs:
  interim/knn_df_unstandardized.csv   <- demographic labels source
  interim/knn_df.csv                  <- model feature matrix
  flagged_for_filtering/removed_garbage_visit_dates.csv
"""

import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import StandardScaler

# ── Feature Space Config ──────────────────────────────────────────────────────
# Columns excluded from the KNN model feature space after one-hot encoding.
# knn_df_unstandardized.csv always retains ALL columns regardless of this list
# so knn_analysis.py can read demographic labels independently.
#
# To run with full feature space : set FEATURES_TO_EXCLUDE = []
# To run without demographics    : leave as-is (current — unconfounded analysis)
#
FEATURES_TO_EXCLUDE = [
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
    # Diagnosis — near-zero variance (positive rate < 1%)
    "aids",
]
# ─────────────────────────────────────────────────────────────────────────────


# ─────────────────────────────────────────────────────────────────────────────
# 1. DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────
def read_data():
    return pd.read_csv("interim/patient_summary.csv")


# ─────────────────────────────────────────────────────────────────────────────
# 2. DATA QUALITY FILTER
# ─────────────────────────────────────────────────────────────────────────────
def filter_garbage_visit_date_patients(knn_df):
    """
    Remove patients with implausible visit dates:
      - Any date before 2000-01-01 (likely data entry errors)
      - Visit span > 20 years (likely patient linking errors)
    Removed patients exported to flagged_for_filtering/.
    """
    first = pd.to_datetime(knn_df["first_visit_date"], errors="coerce")
    last  = pd.to_datetime(knn_df["last_visit_date"],  errors="coerce")
    span  = (last - first).dt.days / 365.25

    min_valid_date = pd.Timestamp("2000-01-01")
    garbage = knn_df[
        (first < min_valid_date) |
        (last  < min_valid_date) |
        (span  > 20)
    ].copy()

    if len(garbage) > 0:
        garbage["visit_span_years"]        = span[garbage.index]
        garbage["first_visit_date_parsed"] = first[garbage.index]
        garbage["last_visit_date_parsed"]  = last[garbage.index]
        garbage.to_csv(
            "flagged_for_filtering/removed_garbage_visit_dates.csv", index=False
        )
        print(f"  Removed {len(garbage):,} patients with implausible visit dates")
        print(f"    first_visit range: {first[garbage.index].min()} -> "
              f"{first[garbage.index].max()}")
        print(f"    last_visit range : {last[garbage.index].min()} -> "
              f"{last[garbage.index].max()}")
        print(f"    span range       : {span[garbage.index].min():.1f} -> "
              f"{span[garbage.index].max():.1f} years")
    else:
        print("  No implausible visit date patients found.")

    return knn_df[~knn_df.index.isin(garbage.index)].reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
# 3. FEATURE ENCODING
# ─────────────────────────────────────────────────────────────────────────────
def one_hot_encode_race_gender(knn_df):
    """One-hot encode race and gender. Standardizes missing values to Unknown."""
    for col in ["gender_concept_name", "race_concept_name"]:
        knn_df[col] = knn_df[col].replace(
            {"No matching concept": "Unknown", None: "Unknown"}
        )
    knn_df = pd.get_dummies(
        knn_df,
        columns=["gender_concept_name", "race_concept_name"],
        dummy_na=False,
        dtype=int,
    )
    return knn_df


def one_hot_encode_diagnoses(knn_df):
    """
    One-hot encode Charlson comorbidity conditions from pipe-delimited string.
    Column names are snake_cased versions of condition names.
    diag_category_names column dropped after encoding.
    """
    diag_category_names = [
        "Myocardial infarction", "Congestive heart failure",
        "Peripheral vascular disease", "Cerebrovascular disease",
        "Dementia", "Chronic pulmonary disease", "Rheumatologic disease",
        "Peptic ulcer disease", "Mild liver disease",
        "Diabetes (mild to moderate)", "Diabetes with chronic complications",
        "Hemoplegia or paralegia", "Renal disease", "Any malignancy",
        "Moderate to severe liver disease", "Metastatic solid tumor", "AIDS",
    ]

    def parse_diagnoses(diag_string):
        if pd.isna(diag_string) or diag_string == "":
            return []
        return [d.strip() for d in diag_string.split("|")]

    for diag in diag_category_names:
        col_name = diag.lower().replace(" ", "_").replace("(", "").replace(")", "")
        knn_df[col_name] = knn_df["diag_category_names"].apply(
            lambda x: 1 if diag in parse_diagnoses(x) else 0
        )

    knn_df = knn_df.drop(columns=["diag_category_names"])
    return knn_df


# ─────────────────────────────────────────────────────────────────────────────
# 4. LOG TRANSFORM VISIT RATES
# ─────────────────────────────────────────────────────────────────────────────
LOG_VISIT_COLS = [
    "inpatient_visits_per_active_year",
    "outpatient_visits_per_active_year",
    "er_visits_per_active_year",
]

def log_transform_visit_rates(knn_df):
    """
    Apply log1p transform to visit rate features.
    log1p(x) = log(1 + x) handles zero-visit patients cleanly.
    Applied before writing knn_df_unstandardized.csv so all downstream
    steps (feature_diagnostics, knn_analysis) use the transformed space.
    Original rates are preserved in patient_summary.csv for interpretability.
    """
    present = [c for c in LOG_VISIT_COLS if c in knn_df.columns]
    for c in present:
        before_mean   = knn_df[c].mean()
        before_skew   = knn_df[c].skew()
        knn_df[c]     = np.log1p(knn_df[c])
        after_mean    = knn_df[c].mean()
        after_skew    = knn_df[c].skew()
        print(f"  log1p({c})")
        print(f"    skew  {before_skew:+.3f} → {after_skew:+.3f}")
        print(f"    mean  {before_mean:.4f} → {after_mean:.4f}")

    missing = [c for c in LOG_VISIT_COLS if c not in knn_df.columns]
    if missing:
        print(f"  ⚠ Not found (skipped): {missing}")

    return knn_df


# ─────────────────────────────────────────────────────────────────────────────
# 5. FEATURE SELECTION AND STANDARDIZATION
# ─────────────────────────────────────────────────────────────────────────────
def drop_columns(knn_df):
    """
    Drop metadata, target columns, and analytical exclusions.
    Metadata/target columns are never model features.
    Analytical exclusions are controlled by FEATURES_TO_EXCLUDE above.
    """
    always_drop = [
        "person_id", "birth_datetime", "ethnicity_concept_name",
        "death_date", "first_visit_date", "first_visit", "last_visit", "last_visit_date",
        "a1c_count", "a1c_per_year",
    ]
    knn_df = knn_df.drop(columns=[c for c in always_drop if c in knn_df.columns])

    excluded = [c for c in FEATURES_TO_EXCLUDE if c in knn_df.columns]
    missing  = [c for c in FEATURES_TO_EXCLUDE if c not in knn_df.columns]

    if excluded:
        knn_df = knn_df.drop(columns=excluded)
        print(f"  Feature exclusions: {len(excluded)} columns removed from model space")
        for c in excluded:
            print(f"    - {c}")
    if missing:
        print(f"  Warning: {len(missing)} FEATURES_TO_EXCLUDE not found in df:")
        for c in missing:
            print(f"    ? {c}")
    if not excluded and not missing:
        print("  No feature exclusions — full encoded feature space used.")

    return knn_df


def standardize_features(knn_df):
    """
    Apply StandardScaler to continuous features only.
    Binary (one-hot) columns and non-numeric columns are left as-is.
    """
    # Exclude non-numeric columns (dates, strings) explicitly
    non_numeric = [c for c in knn_df.columns
                   if not pd.api.types.is_numeric_dtype(knn_df[c])]
    numeric_cols    = [c for c in knn_df.columns if c not in non_numeric]
    one_hot_cols    = [c for c in numeric_cols
                       if knn_df[c].dropna().isin([0, 1]).all()]
    continuous_cols = [c for c in numeric_cols if c not in one_hot_cols]

    scaler = StandardScaler()
    knn_df[continuous_cols] = scaler.fit_transform(knn_df[continuous_cols])

    print(f"  Standardized {len(continuous_cols)} continuous features")
    print(f"  Left {len(one_hot_cols)} binary features unscaled")
    if non_numeric:
        print(f"  Skipped {len(non_numeric)} non-numeric columns: {non_numeric}")
    return knn_df


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    os.makedirs("interim",               exist_ok=True)
    os.makedirs("flagged_for_filtering", exist_ok=True)

    print("=" * 60)
    print("Step 1 — Loading data...")
    knn_df = read_data()
    print(f"  Loaded {len(knn_df):,} patients x {knn_df.shape[1]} columns")

    print("\n" + "=" * 60)
    print("Step 2 — Filtering implausible visit dates...")
    knn_df = filter_garbage_visit_date_patients(knn_df)

    print("\n" + "=" * 60)
    print("Step 3 — Encoding features...")
    knn_df = one_hot_encode_race_gender(knn_df)
    knn_df = one_hot_encode_diagnoses(knn_df)

    print("\n" + "=" * 60)
    print("Step 3b — Log-transforming visit rate features...")
    knn_df = log_transform_visit_rates(knn_df)

    # Drop date columns before writing — they are metadata not features
    # birth_datetime, first_visit_date, last_visit_date are string/date columns
    # that cause downstream float conversion errors if left in the CSV
    date_cols = ["birth_datetime", "first_visit_date", "last_visit_date", "death_date"]
    to_drop = [c for c in date_cols if c in knn_df.columns]
    if to_drop:
        knn_df = knn_df.drop(columns=to_drop)
        print(f"  Dropped date columns before CSV write: {to_drop}")

    knn_df.to_csv("interim/knn_df_unstandardized.csv", index=False)
    print(f"  knn_df_unstandardized.csv  "
          f"({len(knn_df):,} patients x {knn_df.shape[1]} columns)")

    print("\n" + "=" * 60)
    print("Step 4 — Dropping excluded columns...")
    knn_df = drop_columns(knn_df)

    print("\n" + "=" * 60)
    print("Step 5 — Standardizing features...")
    knn_df = standardize_features(knn_df)

    knn_df.to_csv("interim/knn_df.csv", index=False)
    print(f"  knn_df.csv  "
          f"({len(knn_df):,} patients x {knn_df.shape[1]} features)")

    print("\n" + "=" * 60)
    print(f"knn_df_creation complete")
    print(f"  interim/knn_df_unstandardized.csv  — demographic label source")
    print(f"  interim/knn_df.csv                 — model feature matrix")
    print(f"  Next step: feature_diagnostics.py")


if __name__ == "__main__":
    main()