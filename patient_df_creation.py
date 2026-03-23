import pandas as pd
import numpy as np

MIN_VISIT_SPAN_YEARS = 1

def read_data():
    charlson_data = pd.read_csv("raw_data_tables/charlson_scores_per_person.csv")
    measurement_data = pd.read_csv("raw_data_tables/measurement_data.csv")
    patient_selection = pd.read_csv("raw_data_tables/patient_selection.csv")
    visit_data = pd.read_csv("raw_data_tables/visit_data.csv")
    return charlson_data, measurement_data, patient_selection, visit_data

def get_table_info(charlson_data, measurement_data, patient_selection, visit_data):
    for name, df in {
        "charlson_data": charlson_data,
        "measurement_data": measurement_data,
        "patient_selection": patient_selection,
        "visit_data": visit_data
    }.items():
        print(f"\n{'='*40}")
        print(f"{name}: {df.shape[0]} rows x {df.shape[1]} cols")
        print(df.dtypes)

def parse_dates(charlson_data, measurement_data, patient_selection, visit_data):
    def to_date(series):
        return pd.to_datetime(series, utc=True).dt.tz_localize(None)


    measurement_data["measurement_date"]     = to_date(measurement_data["measurement_date"])
    measurement_data["measurement_datetime"] = to_date(measurement_data["measurement_datetime"])
    measurement_data["first_visit_date"]      = to_date(measurement_data["first_visit_date"])
    measurement_data["last_visit_date"]      = to_date(measurement_data["last_visit_date"])

    patient_selection["birth_datetime"] = to_date(patient_selection["birth_datetime"])
    patient_selection["death_date"]     = to_date(patient_selection["death_date"])

    visit_data["visit_start_date"] = to_date(visit_data["visit_start_date"])
    visit_data["visit_end_date"]   = to_date(visit_data["visit_end_date"])
    visit_data["first_visit_date"] = to_date(visit_data["first_visit_date"])
    visit_data["last_visit_date"] = to_date(visit_data["last_visit_date"])

    return charlson_data, measurement_data, patient_selection, visit_data


def build_patient_summary(patient_selection, visit_data):
    # Need birth_datetime for age_at_index
    before = len(patient_selection)
    patient_selection = patient_selection.dropna(subset=["birth_datetime"])
    after = len(patient_selection)
    print(f"Removed {before - after} patients without birth_datetime")

    visit_start_end_date = visit_data.drop_duplicates(subset="person_id")[
        ["person_id", "first_visit_date", "last_visit_date"]
    ]

    patient_summary = patient_selection.merge(
        visit_start_end_date, on="person_id", how="left"
    )

    # Remove patients with no visit history at all
    before = len(patient_summary)
    no_visit_history = patient_summary[
        patient_summary["first_visit_date"].isna() |
        patient_summary["last_visit_date"].isna()
    ]
    no_visit_history.to_csv(
        "flagged_for_filtering/removed_no_visit_history.csv", index=False
    )
    patient_summary = patient_summary.dropna(subset=["first_visit_date", "last_visit_date"])
    after = len(patient_summary)
    print(
        f"Removed {before - after} patients without any visit history "
        f"-> exported to removed_no_visit_history.csv"
    )

    # Remove patients with insufficient visit history for meaningful annualized rates
    # Short observation windows (days to weeks) produce extreme annualized values that
    # are data artifacts rather than clinical patterns.
    patient_summary["visit_span_years"] = (
        (patient_summary["last_visit_date"] - patient_summary["first_visit_date"]).dt.days
        / 365.25
    )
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
    after = len(patient_summary)
    print(
        f"Removed {before - after} patients with visit span < {MIN_VISIT_SPAN_YEARS} year "
        f"({(before - after) / before:.1%} of cohort) "
        f"-> exported to removed_short_visit_span.csv"
    )
    print(
        f"  Visit span after filter — "
        f"min: {patient_summary['visit_span_years'].min():.2f}  "
        f"median: {patient_summary['visit_span_years'].median():.2f}  "
        f"max: {patient_summary['visit_span_years'].max():.2f} years"
    )

    # Some patients have death_date before their latest visit -> flag for review
    death_before_visit = patient_summary[
        patient_summary["death_date"].notna() &
        (patient_summary["death_date"] < patient_summary["last_visit_date"])
    ]
    death_before_visit.to_csv(
        "flagged_for_filtering/flagged_death_before_visit.csv", index=False
    )
    print(
        f"  → Flagged {len(death_before_visit)} patients with death_date before "
        f"last_visit_date -> flagged_death_before_visit.csv"
    )

    patient_summary["age_at_first_adult_visit"] = (
        (patient_summary["first_visit_date"] - patient_summary["birth_datetime"]).dt.days
        / 365.25
    ).astype(int)

    # Filter out patients who were under 18 at first visit -> adult cohort only
    before = len(patient_summary)
    patient_summary = patient_summary[
        patient_summary["age_at_first_adult_visit"] >= 18
    ]
    after = len(patient_summary)
    print(f"Removed {before - after} patients who were under 18 at first visit")

    print(f"\nFinal cohort: {len(patient_summary):,} patients")
    return patient_summary


def add_visit_features(patient_summary, visit_data):
    # All patients guaranteed >= MIN_VISIT_SPAN_YEARS by build_patient_summary,

    # visit_span_years already computed in build_patient_summary; retrieve it
    visit_span_years = patient_summary.set_index("person_id")["visit_span_years"]

    # Count visits by type per person — deduplicate same type on same day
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
    visit_counts = visit_counts.divide(visit_span_years, axis=0)
    visit_counts = visit_counts.fillna(0)

    # visit_span_years already on patient_summary from build_patient_summary — don't add it
    # again or the merge creates visit_span_years_x / visit_span_years_y duplicates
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



def add_measurement_features(patient_summary, measurement_data):
    print(f"Patients with any A1c measurement: {measurement_data['person_id'].nunique()}")

    a1c_counts = (
        measurement_data.groupby("person_id")["measurement_id"]
        .count()
        .rename("a1c_count")
        .reset_index()
    )

    patient_summary = patient_summary.merge(a1c_counts, on="person_id", how="left")
    patient_summary["a1c_count"] = patient_summary["a1c_count"].fillna(0).astype(int)

    # Normalize by observation opportunity
    patient_summary["a1c_per_year"] = (
        patient_summary["a1c_count"] / patient_summary["visit_span_years"].replace(0, np.nan)
    ).fillna(0)
    
    num_with_a1c = (patient_summary["a1c_count"] > 0).sum()
    print(f"Patients with A1c in cohort: {num_with_a1c}")
    print(f"Pct with A1c: {num_with_a1c / len(patient_summary):.2%}")
    print(f"Mean A1c tests/year (among tested): {patient_summary[patient_summary['a1c_count'] > 0]['a1c_per_year'].mean():.2f}")

    return patient_summary

def add_charlson_features(patient_summary, charlson_data):
    # Keep score and diagnosis list per person
    patient_summary = patient_summary.merge(charlson_data, on="person_id", how="left")
    patient_summary["diag_category_names"] = patient_summary["diag_category_names"].str.replace(";", "|")
    return patient_summary



charlson_data, measurement_data, patient_selection, visit_data = read_data()
#get_table_info(charlson_data, measurement_data, observation_data, patient_selection, visit_data) 
charlson_data, measurement_data, patient_selection, visit_data = parse_dates(
     charlson_data, measurement_data, patient_selection, visit_data
)
patient_summary = build_patient_summary(patient_selection, visit_data)
patient_summary = add_visit_features(patient_summary, visit_data)
patient_summary = add_measurement_features(patient_summary, measurement_data)
patient_summary = add_charlson_features(patient_summary, charlson_data)
patient_summary.to_csv("patient_summary/patient_summary.csv", index=False)
 
