import pandas as pd
from sklearn.preprocessing import StandardScaler
import numpy as np
import os

def read_data():
    return pd.read_csv("patient_summary/patient_summary.csv")

def filter_garbage_visit_date_patients(knn_df):
    os.makedirs("flagged_for_filtering", exist_ok=True)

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
        garbage["visit_span_years"]  = span[garbage.index]
        garbage["first_visit_date_parsed"] = first[garbage.index]
        garbage["last_visit_date_parsed"]  = last[garbage.index]
        garbage.to_csv("flagged_for_filtering/removed_garbage_visit_dates.csv", index=False)
        print(f"Removed {len(garbage)} patients with implausible visit dates")
        print(f"  first_visit_date range: {first[garbage.index].min()} → {first[garbage.index].max()}")
        print(f"  last_visit_date range:  {last[garbage.index].min()} → {last[garbage.index].max()}")
        print(f"  visit_span_years range: {span[garbage.index].min():.1f} → {span[garbage.index].max():.1f}")
    else:
        print("No garbage visit date patients found.")

    knn_df = knn_df[~knn_df.index.isin(garbage.index)].reset_index(drop=True)
    return knn_df


def get_race_gender_variable_options(knn_df):
    results = []
    for col in ["gender_concept_name", "race_concept_name"]:
        counts = knn_df[col].value_counts().reset_index()
        counts.columns = ["value", "count"]
        counts["column"] = col
        results.append(counts)
    
    output = pd.concat(results, ignore_index=True)[["column", "value", "count"]]
    output.to_csv("EDA/categorical_variable_options.csv", index=False)


def one_hot_encode_race_gender(knn_df):
    for col in ["gender_concept_name", "race_concept_name"]:
        knn_df[col] = knn_df[col].replace(
            {"No matching concept": "Unknown", None: "Unknown"}
        )
    
    knn_df = pd.get_dummies(
        knn_df,
        columns=["gender_concept_name", "race_concept_name"],
        dummy_na=False,
        dtype=int
    )
    return knn_df 

def one_hot_encode_diagnoses(knn_df):
    diag_category_names = [
    "Myocardial infarction", "Congestive heart failure", "Peripheral vascular disease",
    "Cerebrovascular disease", "Dementia", "Chronic pulmonary disease",
    "Rheumatologic disease", "Peptic ulcer disease", "Mild liver disease",
    "Diabetes (mild to moderate)", "Diabetes with chronic complications",
    "Hemoplegia or paralegia", "Renal disease", "Any malignancy",
    "Moderate to severe liver disease", "Metastatic solid tumor", "AIDS"
    ]

    def parse_diagnoses(diag_string):
        if pd.isna(diag_string) or diag_string == '':
            return []
        return [d.strip() for d in diag_string.split('|')]

    for diag in diag_category_names:
        col_name = diag.lower().replace(' ', '_').replace('(', '').replace(')', '')
        knn_df[col_name] = knn_df['diag_category_names'].apply(
            lambda x: 1 if diag in parse_diagnoses(x) else 0
        )
    
    knn_df = knn_df.drop(columns=['diag_category_names'])
    return knn_df


def drop_columns(knn_df):
    knn_df = knn_df.drop(columns=["person_id", "birth_datetime", "ethnicity_concept_name",
                                  "death_date", "first_visit_date", "last_visit_date", "a1c_count", "a1c_per_year"])
    return knn_df


def standardize_features(knn_df):
    one_hot_cols = [col for col in knn_df.columns 
                    if knn_df[col].dropna().isin([0, 1]).all()]
    continuous_cols = [col for col in knn_df.columns 
                       if col not in one_hot_cols]
    
    scaler = StandardScaler()
    knn_df[continuous_cols] = scaler.fit_transform(knn_df[continuous_cols])
    # one_hot_cols left as-is
    return knn_df


knn_df = read_data()
knn = filter_garbage_visit_date_patients(knn_df)
knn_df = one_hot_encode_race_gender(knn_df)
knn_df = one_hot_encode_diagnoses(knn_df)
knn_df.to_csv("knn_df/knn_df_unstandardized.csv", index=False)



knn_df = drop_columns(knn_df)
knn_df = standardize_features(knn_df)
knn_df.to_csv("knn_df/knn_df.csv", index=False)
