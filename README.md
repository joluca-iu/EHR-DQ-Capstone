# A1c Documentation Gap Analysis
## KNN-Based Peer-Matching Pipeline for EHR Data Quality Assessment

---

## Overview

This pipeline identifies potential A1c documentation gaps in an EHR cohort using a K-Nearest Neighbors peer-matching approach. For each patient, the model identifies the k most clinically similar patients in the feature space and computes a **peer-expected A1c rate (ŷ)**. The difference between a patient's observed rate and their peer-expected rate is their **gap**. Subgroup analysis then examines whether certain racial groups are systematically under-tested relative to their clinical peers.

This is a **data completeness study**, not a clinical outcomes study. A negative gap means a patient has fewer A1c tests documented than similar patients — this may reflect under-testing, under-recording, or care received outside the system.

---

## Key Findings

| Group | n | Gap Mean | Gap Median | Directional Stability |
|---|---|---|---|---|
| White | 17,299 | +0.049 | −0.098 | 100% (12/12 configs) |
| Black or African American | 2,169 | +0.170 | −0.043 | 100% (12/12 configs) |
| Other Race | 582 | −0.135 | −0.161 | 100% (12/12 configs) |
| Unknown | 6,095 | −0.182 | −0.153 | 100% (12/12 configs) |

All findings validated against a 300-iteration synthetic null (emp p=0.000 for all groups) and confirmed stable across 12 hyperparameter configurations (k ∈ [25–200], euclidean + manhattan).

---

## Project Structure

```
project/
│
├── main.py                          ← Single entry point — run the pipeline here
│
├── patient_df_creation.py           ← Step 1
├── knn_df_creation.py               ← Step 2
├── eda.py                           ← Step 3
├── feature_diagnostics.py           ← Step 4
├── geometric_viability.py           ← Step 5 (expensive — run once)
├── hyperparam_tuning.py             ← Step 6 (expensive — run once)
├── knn_analysis.py                  ← Step 7
├── validation_synthetic_null.py     ← Step 8a
├── validation_robustness.py         ← Step 8b
├── chart_review_roster.py           ← Step 9 (manual clinical step)
│
├── charlson_scoring.R               ← Pre-pipeline: Charlson score computation
│
├── raw_data_tables/                 ← Untouched OMOP inputs (never written to)
│   ├── patient_selection.csv
│   ├── visit_data.csv
│   ├── measurement_data.csv
│   ├── charlson_scores_per_person.csv
│   └── charlson_scores_per_person_timeline.csv
│
├── interim/                         ← Intermediate files passed between scripts
│   ├── patient_summary.csv
│   ├── knn_df.csv
│   ├── knn_df_unstandardized.csv
│   ├── geometry_report.json
│   └── model_config.json
│
├── outputs/
│   ├── eda/                         ← Step 3 plots and CSVs
│   ├── feature_diagnostics/
│   │   ├── before/                  ← Full encoded space diagnostics
│   │   └── after/                   ← Model feature space diagnostics
│   ├── geometry/                    ← Step 5 plots and CSVs
│   ├── hyperparameter_tuning/       ← Step 6 plots and CSVs
│   ├── analysis/                    ← Step 7 plots and results
│   │   ├── plots/
│   │   └── results/
│   │       ├── patient_results.csv
│   │       ├── subgroup_summary.csv
│   │       └── priority_roster.csv
│   ├── validation/                  ← Steps 8a–8b outputs
│   │   ├── plots/
│   │   ├── null_results.csv
│   │   ├── null_report.json
│   │   ├── robustness_results.csv
│   │   ├── robustness_summary.csv
│   │   └── robustness_report.json
│   ├── reports/                     ← All JSON reports
│   └── chart_review/                ← Step 9 clinician package
│
└── flagged_for_filtering/           ← Data quality audit logs
```

---

## Prerequisites

### R — Pre-pipeline scripts (run before Python pipeline)
Two R scripts must be run first in an R environment connected to the OMOP database:

1. **OMOP data pull script** — queries `visit_occurrence`, `measurement`, and `person` tables to produce the raw input CSVs in `raw_data_tables/`
2. **charlson_scoring.R** — computes Charlson Comorbidity Index scores from `condition_occurrence` using concept ancestry. Produces:
   - `raw_data_tables/charlson_scores_per_person.csv`
   - `raw_data_tables/charlson_scores_per_person_timeline.csv`

### Python dependencies
```
contourpy==1.3.3
cycler==0.12.1
fonttools==4.61.1
joblib==1.5.3
kiwisolver==1.4.9
matplotlib==3.10.8
mpi4py==3.1.6
numpy==2.4.2
packaging==26.0
pandas==3.0.1
patsy==1.0.2
pillow==12.1.1
pyparsing==3.3.2
python-dateutil==2.9.0.post0
scikit-learn==1.8.0
scipy==1.17.1
seaborn==0.13.2
six==1.17.0
statsmodels==0.14.6
threadpoolctl==3.6.0
```

Install via:
```bash
pip install -r requirements.txt
```

### Python version
Python 3.9+

---

## Running the Pipeline

### Quick start
```bash
python main.py
```

### Toggle steps in main.py
Open `main.py` and set the flags at the top:

```python
RUN_PATIENT_DF          = True   # Step 1
RUN_KNN_DF              = True   # Step 2
RUN_EDA                 = True   # Step 3
RUN_FEATURE_DIAGNOSTICS = True   # Step 4
RUN_GEOMETRY            = False  # Step 5 — expensive, skip after first run
RUN_HYPERPARAM_TUNING   = False  # Step 6 — expensive, skip after first run
RUN_KNN_ANALYSIS        = True   # Step 7
RUN_VALIDATION_NULL     = True   # Step 8a
RUN_VALIDATION_ROBUST   = True   # Step 8b
RUN_CHART_REVIEW        = False  # Step 9 — manual clinical step
```

Steps 5 and 6 can take a while. Run them once to produce `interim/geometry_report.json` and `interim/model_config.json`, then set their flags to False for all subsequent runs.

---

## Pipeline Steps in Detail

### Pre-pipeline: charlson_scoring.R
Computes Charlson Comorbidity Index scores from the OMOP `condition_occurrence` table using concept ancestry. Applies standard post-scoring exclusion rules (diabetes mild excluded when complications present; mild liver excluded when severe liver present). Writes scores and a diagnosis timeline with first diagnosis dates per patient.

---

### Step 1 — patient_df_creation.py
Reads raw OMOP tables and builds the patient-level summary. Applies cohort inclusion filters in order:
1. Must have `birth_datetime`
2. Must have at least one visit record
3. Visit span (last − first visit) ≥ 1 year
4. Age ≥ 18 at first visit

Computes visit counts by type per active year, A1c rate per active year, and merges Charlson scores. Patients failing filters are exported to `flagged_for_filtering/`.

**Output:** `interim/patient_summary.csv`

---

### Step 2 — knn_df_creation.py
Encodes the patient summary into a model-ready feature matrix. One-hot encodes race, gender, and Charlson diagnoses. Saves two versions:
- `knn_df_unstandardized.csv` — all columns retained (used for demographic label lookups by all downstream scripts)
- `knn_df.csv` — model-ready: excluded features dropped, continuous features standardized

**Feature exclusions (controlled by `FEATURES_TO_EXCLUDE`):**
- Race and gender — excluded for unconfounded subgroup analysis
- `total_visits_per_active_year` — redundant (VIF=156, r=0.949 with outpatient)
- `aids` — near-zero variance (positive rate <1%)

**Outputs:** `interim/knn_df.csv`, `interim/knn_df_unstandardized.csv`

---

### Step 3 — eda.py
Generates descriptive plots and summary CSVs for the encoded feature space. Covers cohort basics (age, visit span, visit rates), race and gender distributions, Charlson score and diagnosis prevalence, A1c testing rates by race and Charlson score, and calendar time trends.

**Output:** `outputs/eda/`

---

### Step 4 — feature_diagnostics.py
Assesses feature quality before any modelling. Runs in two modes controlled by `MODE`:
- `before` — full encoded space, used to identify collinearity and near-zero variance issues
- `after` — model feature space only, confirms clean input to geometry and KNN

Diagnostics: near-zero variance (binary features), Pearson correlation matrix, VIF, distribution skewness. Produces a `feature_summary.csv` with drop/keep/review recommendations per feature.

**Output:** `outputs/feature_diagnostics/before/`, `outputs/feature_diagnostics/after/`

---

### Step 5 — geometric_viability.py *(run once — can take a while)*
Answers: is the feature space geometrically well-behaved enough for KNN? Runs five diagnostics:
1. Hopkins statistic — cluster structure
2. PCA scree — variance structure
3. Concentration ratio — distance meaningfulness vs dimensions
4. Hypercube ℓ — locality of neighborhoods
5. Pairwise distance CV — curse of dimensionality check

Writes a decision to `interim/geometry_report.json` with a PCA recommendation that `hyperparam_tuning.py` reads automatically. A manual override (`MANUAL_PCA_COMPONENTS`) is available.

**Current configuration:** Full 22-dimensional feature space (geometric viability assessment recommended no PCA reduction)

**Output:** `outputs/geometry/`, `interim/geometry_report.json`

---

### Step 6 — hyperparam_tuning.py *(run once — can take a while)*
Selects k and distance metric via joint grid search. Evaluates each (k, metric) combination on three lenses:
1. CV MAE — predictive accuracy vs naive baselines
2. Bootstrap p_hat stability — individual prediction uncertainty
3. Neighbor cohesion — within-neighborhood variance of A1c rate

Set `CHOSEN_K` and `CHOSEN_METRIC` after reviewing diagnostic plots 1–4, then re-run to generate the winner summary and write `interim/model_config.json`.

**Current configuration:** k=100, manhattan distance

**Output:** `outputs/hyperparameter_tuning/`, `interim/model_config.json`

---

### Step 7 — knn_analysis.py
Core analysis. Reads `model_config.json`, fits KNN on the full cohort, computes ŷ (peer-expected A1c rate) and gap (y − ŷ) for every patient. Runs subgroup analyses across race, gender, age band, visit utilization, and comorbidity burden. Produces the priority roster (bottom 10% by gap) for chart review. Generates four plots including full and primary group violin plots.

**Key outputs:**
- `outputs/analysis/results/patient_results.csv` — one row per patient with gap, ŷ, percentile
- `outputs/analysis/results/subgroup_summary.csv` — gap stats per demographic group
- `outputs/analysis/results/priority_roster.csv` — bottom 10% patients for chart review

---

### Step 8a — validation_synthetic_null.py
Internal validity check. Shuffles observed A1c rates cohort-wide 300 times, destroying the feature-rate relationship while preserving the distribution. Fits KNN once and reuses the neighbor index across all shuffles. Computes empirical p-values: proportion of null runs where |gap| ≥ |observed|.

**Result:** All four primary race groups emp p=0.000 — across all 300 shuffle runs, not a single null gap was as extreme as the observed gap. Zero out of 300 null runs matched or exceeded the observed gap magnitude, providing the strongest possible evidence that the findings reflect real signal rather than a methodological artifact.

**Output:** `outputs/validation/null_results.csv`, `outputs/validation/null_report.json`

---

### Step 8b — validation_robustness.py
Hyperparameter sensitivity analysis. Reruns KNN gap analysis across 12 configurations (k ∈ [25, 50, 75, 100, 150, 200] × [euclidean, manhattan]) with PCA held constant. Reports direction stability: the proportion of configurations where the sign of each group's gap matches the chosen configuration.

**Result:** 100% direction stability for all four primary groups across all 12 configurations.

**Output:** `outputs/validation/robustness_results.csv`, `outputs/validation/robustness_report.json`

---

### Step 9 — chart_review_roster.py *(manual clinical step)*
Generates a blinded clinician review package. Samples 20 patients stratified by gap tier and race (High tier: 3 each from Other Race, Unknown, Black/AA, White; Medium: 4 random; Low: 4 random). Produces a formatted per-patient summary with visit timeline, A1c test history with values, and diagnoses with first diagnosis dates. Clinicians rate each patient without seeing model output.

**Clinician question:** "Reviewing this patient's visit history and diagnoses, does the A1c testing pattern appear complete? Or do you notice gaps where a test would typically have been ordered but is not documented?"

**Rating scale:** 1 (complete) to 5 (clearly incomplete)

Model output (gap, ŷ, gap percentile, race, gap tier) is revealed after rating via `chart_review_blinded.csv`.

**Output:** `outputs/chart_review/`

---

## Model Configuration

| Parameter | Value | Rationale |
|---|---|---|
| k | 100 | Stability plateau — p_hat std plateaus, MAE flat beyond k=75 |
| Metric | Manhattan | Sum of absolute differences; avoids single-feature dominance |
| PCA | None — full feature space | Geometric viability assessment recommended full 22d space |
| Feature space | 22 features (full) | Race, gender, total_visits, AIDS excluded before standardization |
| Target variable | a1c_per_year | A1c test count / visit span years |

---

## Key Methodological Decisions

**Demographics excluded from feature space.** Race and gender are not used as matching features. This means gaps reflect residual variation that cannot be explained by clinical similarity — not absolute disparities.

**Peer-relative gaps, not absolute rates.** A gap of −0.18 means a patient has 0.18 fewer A1c tests per active year than their clinically similar peers — not that they missed a specific number of tests.

**Visit span as denominator.** A1c rate is normalized by visit span (last − first visit), not calendar time. Patients with short observation windows (<1 year) are excluded.

**Cannot distinguish missing tests from missing records.** A negative gap may reflect tests ordered but not recorded in the EHR (e.g. performed outside the system) or tests that should have been ordered but were not.

---

## Limitations

- Observation window is first to last visit date, which may overstate active care time for patients with long gaps in engagement
- No external validation — findings are hypothesis-generating and should be confirmed in an independent cohort
- Peer matching validated on clinical features only; social determinants of health are not captured
- Chart review (Step 9) provides qualitative clinical anchoring but is not statistically powered

---

## Citation

*To be updated upon publication.*