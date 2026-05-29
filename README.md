# A1c Documentation Gap Analysis
## KNN-Based Peer-Matching Pipeline for EHR Data Quality Assessment

---

## Overview

This pipeline identifies potential A1c documentation gaps in an EHR cohort using a K-Nearest Neighbors peer-matching approach. For each patient, the model identifies the k most clinically similar patients in the feature space and computes a **peer-expected A1c rate (ŷ)**. The difference between a patient's observed rate and their peer-expected rate is their **gap**. Subgroup analysis then examines whether certain racial groups are systematically under-tested relative to their clinical peers.

This is a **data completeness study**, not a clinical outcomes study. A negative gap means a patient has fewer A1c tests documented than similar patients — this may reflect under-testing, under-recording, or care received outside the system.

The key methodological contribution is the distinction between rule-based and peer-relative completeness checks. A traditional rule-based check identifies *who* was not tested. The KNN model identifies *whose* absence of testing is anomalous given clinical complexity — a patient with zero A1c tests and no comorbidities represents a different data quality signal than a patient with zero tests, active diabetes, and high outpatient utilization. Rules treat both identically; the peer-relative model surfaces the latter as anomalous.

---

## Key Findings

| Group | n | Gap Mean | Gap Median | Directional Stability |
|---|---|---|---|---|
| White | 19,653 | +0.057 | −0.087 | 100% (12/12 configs) |
| Black or African American | 2,423 | +0.182 | −0.030 | 100% (12/12 configs) |
| Other Race | 655 | −0.137 | −0.180 | 100% (12/12 configs) |
| Unknown | 7,110 | −0.169 | −0.133 | 100% (12/12 configs) |

**Validation results:**
- Synthetic null (300 shuffles): empirical p=0.000 for all primary groups
- Robustness: 100% direction stability across 12 hyperparameter configurations
- Rule-based concordance (diabetic patients): Spearman r=0.834 (overall, tier-appropriate compliance)
  - Mild/Moderate tier (≥1 test/year standard): r=0.813
  - With Complications tier (≥2 tests/year standard): r=0.841

> **Note on clinical chart review:** Chart review (Step 10) was not completed. The primary clinical validation source is the rule-based concordance analysis in `diabetes_stratification.py`, which demonstrated strong correlation between KNN gap scores and calendar-year compliance against established clinical testing standards. This is considered a more rigorous and scalable validation approach than chart review for this study design.

---

## Project Structure

```
project/
│
├── main.py                              ← Single entry point — run the pipeline here
│
├── patient_df_creation.py              ← Step 1
├── knn_df_creation.py                  ← Step 2
├── eda.py                              ← Step 3
├── feature_diagnostics.py             ← Step 4
├── geometric_viability.py             ← Step 5 (expensive — run once)
├── hyperparam_tuning.py               ← Step 6 (expensive — run once)
├── knn_analysis.py                    ← Step 7
├── validation_synthetic_null.py       ← Step 8a
├── validation_robustness.py           ← Step 8b
├── diabetes_stratification.py        ← Step 9 — rule-based validation + diabetes analysis
├── chart_review_roster.py            ← Step 10 (not used — see validation note above)
│
├── charlson_scoring.R                 ← Pre-pipeline: Charlson score computation
├── patient_selection_filtered.R       ← Pre-pipeline: filtered cohort selection
│
├── raw_data_tables/                   ← Untouched OMOP inputs (never written to)
│   ├── patient_selection.csv
│   ├── visit_data.csv
│   ├── measurement_data.csv
│   ├── charlson_scores_per_person.csv
│   └── charlson_scores_per_person_timeline.csv
│
├── interim/                           ← Intermediate files passed between scripts
│   ├── patient_summary.csv
│   ├── knn_df.csv
│   ├── knn_df_unstandardized.csv
│   ├── geometry_report.json
│   └── model_config.json
│
├── outputs/
│   ├── eda/
│   ├── feature_diagnostics/
│   │   ├── before/
│   │   └── after/
│   ├── geometry/
│   ├── hyperparameter_tuning/
│   ├── analysis/
│   │   ├── plots/
│   │   └── results/
│   │       ├── patient_results.csv    ← gap, ŷ, gap_percentile, gap_tier per patient
│   │       ├── subgroup_summary.csv
│   │       └── priority_roster.csv
│   ├── validation/
│   │   ├── plots/
│   │   ├── null_results.csv
│   │   ├── null_report.json
│   │   ├── robustness_results.csv
│   │   ├── robustness_summary.csv
│   │   └── robustness_report.json
│   ├── diabetes_analysis/             ← Step 9 outputs
│   │   ├── plots/
│   │   ├── diabetes_results.csv
│   │   ├── diabetes_summary.csv
│   │   └── diabetes_report.json
│   ├── integration/                   ← Cross-model integration outputs
│   │   ├── completeness_patient_risk.csv
│   │   └── completeness_race_subgroup.csv
│   ├── integration_output/           ← dq_integration_analysis.py outputs
│   │   ├── all_models/               ← 7 plots (4 models)
│   │   ├── no_coci/                  ← 7 plots (3 models)
│   │   ├── patient_overlap_all_models.csv
│   │   ├── patient_overlap_no_coci.csv
│   │   ├── spearman_all_models.csv
│   │   ├── spearman_no_coci.csv
│   │   ├── race_comparison_all_models.csv
│   │   └── race_comparison_no_coci.csv
│   └── reports/
│
└── flagged_for_filtering/             ← Data quality audit logs
```

---

## Prerequisites

### R — Pre-pipeline scripts (run before Python pipeline)

Two R scripts must be run first in an R environment connected to the OMOP database:

1. **patient_selection_filtered.R** — queries the OMOP `person` and `visit_occurrence` tables with all inclusion filters applied in SQL (birth date present, ≥2 visits, visit span ≥1 year, age ≥18 at first visit), producing a pre-filtered random sample of 30,000 patients. Writes `raw_data_tables/patient_selection.csv`.

2. **charlson_scoring.R** — computes Charlson Comorbidity Index scores from `condition_occurrence` using concept ancestry, restricted to the patients in `patient_selection.csv`. Produces:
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
```python
RUN_PATIENT_DF           = True   # Step 1
RUN_KNN_DF               = True   # Step 2
RUN_EDA                  = True   # Step 3
RUN_FEATURE_DIAGNOSTICS  = True   # Step 4
RUN_GEOMETRY             = False  # Step 5 — expensive, skip after first run
RUN_HYPERPARAM_TUNING    = False  # Step 6 — expensive, skip after first run
RUN_KNN_ANALYSIS         = True   # Step 7
RUN_VALIDATION_NULL      = True   # Step 8a
RUN_VALIDATION_ROBUST    = True   # Step 8b
RUN_DIABETES_STRATIF     = True   # Step 9 — rule-based validation
RUN_CHART_REVIEW         = False  # Step 10 — not used (see validation note)
```

---

## Pipeline Steps in Detail

### Pre-pipeline: patient_selection_filtered.R
Queries OMOP tables to produce a pre-filtered random sample of 30,000 patients. Inclusion filters applied in SQL: birth date present, ≥2 visits, visit span ≥1 year, age ≥18 at first visit. Random seed: `setseed(0.42)`. Writes `raw_data_tables/patient_selection.csv`.

---

### Pre-pipeline: charlson_scoring.R
Computes Charlson Comorbidity Index scores from the OMOP `condition_occurrence` table using concept ancestry, restricted to patients in `patient_selection.csv`. Applies standard post-scoring exclusion rules. Writes scores and a diagnosis timeline with first diagnosis dates per patient.

---

### Step 1 — patient_df_creation.py
Reads raw OMOP tables and builds the patient-level summary. Inclusion filters have already been applied upstream in SQL. This step merges visit dates, computes visit span, flags death-before-last-visit anomalies, computes age at first adult visit, and merges Charlson scores. Patients with no Charlson match receive a score of 0.

**Output:** `interim/patient_summary.csv`

---

### Step 2 — knn_df_creation.py
Encodes the patient summary into a model-ready feature matrix. One-hot encodes race, gender, and Charlson diagnoses. Drops date columns before writing. Saves two versions:
- `knn_df_unstandardized.csv` — all feature columns, dates excluded
- `knn_df.csv` — model-ready: excluded features dropped, continuous features standardized

**Feature exclusions:**

| Feature | Reason |
|---|---|
| Race (all one-hot columns) | Excluded for unconfounded subgroup analysis |
| Gender (all one-hot columns) | Excluded for unconfounded subgroup analysis |
| `total_visits_per_active_year` | Redundant — VIF=156, r=0.949 with outpatient visits |
| `visit_count` | Redundant with visit rate features |
| `aids` | Near-zero variance (<1% prevalence) |
| `metastatic_solid_tumor` | Near-zero variance (<1% prevalence) |
| `mild_liver_disease` | Near-zero variance (<1% prevalence) |
| `moderate_to_severe_liver_disease` | Near-zero variance (<1% prevalence) |

**Outputs:** `interim/knn_df.csv`, `interim/knn_df_unstandardized.csv`

---

### Step 3 — eda.py
Descriptive plots and summary CSVs: cohort basics, race and gender distributions, Charlson score and diagnosis prevalence, A1c testing rates by race and Charlson score, calendar time trends.

**Output:** `outputs/eda/`

---

### Step 4 — feature_diagnostics.py
Feature quality assessment in two modes (`before` / `after`). Diagnostics: visit rate distributions, near-zero variance, Pearson correlation matrix, VIF, distribution skewness. Produces `feature_summary.csv` with recommendations per feature.

**VIF override:** `outpatient_visits_per_active_year` (VIF=11.54) and `age_at_first_adult_visit` (VIF=8.80) retained despite high VIF — VIF is relevant to regression coefficient stability, not KNN distance. See `KEEP_DESPITE_VIF` in script for rationale.

**Output:** `outputs/feature_diagnostics/before/`, `outputs/feature_diagnostics/after/`

---

### Step 5 — geometric_viability.py *(run once)*
Five diagnostics confirm the feature space is geometrically well-behaved for KNN: Hopkins statistic, PCA scree, concentration ratio, hypercube ℓ, pairwise distance CV. Writes recommendation to `interim/geometry_report.json`.

**Current configuration:** Full 22-dimensional space — no PCA reduction recommended.

**Output:** `outputs/geometry/`, `interim/geometry_report.json`

---

### Step 6 — hyperparam_tuning.py *(run once)*
Selects k and distance metric via joint grid search across CV MAE, ŷ bootstrap stability, and neighbor cohesion.

**Current configuration:** k=100, Manhattan distance. CV MAE=0.469 (16.6% improvement over naive baseline).

**Output:** `outputs/hyperparameter_tuning/`, `interim/model_config.json`

---

### Step 7 — knn_analysis.py
Core analysis. Computes ŷ and gap for every patient. Runs subgroup analyses and produces the priority roster.

**Gap tier classification:**

| Tier | Gap Percentile |
|---|---|
| High | 0–10th (most anomalous) |
| Low-Medium | 10th–25th |
| Medium | 25th–75th |
| Low | 75th–100th |

**Key outputs:**
- `patient_results.csv` — gap, ŷ, gap_percentile, gap_tier per patient
- `subgroup_summary.csv` — gap stats per demographic group
- `priority_roster.csv` — bottom 10% patients

---

### Step 8a — validation_synthetic_null.py
300 cohort-wide shuffles of observed A1c rates. Empirical p = proportion of null runs where |gap| ≥ |observed|.

**Result:** emp p=0.000 for all four primary race groups.

---

### Step 8b — validation_robustness.py
12 hyperparameter configurations (k ∈ {25,50,75,100,150,200} × {Euclidean, Manhattan}).

**Result:** 100% direction stability for all four primary groups.

---

### Step 9 — diabetes_stratification.py
Primary clinical validation and diabetes stratification.

**Diabetes tier classification:**

| Tier | Flag | Standard |
|---|---|---|
| With Complications | `diabetes_with_chronic_complications` (precedence) | ≥2 tests/year |
| Mild/Moderate | Only `diabetes_mild_to_moderate` | ≥1 test/year |
| None | Neither flag | No standard applied |

**Compliance:**
- `compliance_1` — proportion of calendar years with ≥1 A1c test
- `compliance_2` — proportion of calendar years with ≥2 A1c tests (per-year counts)
- `tier_compliance` — tier-appropriate compliance per patient

**Validation results:**

| Comparison | Spearman r | p-value |
|---|---|---|
| Mild/Moderate — gap vs compliance_1 | +0.813 | <0.001 |
| With Complications — gap vs compliance_2 | +0.841 | <0.001 |
| Combined — gap vs tier_compliance | +0.834 | <0.001 |

**Output:** `outputs/diabetes_analysis/`

---

### Step 10 — chart_review_roster.py *(not used)*
Not used in this study. The rule-based concordance analysis in Step 9 serves as the primary clinical validation. Chart review was considered but the rule-based approach is more rigorous and scalable for this study design.

---

### Cross-Model Integration — completeness_integration_output.py + dq_integration_analysis.py

Two-step process for combining completeness findings with outputs from the plausibility (neural network) and trajectory (Isolation Forest, COCI) groups into a unified cross-dimensional data quality analysis.

**Step A — completeness_integration_output.py**

Produces the completeness model's contribution to the cross-model integration in the standardized format agreed upon by all groups. Reads from `outputs/analysis/results/patient_results.csv` and outputs two files to `outputs/integration/`:

- `completeness_patient_risk.csv` — one row per patient with `person_id`, `model`, `score_percentile` (inverted so higher = more anomalous: `100 − gap_percentile`), `is_high_risk` (1 if score_percentile ≥ 90), and `race`
- `completeness_race_subgroup.csv` — one row per race group with mean/median score percentile, proportion high-risk, and n

The inversion is required because the completeness gap is most negative for highest-risk patients, while all other models use higher scores to indicate higher risk. `score_percentile = 100 − gap_percentile` puts all models on the same scale.

**Step B — dq_integration_analysis.py**

Combines integration output files from all models and produces two sets of outputs:

**Input files (place in `outputs/integration/`):**
```
completeness_patient_risk.csv
plausibility_patient_risk_full.csv
DG_temporal_timing_patient_risk.csv
coci_patient_risk.csv
completeness_race_subgroup.csv
plausibility_race_subgroup_full.csv
DG_temporal_timing_race_subgroup.csv
coci_race_subgroup.csv
```

**Two analysis runs:**

| Run | Models | Purpose |
|---|---|---|
| `all_models` | Completeness, Plausibility, Temporal Timing, COCI | Full 4-model comparison (restricted to COCI cohort intersection) |
| `no_coci` | Completeness, Plausibility, Temporal Timing | 3-model comparison on larger intersection |

Both runs are restricted to the intersection of patient IDs across all models in that run. The script prints whether the intersection matches the smallest model cohort as a sanity check.

**Race label harmonization:** COCI uses shortened race labels (`"Black"`, `"Other"`) which are automatically normalized to the shared standard (`"Black or African American"`, `"Other Race"`). Race concept IDs are also supported.

**Outputs per run (to `outputs/integration_output/{run_label}/`):**

| Plot | Description |
|---|---|
| `1_high_risk_overlap_counts.png` | Distribution of how many models flag each patient (0 = none, 3/4 = all models) |
| `2_high_risk_overlap_by_race.png` | Proportion high-risk by race group per model (intersection cohort) |
| `3_spearman_correlation_heatmap.png` | Pairwise Spearman r between model risk percentiles (intersection cohort) |
| `4_race_mean_percentile_intersection.png` | Mean risk percentile by race — intersection cohort (all models, same patients) |
| `5_race_pct_high_risk_intersection.png` | Proportion high-risk by race — intersection cohort |
| `4b_race_mean_percentile_full_cohort.png` | Mean risk percentile by race — each model's full cohort (n varies) |
| `5b_race_pct_high_risk_full_cohort.png` | Proportion high-risk by race — each model's full cohort |

CSVs: `patient_overlap_{run}.csv`, `spearman_{run}.csv`, `race_comparison_{run}.csv`

**Interpreting the Spearman heatmap:** Each cell shows the Spearman rank correlation between two models' risk percentiles across the intersection cohort. r ≈ 0 means the models identify different patients as high-risk (independent failure modes). Negative r means models are inversely related. The reference line at 10% in bar charts represents the expected high-risk rate if race had no relationship to data quality — bars above 10% indicate that group is overrepresented in a model's high-risk tier.

**Output:** `outputs/integration_output/`

---

## Model Configuration

| Parameter | Value | Rationale |
|---|---|---|
| k | 100 | Stability plateau — ŷ std plateaus, MAE flat beyond k=75 |
| Metric | Manhattan | More robust to outliers than Euclidean |
| PCA | None | Geometric viability confirmed full 22D space appropriate |
| Feature space | 22 features | 8 features excluded — see Step 2 table |
| Target variable | a1c_per_year | A1c test count / visit span years |

---

## Key Methodological Decisions

**Demographics excluded from feature space.** Race and gender are not used as matching features. Observed gaps reflect residual variation unexplained by clinical complexity. This is the primary methodological claim.

**Peer-relative gaps, not absolute rates.** A gap of −0.18 means a patient has 0.18 fewer A1c tests per active year than their clinically similar peers. This avoids the need for an external reference standard.

**Two-tier compliance standard.** Separate clinical standards for the two diabetes subgroups: ≥2 tests/year for chronic complications, ≥1 test/year for mild/moderate. Empirically confirmed by meaningfully different compliance rates (41.7% vs 27.3%) and supported by clinical guidelines.

**Visit span as denominator.** A1c rate normalized by visit span, not calendar time. Short-span patients (<1 year) excluded upstream in SQL.

**Cannot distinguish missing tests from missing records.** Negative gaps may reflect tests not ordered or tests performed outside the system.

---

## Limitations

- Observation window is first to last visit date — may overstate active care time for patients with long engagement gaps
- Per-active-year normalization does not distinguish consistent annual testing from equivalent rates achieved irregularly
- No external validation — findings are hypothesis-generating
- Peer matching on clinical features only — social determinants not captured
- Site-level variation uncontrolled — median patient visited 7 distinct sites, making primary site assignment infeasible
- Chart review not performed — rule-based concordance is the primary clinical validation

---

## Citation

*To be updated upon publication.*

Centers for Disease Control and Prevention. A1C Test for Diabetes and Prediabetes. National Center for Chronic Disease Prevention and Health Promotion, Division of Diabetes Translation. Updated May 15, 2024. https://www.cdc.gov/diabetes/diabetes-testing/prediabetes-a1c-test.html [accessed April 2026].

Kahn MG et al. A harmonized data quality assessment terminology and framework for the secondary use of electronic health record data. EGEMS (Wash DC). 2016;4(1):1244.

Weiskopf NG, Weng C. Methods and dimensions of electronic health record data quality assessment: enabling reuse for clinical research. J Am Med Inform Assoc. 2013;20(1):144–151.