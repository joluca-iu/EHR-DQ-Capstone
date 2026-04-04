"""
main.py — Pipeline Entry Point
================================
Runs the full A1c documentation gap analysis pipeline in order.
Each step can be toggled on/off via the flags below.

Pipeline order:
  Step 1  — patient_df_creation.py     Cohort definition and feature construction
  Step 2  — knn_df_creation.py         Feature encoding and standardization
  Step 3  — eda.py                     Exploratory data analysis
  Step 4  — feature_diagnostics.py     Feature quality assessment (before + after)
  Step 5  — geometric_viability.py     Geometric viability assessment (expensive)
  Step 6  — hyperparam_tuning.py       Hyperparameter selection (expensive)
  Step 7  — knn_analysis.py            KNN gap analysis — core results
  Step 8a — validation_synthetic_null  Synthetic null validation
  Step 8b — validation_robustness      Hyperparameter sensitivity analysis
  Step 9  — chart_review_roster.py     Clinician chart review package (manual step)

Notes:
  - Steps 5 and 6 are expensive. After running once,
    set RUN_GEOMETRY and RUN_HYPERPARAM_TUNING to False to skip them.
    They write to interim/ which persists across runs.
  - Step 9 is a manual clinical step — run separately when ready for review.
  - All scripts must be in the same directory as main.py.
  - Run from the project root: python main.py
"""

import os
import sys
import time

# ── Toggle flags ──────────────────────────────────────────────────────────────
RUN_PATIENT_DF          = True   # Step 1  — cohort definition
RUN_KNN_DF              = True   # Step 2  — feature encoding
RUN_EDA                 = True   # Step 3  — exploratory analysis
RUN_FEATURE_DIAGNOSTICS = True   # Step 4  — feature quality check
RUN_GEOMETRY            = False  # Step 5  — geometric viability (expensive)
RUN_HYPERPARAM_TUNING   = False  # Step 6  — hyperparameter search (expensive)
RUN_KNN_ANALYSIS        = True   # Step 7  — core KNN gap analysis
RUN_VALIDATION_NULL     = True   # Step 8a — synthetic null validation
RUN_VALIDATION_ROBUST   = True   # Step 8b — robustness sensitivity analysis
RUN_CHART_REVIEW        = False  # Step 9  — clinician chart review package
# ─────────────────────────────────────────────────────────────────────────────


# ── Helpers ───────────────────────────────────────────────────────────────────
def _header(step, name, description):
    print(f"\n{'=' * 65}")
    print(f"  STEP {step}  —  {name}")
    print(f"  {description}")
    print(f"{'=' * 65}")

def _fmt_time(seconds):
    m, s = divmod(int(seconds), 60)
    return f"{m:02d}:{s:02d}"

def _check_file(path, context):
    """Warn and return False if a required file is missing."""
    if not os.path.exists(path):
        print(f"\n  ⚠  WARNING: {context}")
        print(f"     Missing: {path}")
        return False
    return True


# ── Prerequisite checks ───────────────────────────────────────────────────────
def check_prerequisites():
    print("Checking prerequisites...")
    ok = True

    # Raw data tables
    required_raw = [
        "raw_data_tables/patient_selection.csv",
        "raw_data_tables/visit_data.csv",
        "raw_data_tables/measurement_data.csv",
        "raw_data_tables/charlson_scores_per_person.csv",
    ]
    for path in required_raw:
        if not os.path.exists(path):
            print(f"  ✗  Missing raw data: {path}")
            ok = False
        else:
            print(f"  ✓  {path}")

    # If skipping geometry, geometry_report must exist
    if not RUN_GEOMETRY:
        if not _check_file("interim/geometry_report.json",
                           "RUN_GEOMETRY=False but interim/geometry_report.json "
                           "not found — run Step 5 first or set RUN_GEOMETRY=True"):
            ok = False
        else:
            print(f"  ✓  interim/geometry_report.json  (geometry cached)")

    # If skipping tuning, model_config must exist
    if not RUN_HYPERPARAM_TUNING:
        if not _check_file("interim/model_config.json",
                           "RUN_HYPERPARAM_TUNING=False but interim/model_config.json "
                           "not found — run Step 6 first or set RUN_HYPERPARAM_TUNING=True"):
            ok = False
        else:
            print(f"  ✓  interim/model_config.json  (config cached)")

    if not ok:
        print(f"\n  ✗  Prerequisite check failed — fix issues above before running.")
        sys.exit(1)

    print(f"\n  ✓  All prerequisites satisfied\n")


# ── Step runner ───────────────────────────────────────────────────────────────
def run_step(flag, step, name, description, fn):
    """Run a single pipeline step, track timing, return (status, elapsed)."""
    if not flag:
        print(f"\n  [ STEP {step} — {name} ]  SKIPPED")
        return "SKIPPED", 0.0

    _header(step, name, description)
    t0 = time.time()
    try:
        fn()
        elapsed = time.time() - t0
        print(f"\n  ✓  Step {step} complete  ({_fmt_time(elapsed)})")
        return "OK", elapsed
    except Exception as e:
        elapsed = time.time() - t0
        print(f"\n  ✗  Step {step} FAILED after {_fmt_time(elapsed)}: {e}")
        raise


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    pipeline_start = time.time()

    print("=" * 65)
    print("  A1c Documentation Gap Analysis Pipeline")
    print("=" * 65)

    check_prerequisites()

    results = []

    # ── Step 1: Patient cohort ────────────────────────────────────────────────
    import patient_df_creation
    status, elapsed = run_step(
        RUN_PATIENT_DF, "1", "patient_df_creation",
        "Cohort definition, visit features, A1c rates, Charlson scores",
        patient_df_creation.main
    )
    results.append(("1", "patient_df_creation", status, elapsed))

    # ── Step 2: KNN feature matrix ────────────────────────────────────────────
    import knn_df_creation
    status, elapsed = run_step(
        RUN_KNN_DF, "2", "knn_df_creation",
        "Feature encoding, exclusions, standardization",
        knn_df_creation.main
    )
    results.append(("2", "knn_df_creation", status, elapsed))

    # ── Step 3: EDA ───────────────────────────────────────────────────────────
    import EDA
    status, elapsed = run_step(
        RUN_EDA, "3", "eda",
        "Cohort descriptives, race/gender distributions, A1c patterns",
        EDA.main
    )
    results.append(("3", "eda", status, elapsed))

    # ── Step 4: Feature diagnostics ───────────────────────────────────────────
    import feature_diagnostics
    status, elapsed = run_step(
        RUN_FEATURE_DIAGNOSTICS, "4", "feature_diagnostics",
        "NZV, correlation, VIF, distributions — before and after exclusions",
        feature_diagnostics.main
    )
    results.append(("4", "feature_diagnostics", status, elapsed))

    # ── Step 5: Geometric viability ───────────────────────────────────────────
    import geometric_viability
    status, elapsed = run_step(
        RUN_GEOMETRY, "5", "geometric_viability",
        "Hopkins, PCA scree, concentration ratio, hypercube ℓ, pairwise CV",
        geometric_viability.main
    )
    results.append(("5", "geometric_viability", status, elapsed))

    # ── Step 6: Hyperparameter tuning ─────────────────────────────────────────
    import hyperparam_tuning
    status, elapsed = run_step(
        RUN_HYPERPARAM_TUNING, "6", "hyperparam_tuning",
        "Joint k × metric grid search, stability, cohesion — writes model_config.json",
        hyperparam_tuning.main
    )
    results.append(("6", "hyperparam_tuning", status, elapsed))

    # ── Step 7: KNN analysis ──────────────────────────────────────────────────
    import knn_analysis
    status, elapsed = run_step(
        RUN_KNN_ANALYSIS, "7", "knn_analysis",
        "Core gap analysis, subgroup comparisons, priority roster",
        knn_analysis.main
    )
    results.append(("7", "knn_analysis", status, elapsed))

    # ── Step 8a: Synthetic null validation ────────────────────────────────────
    import validation_synthetic_null
    status, elapsed = run_step(
        RUN_VALIDATION_NULL, "8a", "validation_synthetic_null",
        "300 cohort-wide shuffles — confirms gaps are real signal",
        validation_synthetic_null.main
    )
    results.append(("8a", "validation_synthetic_null", status, elapsed))

    # ── Step 8b: Robustness analysis ──────────────────────────────────────────
    import validation_robustness
    status, elapsed = run_step(
        RUN_VALIDATION_ROBUST, "8b", "validation_robustness",
        "12 k × metric configurations — directional stability check",
        validation_robustness.main
    )
    results.append(("8b", "validation_robustness", status, elapsed))

    # ── Step 9: Chart review ──────────────────────────────────────────────────
    import chart_review_roster
    status, elapsed = run_step(
        RUN_CHART_REVIEW, "9", "chart_review_roster",
        "Clinician chart review package — run when ready for clinical review",
        chart_review_roster.main
    )
    results.append(("9", "chart_review_roster", status, elapsed))

    # ── Summary ───────────────────────────────────────────────────────────────
    total_elapsed = time.time() - pipeline_start
    print(f"\n{'=' * 65}")
    print(f"  Pipeline complete  ({_fmt_time(total_elapsed)})")
    print(f"{'=' * 65}")
    print(f"\n  {'Step':<5}  {'Script':<35}  {'Time':>6}  {'Status'}")
    print(f"  {'-'*5}  {'-'*35}  {'-'*6}  {'-'*7}")
    for step, name, status, elapsed in results:
        time_str = _fmt_time(elapsed) if status != "SKIPPED" else "  —   "
        icon     = "✓" if status == "OK" else ("—" if status == "SKIPPED" else "✗")
        print(f"  {step:<5}  {name:<35}  {time_str}  {icon}  {status}")

    n_run     = sum(1 for _, _, s, _ in results if s == "OK")
    n_skipped = sum(1 for _, _, s, _ in results if s == "SKIPPED")
    print(f"\n  {n_run} steps run  ·  {n_skipped} skipped  ·  "
          f"total time {_fmt_time(total_elapsed)}")


if __name__ == "__main__":
    main()