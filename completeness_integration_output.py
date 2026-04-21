"""
completeness_integration_output.py
====================================
Produces the two integration output files for the cross-model
data quality comparison, following the shared output format spec.

Directionality note:
  gap (y - y_hat) is most negative for highest-risk patients.
  score_percentile is INVERTED so higher = more anomalous,
  consistent with all other models in the integration.

Outputs:
  outputs/integration/completeness_patient_risk.csv
  outputs/integration/completeness_race_subgroup.csv
"""

import pandas as pd
import numpy as np
import os

RESULTS_PATH = "outputs/analysis/results/patient_results.csv"
OUTPUT_DIR   = "outputs/integration"
MODEL_NAME   = "completeness"
HIGH_RISK_THRESHOLD = 90  # percentile — top 10% most anomalous

RACE_MAP = {
    "White":                     "White",
    "Black or African American": "Black or African American",
    "Other Race":                "Other Race",
    "Unknown":                   "Unknown",
}

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Load results ───────────────────────────────────────────────────────────────
print("Loading patient_results.csv...")
df = pd.read_csv(RESULTS_PATH)
df["person_id"] = df["person_id"].apply(
    lambda x: str(int(float(x))) if pd.notna(x) else ""
)
print(f"  {len(df):,} patients loaded")

# ── Compute score_percentile (inverted — lower gap = higher risk) ──────────────
# gap_percentile in patient_results is raw: low percentile = most negative gap
# Invert so that highest risk patients get score_percentile near 100
df["score_percentile"] = 100 - df["gap_percentile"]
df["score_percentile"] = df["score_percentile"].round(2)

# ── is_high_risk flag ──────────────────────────────────────────────────────────
df["is_high_risk"] = (df["score_percentile"] >= HIGH_RISK_THRESHOLD).astype(int)

# ── Standardize race labels ────────────────────────────────────────────────────
df["race"] = df["race"].map(RACE_MAP)
n_unmapped = df["race"].isna().sum()
if n_unmapped > 0:
    print(f"  ⚠ {n_unmapped:,} patients have unmapped race labels — excluded from race output")

# ── File 1 — Patient-level ─────────────────────────────────────────────────────
patient_out = df[[
    "person_id", "score_percentile", "is_high_risk", "race"
]].copy()
patient_out.insert(1, "model", MODEL_NAME)

path1 = f"{OUTPUT_DIR}/completeness_patient_risk.csv"
patient_out.to_csv(path1, index=False)

print(f"\n✓ File 1: {path1}")
print(f"  Rows          : {len(patient_out):,}")
print(f"  High-risk (>=90th pct): {patient_out['is_high_risk'].sum():,}  "
      f"({patient_out['is_high_risk'].mean():.1%})")
print(f"  score_percentile — mean={patient_out['score_percentile'].mean():.1f}  "
      f"median={patient_out['score_percentile'].median():.1f}")

# ── File 2 — Race subgroup ────────────────────────────────────────────────────
race_df = df[df["race"].notna()].copy()

rows = []
for race_label in ["White", "Black or African American", "Other Race", "Unknown"]:
    sub = race_df[race_df["race"] == race_label]
    if len(sub) == 0:
        continue
    rows.append({
        "model":                  MODEL_NAME,
        "race":                   race_label,
        "n":                      len(sub),
        "mean_score_percentile":  round(float(sub["score_percentile"].mean()),  2),
        "pct_high_risk":          round(float(sub["is_high_risk"].mean()),       4),
        "median_score_percentile": round(float(sub["score_percentile"].median()), 2),
    })

race_out = pd.DataFrame(rows)
path2 = f"{OUTPUT_DIR}/completeness_race_subgroup.csv"
race_out.to_csv(path2, index=False)

print(f"\n✓ File 2: {path2}")
print(f"\n  {'Race':<35} {'n':>6}  {'Mean pct':>9}  {'Median pct':>11}  {'% High-risk':>12}")
print(f"  {'-'*35} {'-'*6}  {'-'*9}  {'-'*11}  {'-'*12}")
for _, row in race_out.iterrows():
    print(f"  {row['race']:<35} {row['n']:>6,}  "
          f"{row['mean_score_percentile']:>9.1f}  "
          f"{row['median_score_percentile']:>11.1f}  "
          f"{row['pct_high_risk']*100:>11.1f}%")

print(f"\n✓ Integration outputs complete → {OUTPUT_DIR}/")
print(f"  Share both files with the integration lead for cross-model analysis.")