import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd

def day_after_death_distribution(flagged_death_before_visit):
    os.makedirs("EDA", exist_ok=True)
    
    df = flagged_death_before_visit.copy()
    df["death_date"]      = pd.to_datetime(df["death_date"],      utc=True).dt.tz_localize(None)
    df["last_visit_date"] = pd.to_datetime(df["last_visit_date"], utc=True).dt.tz_localize(None)
    df["days_after_death"] = (df["last_visit_date"] - df["death_date"]).dt.days

    fig, axes = plt.subplots(1, 2, figsize=(18, 5))
    fig.suptitle("Distribution of Days Between Death Date and Last Visit Date", fontsize=14)

    axes[0].hist(df["days_after_death"], bins=50, color="steelblue", edgecolor="white")
    axes[0].set_title("Full Distribution")
    axes[0].set_xlabel("Days After Death")
    axes[0].set_ylabel("Count")

    short = df[df["days_after_death"] <= 90]
    axes[1].hist(short["days_after_death"], bins=30, color="seagreen", edgecolor="white")
    axes[1].set_title("Zoomed: 0–90 Days (Admin Lag Zone)")
    axes[1].set_xlabel("Days After Death")
    axes[1].set_ylabel("Count")

    plt.tight_layout()
    plt.savefig("EDA/days_after_death_distribution.png", dpi=150)
    plt.close()

    # Summary stats to CSV
    summary = df["days_after_death"].describe().round(1).reset_index()
    summary.columns = ["statistic", "value"]

    thresholds = pd.DataFrame([
        {"statistic": "≤ 7 days",   "value": (df["days_after_death"] <=   7).sum()},
        {"statistic": "≤ 30 days",  "value": (df["days_after_death"] <=  30).sum()},
        {"statistic": "≤ 90 days",  "value": (df["days_after_death"] <=  90).sum()},
        {"statistic": "> 90 days",  "value": (df["days_after_death"] >   90).sum()},
        {"statistic": "> 365 days", "value": (df["days_after_death"] >  365).sum()},
    ])

    pd.concat([summary, thresholds], ignore_index=True) \
      .to_csv("EDA/days_after_death_summary.csv", index=False)



flagged_death_before_visit = pd.read_csv("flagged_death_before_visit.csv")
day_after_death_distribution(flagged_death_before_visit)