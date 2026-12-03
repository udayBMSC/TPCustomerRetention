"""Shared feature building for the churn model (used by Part B and, later, by copilot.py in Part D).

The same function builds the modelling table from the clean CSVs (Part B) and a one-subscriber row read from
SQLite (Part D), so the model is always scored on identically built features."""
from __future__ import annotations

import numpy as np
import pandas as pd

SNAPSHOT = pd.Timestamp("2026-03-31")      # end of the observation window; churn is measured in April 2026

NUMERIC = ["tenure_months", "age", "add_on_count", "monthly_recharge_inr", "hours_watched_per_week",
           "hd_hours_per_week", "sports_hours_per_week", "channels_watched", "support_calls_90d",
           "n_success_6m", "n_failed_6m", "recency_days"]
CATEGORICAL = ["city", "plan_id", "payment_mode", "auto_renew"]
FEATURES = NUMERIC + CATEGORICAL
LEAKY = ["closure_request_logged", "next_cycle_recharge_inr"]     # not known at prediction time
TARGET = "churned"


def recharge_features(recharges: pd.DataFrame) -> pd.DataFrame:
    """Per subscriber: n_success_6m, n_failed_6m and recency_days (days from 2026-03-31 to the last successful
    recharge; NaN if there is none), from clean recharges dated on or before the snapshot."""
    r = recharges.copy()
    r["recharge_date"] = pd.to_datetime(r["recharge_date"])
    r = r[r["recharge_date"] <= SNAPSHOT]
    ok, bad = r[r["status"] == "success"], r[r["status"] == "failed"]
    out = pd.DataFrame({
        "n_success_6m": ok.groupby("subscriber_id").size(),
        "n_failed_6m": bad.groupby("subscriber_id").size(),
        "recency_days": (SNAPSHOT - ok.groupby("subscriber_id")["recharge_date"].max()).dt.days,
    })
    out.index.name = "subscriber_id"
    return out.reset_index()


def build_model_table(subscribers: pd.DataFrame, recharges: pd.DataFrame) -> pd.DataFrame:
    """Join the three recharge features to each subscriber. No recharge rows -> 0 for both counts (a fact, not
    imputation); recency_days stays missing. SQL NULL / Python None become NaN so the pipeline's imputers see them."""
    subs = subscribers.replace({None: np.nan})
    df = subs.merge(recharge_features(recharges), on="subscriber_id", how="left")
    df["n_success_6m"] = df["n_success_6m"].fillna(0).astype(int)
    df["n_failed_6m"] = df["n_failed_6m"].fillna(0).astype(int)
    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    for c in CATEGORICAL:
        df[c] = df[c].astype(object).where(df[c].notna(), np.nan)
    return df


def load_model_table(clean_dir) -> pd.DataFrame:
    """Build the full modelling table from data/clean/subscribers.csv and data/clean/recharges.csv."""
    subs = pd.read_csv(clean_dir / "subscribers.csv")
    rech = pd.read_csv(clean_dir / "recharges.csv")
    return build_model_table(subs, rech)