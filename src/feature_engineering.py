"""
feature_engineering.py
-----------------------
Step 2 of the pipeline: creating NEW predictive signals from raw columns.

This is the step most tutorials skip — but it's often where the biggest
accuracy gains come from, because it encodes domain knowledge the raw
columns don't express on their own.
"""

import numpy as np
import pandas as pd


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # 1. Tenure buckets — churn risk is highly non-linear w.r.t. tenure
    df["tenure_group"] = pd.cut(
        df["tenure"],
        bins=[-1, 6, 12, 24, 48, 72],
        labels=["0-6mo", "6-12mo", "1-2yr", "2-4yr", "4-6yr"],
    ).astype(str)

    # 2. Average charge per month of tenure (protects against div-by-zero)
    df["avg_monthly_spend"] = df["TotalCharges"] / df["tenure"].replace(0, 1)

    # 3. Spend momentum: is the customer currently paying more than their
    #    historical average? (rising cost -> higher churn risk)
    df["charge_delta"] = df["MonthlyCharges"] - df["avg_monthly_spend"]

    # 4. Number of "sticky" services the customer has opted into
    #    (support/security services are known retention drivers)
    sticky_cols = ["TechSupport", "OnlineSecurity"]
    df["num_sticky_services"] = (df[sticky_cols] == "Yes").sum(axis=1)

    # 5. High-risk contract flag (domain knowledge: month-to-month + electronic
    #    check is the single strongest churn combo in telecom data)
    df["high_risk_combo"] = (
        (df["Contract"] == "Month-to-month")
        & (df["PaymentMethod"] == "Electronic check")
    ).astype(int)

    # 6. Is a new customer (first 90 days -> highest churn window)
    df["is_new_customer"] = (df["tenure"] <= 3).astype(int)

    return df


if __name__ == "__main__":
    from preprocessing import load_raw_data, clean_data

    df = load_raw_data("data/churn_raw.csv")
    df = clean_data(df)
    df = add_features(df)
    print(df.head())
    print("\nNew columns:", set(df.columns))
