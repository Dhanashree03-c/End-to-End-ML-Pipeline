"""
generate_data.py
----------------
Generates a realistic synthetic telecom customer-churn dataset.

In a real project you would replace this with:
    df = pd.read_csv("Telco-Customer-Churn.csv")   # e.g. Kaggle dataset

This script exists so the whole pipeline is runnable end-to-end
without needing an external download.
"""

import numpy as np
import pandas as pd

RANDOM_STATE = 42


def generate_churn_dataset(n_rows: int = 5000) -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_STATE)

    gender = rng.choice(["Male", "Female"], n_rows)
    senior_citizen = rng.choice([0, 1], n_rows, p=[0.84, 0.16])
    partner = rng.choice(["Yes", "No"], n_rows, p=[0.48, 0.52])
    dependents = rng.choice(["Yes", "No"], n_rows, p=[0.30, 0.70])

    tenure = rng.integers(0, 73, n_rows)  # months, 0-72
    contract = rng.choice(
        ["Month-to-month", "One year", "Two year"], n_rows, p=[0.55, 0.24, 0.21]
    )
    internet_service = rng.choice(
        ["DSL", "Fiber optic", "No"], n_rows, p=[0.34, 0.44, 0.22]
    )
    payment_method = rng.choice(
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
        n_rows,
    )
    paperless_billing = rng.choice(["Yes", "No"], n_rows, p=[0.59, 0.41])
    tech_support = rng.choice(["Yes", "No", "No internet service"], n_rows)
    online_security = rng.choice(["Yes", "No", "No internet service"], n_rows)

    monthly_charges = np.round(rng.uniform(18, 120, n_rows), 2)
    total_charges = np.round(monthly_charges * tenure + rng.normal(0, 50, n_rows), 2)
    total_charges = np.clip(total_charges, 0, None)

    # ---- Build churn probability from a realistic latent signal ----
    # (this is what makes the ML problem "learnable" rather than pure noise)
    logit = (
        -1.2
        + 1.8 * (contract == "Month-to-month")
        + 0.9 * (internet_service == "Fiber optic")
        + 0.6 * (payment_method == "Electronic check")
        - 0.035 * tenure
        + 0.01 * (monthly_charges - 60)
        + 0.5 * (tech_support == "No")
        + 0.3 * senior_citizen
        - 0.4 * (partner == "Yes")
    )
    prob_churn = 1 / (1 + np.exp(-logit))
    churn = rng.binomial(1, prob_churn)

    df = pd.DataFrame(
        {
            "customerID": [f"C{i:05d}" for i in range(n_rows)],
            "gender": gender,
            "SeniorCitizen": senior_citizen,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "Contract": contract,
            "InternetService": internet_service,
            "PaymentMethod": payment_method,
            "PaperlessBilling": paperless_billing,
            "TechSupport": tech_support,
            "OnlineSecurity": online_security,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges,
            "Churn": np.where(churn == 1, "Yes", "No"),
        }
    )

    # Inject a few missing values to simulate real-world messiness
    missing_idx = rng.choice(n_rows, size=int(0.02 * n_rows), replace=False)
    df.loc[missing_idx, "TotalCharges"] = np.nan

    return df


if __name__ == "__main__":
    df = generate_churn_dataset()
    out_path = "data/churn_raw.csv"
    df.to_csv(out_path, index=False)
    print(f"Generated {len(df)} rows -> {out_path}")
    print(df["Churn"].value_counts(normalize=True))
