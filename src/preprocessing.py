"""
preprocessing.py
----------------
Step 1 of the pipeline: cleaning & preparing raw data.

Responsibilities of THIS file only:
    - load raw data
    - fix dtypes
    - handle missing values
    - drop leakage / ID columns
    - train/test split

Feature engineering (creating NEW columns) lives in feature_engineering.py
Encoding/scaling (turning columns into numbers) lives inside the sklearn
Pipeline built in train.py — keeping it there avoids train/test leakage,
since fit() only ever sees the training fold.
"""

import pandas as pd
from sklearn.model_selection import train_test_split

TARGET = "Churn"
ID_COL = "customerID"


def load_raw_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # TotalCharges sometimes arrives as string with blanks in real Telco data
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # Impute missing numeric values with median (robust to outliers)
    for col in ["TotalCharges", "MonthlyCharges", "tenure"]:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    # Encode target as 0/1
    df[TARGET] = (df[TARGET] == "Yes").astype(int)

    # Drop ID column — it has no predictive value and would leak row identity
    if ID_COL in df.columns:
        df = df.drop(columns=[ID_COL])

    return df


def split_data(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    df = load_raw_data("data/churn_raw.csv")
    df = clean_data(df)
    print(df.info())
    print(df[TARGET].value_counts())
