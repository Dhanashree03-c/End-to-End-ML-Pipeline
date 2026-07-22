"""
train.py
--------
Step 3 of the pipeline: model training.

Design choice: we wrap encoding/scaling + the model together in a single
sklearn Pipeline. This is a deliberate, interview-relevant decision:

    1. It prevents train/test leakage (encoders are `fit` only on train fold).
    2. It lets us save ONE artifact (model.joblib) that already knows how
       to handle raw-ish input -> no separate "remember to scale first"
       step at inference time in the API.
    3. It plugs directly into GridSearchCV / cross-validation in tune.py.

Run:
    python src/train.py
"""

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from feature_engineering import add_features
from preprocessing import clean_data, load_raw_data, split_data

NUMERIC_FEATURES = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "avg_monthly_spend",
    "charge_delta",
    "num_sticky_services",
    "high_risk_combo",
    "is_new_customer",
]

CATEGORICAL_FEATURES = [
    "gender",
    "Partner",
    "Dependents",
    "Contract",
    "InternetService",
    "PaymentMethod",
    "PaperlessBilling",
    "TechSupport",
    "OnlineSecurity",
    "tenure_group",
]


def build_preprocessor() -> ColumnTransformer:
    """Encoding/scaling lives here so it's fit only on the training fold."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ]
    )


def build_pipeline(xgb_params: dict | None = None) -> Pipeline:
    default_params = dict(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=42,
    )
    if xgb_params:
        default_params.update(xgb_params)

    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", XGBClassifier(**default_params)),
        ]
    )


def evaluate(pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
    }
    print("\n=== Test set metrics ===")
    for k, v in metrics.items():
        print(f"{k:>10}: {v:.4f}")
    print("\n" + classification_report(y_test, y_pred, target_names=["No churn", "Churn"]))
    return metrics


def main():
    # 1. Load + clean
    df = load_raw_data("data/churn_raw.csv")
    df = clean_data(df)

    # 2. Feature engineering (BEFORE split is fine here since these are
    #    row-wise transforms with no leakage across rows; anything that
    #    aggregates across rows, e.g. target encoding, must fit on train only)
    df = add_features(df)

    # 3. Split
    X_train, X_test, y_train, y_test = split_data(df)

    # 4. Handle class imbalance: weight the minority (churn) class
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    # 5. Build + train pipeline
    pipeline = build_pipeline({"scale_pos_weight": scale_pos_weight})
    pipeline.fit(X_train, y_train)

    # 6. Evaluate
    evaluate(pipeline, X_test, y_test)

    # 7. Persist the full pipeline (preprocessing + model) as one artifact
    joblib.dump(pipeline, "models/churn_pipeline.joblib")
    print("\nSaved trained pipeline -> models/churn_pipeline.joblib")


if __name__ == "__main__":
    main()
