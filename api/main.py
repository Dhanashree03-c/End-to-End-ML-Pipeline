"""
api/main.py
-----------
Step 5 of the pipeline: deployment.

Serves the trained pipeline (preprocessing + model bundled together)
behind a REST API.

Run locally:
    uvicorn api.main:app --reload --port 8000

Then test:
    curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d @sample_request.json

Docs (auto-generated):
    http://localhost:8000/docs
"""

from contextlib import asynccontextmanager
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = "models/churn_pipeline.joblib"

ml_artifacts = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load model once at startup, not per-request (expensive to reload each time)
    try:
        ml_artifacts["pipeline"] = joblib.load(MODEL_PATH)
    except FileNotFoundError as e:
        raise RuntimeError(
            f"Model not found at {MODEL_PATH}. Run `python src/train.py` first."
        ) from e
    yield
    ml_artifacts.clear()


app = FastAPI(
    title="Customer Churn Prediction API",
    description="Predicts probability of customer churn from account features.",
    version="1.0.0",
    lifespan=lifespan,
)


class CustomerFeatures(BaseModel):
    gender: Literal["Male", "Female"]
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: Literal["Yes", "No"]
    Dependents: Literal["Yes", "No"]
    tenure: int = Field(ge=0, le=100, description="Months as a customer")
    Contract: Literal["Month-to-month", "One year", "Two year"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    PaperlessBilling: Literal["Yes", "No"]
    TechSupport: Literal["Yes", "No", "No internet service"]
    OnlineSecurity: Literal["Yes", "No", "No internet service"]
    MonthlyCharges: float = Field(gt=0)
    TotalCharges: float = Field(ge=0)

    class Config:
        json_schema_extra = {
            "example": {
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "No",
                "Dependents": "No",
                "tenure": 2,
                "Contract": "Month-to-month",
                "InternetService": "Fiber optic",
                "PaymentMethod": "Electronic check",
                "PaperlessBilling": "Yes",
                "TechSupport": "No",
                "OnlineSecurity": "No",
                "MonthlyCharges": 89.9,
                "TotalCharges": 180.5,
            }
        }


class PredictionResponse(BaseModel):
    churn_probability: float
    churn_prediction: Literal["Yes", "No"]
    risk_tier: Literal["Low", "Medium", "High"]


def _add_derived_features(row: pd.DataFrame) -> pd.DataFrame:
    """Mirrors src/feature_engineering.py so inference matches training exactly."""
    row["tenure_group"] = pd.cut(
        row["tenure"],
        bins=[-1, 6, 12, 24, 48, 72],
        labels=["0-6mo", "6-12mo", "1-2yr", "2-4yr", "4-6yr"],
    ).astype(str)
    row["avg_monthly_spend"] = row["TotalCharges"] / row["tenure"].replace(0, 1)
    row["charge_delta"] = row["MonthlyCharges"] - row["avg_monthly_spend"]
    sticky_cols = ["TechSupport", "OnlineSecurity"]
    row["num_sticky_services"] = (row[sticky_cols] == "Yes").sum(axis=1)
    row["high_risk_combo"] = (
        (row["Contract"] == "Month-to-month") & (row["PaymentMethod"] == "Electronic check")
    ).astype(int)
    row["is_new_customer"] = (row["tenure"] <= 3).astype(int)
    return row


def _risk_tier(prob: float) -> str:
    if prob < 0.33:
        return "Low"
    if prob < 0.66:
        return "Medium"
    return "High"


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "pipeline" in ml_artifacts}


@app.post("/predict", response_model=PredictionResponse)
def predict(features: CustomerFeatures):
    pipeline = ml_artifacts.get("pipeline")
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    row = pd.DataFrame([features.model_dump()])
    row = _add_derived_features(row)

    try:
        proba = float(pipeline.predict_proba(row)[0, 1])
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction failed: {e}")

    return PredictionResponse(
        churn_probability=round(proba, 4),
        churn_prediction="Yes" if proba >= 0.5 else "No",
        risk_tier=_risk_tier(proba),
    )
