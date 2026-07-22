# End-to-End ML Pipeline — Customer Churn Prediction

A complete, portfolio-ready ML project covering every stage a hiring
manager expects to see: data prep → feature engineering → training →
tuning → deployment. Built around **churn prediction**, but the structure
transfers directly to fraud detection or recommendation systems — swap the
dataset and target column and most of the code stays the same.

## What this project actually does

**The business problem:** subscription and telecom companies lose a
percentage of customers ("churn") every month. It's far cheaper to spot
an at-risk customer early and offer them a retention deal than to acquire
a brand-new customer from scratch. So the question this project answers,
for any given customer, is:

> "Based on their account — contract type, monthly bill, tenure, which
> add-on services they have, how they pay — how likely are they to
> cancel next month?"

**How it gets there, in one sentence per stage:**

| Stage | What happens |
|---|---|
| Data | Customer account records — one row per customer, with a `Churn: Yes/No` label from history |
| Preprocessing | Clean up missing/malformed values, encode the target, split into train/test |
| Feature engineering | Turn raw columns into signals that better match how churn actually behaves (e.g. tenure buckets, a flag for the classic "month-to-month + electronic check" high-risk combo) |
| Training | An XGBoost model learns which combinations of features historically predicted churn |
| Tuning | Systematically search for the model settings that generalize best, instead of guessing |
| Deployment | Wrap the trained model in a web API, so any other piece of software can send a customer's details and instantly get back a risk score |

The end result is a **working service**: send it a customer's profile,
it sends back a churn probability. That's exactly what you tested in the
`/docs` page.

## Sample result walkthrough (what you actually ran)

When you called `POST /predict` with this customer profile —

```json
{
  "gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No",
  "tenure": 2, "Contract": "Month-to-month", "InternetService": "Fiber optic",
  "PaymentMethod": "Electronic check", "PaperlessBilling": "Yes",
  "TechSupport": "No", "OnlineSecurity": "No",
  "MonthlyCharges": 89.9, "TotalCharges": 180.5
}
```

— the API returned:

```json
{
  "churn_probability": 0.9611,
  "churn_prediction": "Yes",
  "risk_tier": "High"
}
```

**What that means:** this customer has only been around 2 months, is on
a month-to-month contract, pays by electronic check, and has no
tech support or online security add-ons — exactly the risk factors
encoded in `feature_engineering.py`'s `high_risk_combo` and
`is_new_customer` flags. The model is 96% confident this customer will
churn, and the API labels them `"High"` risk so a retention team could
prioritize reaching out.

Change the input to a loyal-customer profile — long tenure, two-year
contract, automatic bank transfer, both add-ons active — and
`churn_probability` should drop sharply, often below 0.1. That
directional sanity check (risk factors up → probability up, risk factors
down → probability down) is a quick way to confirm the model learned
something sensible rather than memorizing noise.

### What each `/docs` endpoint is for

- **`GET /health`** — no input by design. It's a status check ("is the
  server running, is the model loaded?"), not a prediction. Used by
  monitoring tools or load balancers, not by end users.
- **`POST /predict`** — this is the actual product. The editable JSON box
  in the Swagger UI *is* the input form — edit the values, click
  **Execute**, and the response box below shows the model's output. The
  auto-generated `/docs` page (Swagger UI) exists purely so you can test
  the API by hand in a browser, without needing `curl` or Postman.

## Why this project matters

Most candidates submit a single Jupyter notebook that ends at
`model.fit()`. That signals "I can follow a tutorial," not "I can ship."
This structure signals the opposite, because it demonstrates:

| Skill                        | Where it shows up              |
|-------------------------------|---------------------------------|
| Clean data handling           | `src/preprocessing.py`         |
| Domain-driven feature design  | `src/feature_engineering.py`   |
| Leakage-safe pipelines        | `ColumnTransformer` in `train.py` |
| Proper evaluation             | precision/recall/F1/ROC-AUC, not just accuracy |
| Systematic tuning             | `src/tune.py` (RandomizedSearchCV) |
| Production thinking           | `api/main.py`, Dockerfile, schema validation |

## Project structure

```
churn-ml-pipeline/
├── data/
│   ├── generate_data.py      # synthetic dataset (swap for real CSV)
│   └── churn_raw.csv         # generated on first run
├── src/
│   ├── preprocessing.py      # cleaning, missing values, split
│   ├── feature_engineering.py# derived features
│   ├── train.py              # pipeline + XGBoost training + eval
│   └── tune.py               # hyperparameter search
├── api/
│   └── main.py               # FastAPI serving layer
├── models/
│   └── churn_pipeline.joblib # saved artifact (created by train.py)
├── requirements.txt
├── Dockerfile
├── sample_request.json
└── README.md
```

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Step-by-step build guide

### 1. Get data
```bash
python data/generate_data.py
```
This creates a synthetic but realistic telecom churn dataset
(`data/churn_raw.csv`). **For your actual portfolio project, replace this
with a real dataset** — e.g. the Kaggle "Telco Customer Churn" dataset —
so you can speak to real-world data quirks in interviews. Just make sure
column names match, or edit `preprocessing.py`/`feature_engineering.py`
accordingly.

### 2. Preprocessing (`src/preprocessing.py`)
- Fixes dtypes (`TotalCharges` arrives as string with blanks in real Telco
  data — a classic "gotcha" worth mentioning in interviews).
- Imputes missing values with median (robust to outliers vs. mean).
- Encodes the target as 0/1.
- Drops the ID column (would leak row identity into the model otherwise).
- Stratified train/test split, so class balance is preserved in both sets.

**Interview talking point:** encoding/scaling is deliberately *not* done
here — it happens inside the sklearn Pipeline in `train.py` so it's fit
only on the training fold. Doing it before the split is a subtle and
common leakage bug.

### 3. Feature engineering (`src/feature_engineering.py`)
This is the step most tutorials skip, and it's usually where real
accuracy gains come from:
- `tenure_group`: churn risk is non-linear over tenure, so bucketing helps
  tree models split on it more efficiently.
- `avg_monthly_spend` / `charge_delta`: captures whether a customer's
  current bill is drifting up relative to their history.
- `num_sticky_services`: services like tech support / online security are
  known retention levers.
- `high_risk_combo`: encodes a known domain interaction (month-to-month
  contract + electronic check payment is the classic high-churn combo).
- `is_new_customer`: the first 90 days is typically the highest-risk churn
  window — worth flagging explicitly rather than relying on the model to
  discover it from raw tenure alone.

Run it standalone to sanity check:
```bash
python src/feature_engineering.py
```

### 4. Model training (`src/train.py`)
```bash
python src/train.py
```
What it does:
- Builds a `ColumnTransformer` (StandardScaler for numeric, OneHotEncoder
  for categorical) wrapped in a single sklearn `Pipeline` with an
  `XGBClassifier`.
- Computes `scale_pos_weight` to handle class imbalance (more "No churn"
  than "Churn" rows) — cheaper and often as effective as SMOTE.
- Evaluates with **accuracy, precision, recall, F1, and ROC-AUC** — not
  just accuracy, which is misleading on imbalanced classes.
- Saves the *entire* pipeline (preprocessing + model) as one
  `.joblib` file, so the API doesn't need to duplicate encoding logic.

**Why XGBoost over a plain neural net here:** tabular data with mixed
categorical/numeric features and <100k rows is exactly where gradient-
boosted trees consistently beat deep nets in practice — this is itself a
good interview talking point about picking the right tool, not just the
trendiest one. If you want to also show NN experience, add a
`build_nn_pipeline()` using `keras`/`torch` alongside `build_pipeline()`
and compare ROC-AUC between the two in your README/notebook.

### 5. Hyperparameter tuning (`src/tune.py`)
```bash
python src/tune.py
```
- Uses `RandomizedSearchCV` over `n_estimators`, `max_depth`,
  `learning_rate`, `subsample`, `colsample_bytree`, `min_child_weight`,
  `gamma` — the parameters that matter most for XGBoost.
- 5-fold stratified CV, optimizing ROC-AUC (matches the business goal of
  ranking customers by churn risk, not just binary classification).
- Saves the tuned pipeline separately (`churn_pipeline_tuned.joblib`) so
  you can compare against the baseline before promoting it to
  `churn_pipeline.joblib` for deployment.

**Swap-in for Optuna:** if you want Bayesian optimization instead of
random search, the `PARAM_DISTRIBUTIONS` dict maps almost 1:1 onto
`trial.suggest_int` / `trial.suggest_float` calls in an Optuna objective
function.

### 6. Deployment API (`api/main.py`)
```bash
uvicorn api.main:app --reload --port 8000
```
- FastAPI with **Pydantic schema validation** — invalid input (e.g. an
  unexpected category, negative charges) is rejected with a 422 before it
  ever reaches the model.
- Model loaded once at startup via a `lifespan` context manager, not
  per-request.
- `_add_derived_features()` mirrors `feature_engineering.py` exactly, so
  training and inference stay consistent (a common source of silent bugs
  in real deployments — training/serving skew).
- Returns probability, binary prediction, and a `risk_tier` — richer than
  a bare 0/1, and more useful for a downstream retention team.

Test it:
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d @sample_request.json
```
Interactive docs: http://localhost:8000/docs

### 7. Containerize (optional but recommended for portfolio credibility)
```bash
docker build -t churn-api .
docker run -p 8000:8000 churn-api
```

## Evaluation checklist before calling this "done"

- [ ] Confusion matrix reviewed, not just aggregate accuracy
- [ ] Precision/recall tradeoff discussed relative to business cost
      (e.g. cost of a false negative — losing a customer — vs. cost of a
      false positive — an unnecessary retention offer)
- [ ] Feature importances plotted (`pipeline.named_steps["model"].feature_importances_`)
      and sanity-checked against domain intuition
- [ ] Baseline model (e.g. logistic regression) compared against XGBoost
      to prove the added complexity is justified
- [ ] API tested with malformed/edge-case input, not just the happy path

## Talking points for interviews

1. **"Why not just use accuracy?"** — Class imbalance (62/38 split here,
   often worse in real fraud data) makes a "predict majority class"
   baseline look deceptively good. ROC-AUC and recall matter more.
2. **"How did you avoid data leakage?"** — Encoders/scalers are fit only
   on the training fold via the sklearn Pipeline; feature engineering is
   row-wise only (no cross-row aggregation done pre-split).
3. **"How would this scale?"** — Swap `joblib` local loading for a model
   registry (MLflow), add request logging, add drift monitoring on input
   feature distributions over time, and add a retraining trigger.
4. **"What would you improve given more time?"** — SHAP values for
   per-prediction explainability, A/B test the tuned vs baseline model in
   production, and add a feature store if multiple models need the same
   engineered features.

## Adapting this template

| Use case            | What changes                                                        |
|----------------------|----------------------------------------------------------------------|
| Fraud detection       | Target becomes `is_fraud`; add heavier class-imbalance handling (SMOTE/undersampling), optimize for recall at fixed precision |
| Recommendation system | Reframe as ranking/collaborative filtering; swap XGBoost classifier for implicit-feedback matrix factorization or a two-tower NN |
