"""
tune.py
-------
Step 4 of the pipeline: hyperparameter tuning.

Uses RandomizedSearchCV (cheaper than GridSearchCV, and in practice finds
near-optimal params in far fewer iterations). Swap in Optuna if you want
Bayesian search — the search space definition below maps 1:1 to an
Optuna `trial.suggest_*` block if you outgrow this.

Run:
    python src/tune.py
"""

import joblib
from scipy.stats import randint, uniform
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from xgboost import XGBClassifier

from feature_engineering import add_features
from preprocessing import clean_data, load_raw_data, split_data
from train import build_preprocessor, evaluate
from sklearn.pipeline import Pipeline

PARAM_DISTRIBUTIONS = {
    "model__n_estimators": randint(150, 600),
    "model__max_depth": randint(3, 8),
    "model__learning_rate": uniform(0.01, 0.2),
    "model__subsample": uniform(0.6, 0.4),        # 0.6 - 1.0
    "model__colsample_bytree": uniform(0.6, 0.4),  # 0.6 - 1.0
    "model__min_child_weight": randint(1, 10),
    "model__gamma": uniform(0, 0.5),
}


def main():
    df = load_raw_data("data/churn_raw.csv")
    df = clean_data(df)
    df = add_features(df)
    X_train, X_test, y_train, y_test = split_data(df)

    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "model",
                XGBClassifier(
                    eval_metric="logloss",
                    random_state=42,
                    scale_pos_weight=scale_pos_weight,
                ),
            ),
        ]
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    search = RandomizedSearchCV(
        pipeline,
        param_distributions=PARAM_DISTRIBUTIONS,
        n_iter=40,                 # bump up if you have compute budget
        scoring="roc_auc",         # optimize the metric that matches business goal
        cv=cv,
        n_jobs=-1,
        random_state=42,
        verbose=2,
    )

    search.fit(X_train, y_train)

    print("\nBest CV ROC-AUC:", search.best_score_)
    print("Best params:")
    for k, v in search.best_params_.items():
        print(f"  {k}: {v}")

    best_pipeline = search.best_estimator_
    evaluate(best_pipeline, X_test, y_test)

    joblib.dump(best_pipeline, "models/churn_pipeline_tuned.joblib")
    print("\nSaved tuned pipeline -> models/churn_pipeline_tuned.joblib")


if __name__ == "__main__":
    main()
