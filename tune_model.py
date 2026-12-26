
"""Tune Random Forest on UNSW-NB15 training data using validation only."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset" / "raw"
RESULTS = ROOT / "results"

TRAIN_FILE = DATA / "UNSW_NB15_training-set.csv"


def main():
    print("\n========== RANDOM FOREST TUNING ==========")

    df = pd.read_csv(TRAIN_FILE, low_memory=False)

    X = df.drop(columns=["id", "attack_cat", "label"])
    y = df["label"].astype(int)

    categorical_columns = ["proto", "service", "state"]
    numeric_columns = [
        col for col in X.columns if col not in categorical_columns
    ]

    for col in numeric_columns:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    preprocessor = ColumnTransformer([
        (
            "numeric",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median"))
            ]),
            numeric_columns,
        ),
        (
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore")),
            ]),
            categorical_columns,
        ),
    ])

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        (
            "classifier",
            RandomForestClassifier(
                random_state=42,
                n_jobs=-1,
                class_weight="balanced",
            ),
        ),
    ])

    parameters = {
        "classifier__n_estimators": [100, 200, 300],
        "classifier__max_depth": [None, 15, 25, 35],
        "classifier__min_samples_split": [2, 5, 10],
        "classifier__min_samples_leaf": [1, 2, 4],
        "classifier__max_features": ["sqrt", "log2"],
    }

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=parameters,
        n_iter=12,
        scoring="f1",
        cv=3,
        random_state=42,
        n_jobs=-1,
        verbose=1,
    )

    print("\nSearching for the best parameters...")
    search.fit(X_train, y_train)

    best_model = search.best_estimator_
    predictions = best_model.predict(X_val)

    print("\n========== BEST PARAMETERS ==========")
    print(search.best_params_)

    print("\n========== VALIDATION RESULTS ==========")
    print(f"Accuracy:  {accuracy_score(y_val, predictions) * 100:.2f}%")
    print(f"Precision: {precision_score(y_val, predictions) * 100:.2f}%")
    print(f"Recall:    {recall_score(y_val, predictions) * 100:.2f}%")
    print(f"F1 Score:  {f1_score(y_val, predictions) * 100:.2f}%")

    RESULTS.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(search.cv_results_).to_csv(
        RESULTS / "random_forest_tuning_results.csv",
        index=False,
    )

    print("\nSaved: results/random_forest_tuning_results.csv")
    print("\nRandom Forest tuning completed!")


if __name__ == "__main__":
    main()
