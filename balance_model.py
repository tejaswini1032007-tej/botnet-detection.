
"""Compare class-weight strategies on UNSW-NB15."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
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
    print("\n========== CLASS IMBALANCE EXPERIMENT ==========")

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

    def create_preprocessor():
        return ColumnTransformer([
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

    strategies = {
        "No Class Weight": None,
        "Balanced": "balanced",
        "Balanced Subsample": "balanced_subsample",
    }

    results = []

    for name, weight in strategies.items():
        print(f"\nTraining: {name}")

        pipeline = Pipeline([
            ("preprocessor", create_preprocessor()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=100,
                    max_features="sqrt",
                    random_state=42,
                    n_jobs=-1,
                    class_weight=weight,
                ),
            ),
        ])

        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_val)

        accuracy = accuracy_score(y_val, predictions)
        precision = precision_score(
            y_val, predictions, zero_division=0
        )
        recall = recall_score(
            y_val, predictions, zero_division=0
        )
        f1 = f1_score(
            y_val, predictions, zero_division=0
        )

        results.append({
            "Strategy": name,
            "Accuracy": round(accuracy * 100, 2),
            "Precision": round(precision * 100, 2),
            "Recall": round(recall * 100, 2),
            "F1 Score": round(f1 * 100, 2),
        })

        print(f"Accuracy:  {accuracy * 100:.2f}%")
        print(f"Precision: {precision * 100:.2f}%")
        print(f"Recall:    {recall * 100:.2f}%")
        print(f"F1 Score:  {f1 * 100:.2f}%")

    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values(
        by="F1 Score", ascending=False
    )

    print("\n========== FINAL COMPARISON ==========")
    print(results_df.to_string(index=False))

    RESULTS.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(
        RESULTS / "class_imbalance_comparison.csv",
        index=False,
    )

    print("\nSaved: results/class_imbalance_comparison.csv")
    print("\nClass imbalance experiment completed!")


if __name__ == "__main__":
    main()
