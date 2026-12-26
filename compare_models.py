
"""Compare machine learning algorithms on UNSW-NB15."""

from pathlib import Path

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.tree import DecisionTreeClassifier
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

    print("\n========== MODEL COMPARISON ==========")

    # 1. Load training dataset
    df = pd.read_csv(TRAIN_FILE, low_memory=False)

    X = df.drop(columns=["id", "attack_cat", "label"])
    y = df["label"].astype(int)

    categorical_columns = ["proto", "service", "state"]

    numeric_columns = [
        col for col in X.columns
        if col not in categorical_columns
    ]

    # 2. Convert numeric columns
    for col in numeric_columns:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    # 3. Split training data into training and validation
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    print("Training rows:", len(X_train))
    print("Validation rows:", len(X_val))

    # 4. Preprocessing
    def create_preprocessor():

        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median"))
        ])

        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ])

        return ColumnTransformer([
            ("numeric", numeric_pipeline, numeric_columns),
            ("categorical", categorical_pipeline, categorical_columns)
        ])

    # 5. Algorithms
    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        ),

        "Extra Trees": ExtraTreesClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        ),

        "Decision Tree": DecisionTreeClassifier(
            random_state=42
        ),
    }

    results = []

    # 6. Train and evaluate
    for name, classifier in models.items():

        print(f"\nTraining {name}...")

        pipeline = Pipeline([
            ("preprocessor", create_preprocessor()),
            ("classifier", classifier)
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
            "Algorithm": name,
            "Accuracy": round(accuracy * 100, 2),
            "Precision": round(precision * 100, 2),
            "Recall": round(recall * 100, 2),
            "F1 Score": round(f1 * 100, 2),
        })

        print(f"Accuracy: {accuracy * 100:.2f}%")
        print(f"Precision: {precision * 100:.2f}%")
        print(f"Recall: {recall * 100:.2f}%")
        print(f"F1 Score: {f1 * 100:.2f}%")

    # 7. Compare results
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values(
        by="Accuracy", ascending=False
    )

    print("\n========== FINAL COMPARISON ==========")
    print(results_df.to_string(index=False))

    RESULTS.mkdir(parents=True, exist_ok=True)

    results_df.to_csv(
        RESULTS / "model_comparison.csv",
        index=False
    )

    print("\nSaved: results/model_comparison.csv")
    print("\nModel comparison completed!")


if __name__ == "__main__":
    main()
