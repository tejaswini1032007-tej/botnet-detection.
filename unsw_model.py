
"""UNSW-NB15 independent training and testing."""

from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset" / "raw"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

TRAIN_FILE = DATA / "UNSW_NB15_training-set.csv"
TEST_FILE = DATA / "UNSW_NB15_testing-set.csv"


def main():
    print("\n========== UNSW-NB15 MODEL TRAINING ==========")

    # 1. Load datasets
    print("\nLoading training and testing datasets...")

    train = pd.read_csv(TRAIN_FILE, low_memory=False)
    test = pd.read_csv(TEST_FILE, low_memory=False)

    print("Training shape:", train.shape)
    print("Testing shape:", test.shape)

    # 2. Separate features and target
    # Drop id and attack_cat to avoid using identifiers
    # or attack-category information as input.
    drop_columns = ["id", "attack_cat", "label"]

    X_train = train.drop(columns=drop_columns)
    X_test = test.drop(columns=drop_columns)

    y_train = train["label"].astype(int)
    y_test = test["label"].astype(int)

    # 3. Identify categorical and numeric columns
    categorical_columns = ["proto", "service", "state"]

    numeric_columns = [
        col for col in X_train.columns
        if col not in categorical_columns
    ]

    for col in numeric_columns:
        X_train[col] = pd.to_numeric(
            X_train[col], errors="coerce"
        )
        X_test[col] = pd.to_numeric(
            X_test[col], errors="coerce"
        )

    # 4. Preprocessing
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_columns),
        ("categorical", categorical_pipeline, categorical_columns)
    ])

    # 5. Random Forest model
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        ))
    ])

    print("\nTraining Random Forest...")
    model.fit(X_train, y_train)

    # 6. Testing
    print("\nTesting on unseen UNSW-NB15 test data...")
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print("\n========== MODEL RESULTS ==========")
    print(f"Accuracy: {accuracy * 100:.2f}%")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        target_names=["Normal", "Attack"],
        zero_division=0
    ))

    # 7. Save model
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        model,
        MODEL_DIR / "unsw_intrusion_model.joblib"
    )

    # 8. Save predictions
    output = test[["label", "attack_cat"]].copy()
    output["predicted"] = predictions

    output.to_csv(
        RESULTS_DIR / "unsw_model_predictions.csv",
        index=False
    )

    print("\nModel saved: models/unsw_intrusion_model.joblib")
    print("Predictions saved: results/unsw_model_predictions.csv")
    print("\nTraining and testing completed!")


if __name__ == "__main__":
    main()
