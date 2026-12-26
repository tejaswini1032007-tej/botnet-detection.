
"""Final UNSW-NB15 model with feature selection."""

from pathlib import Path
import joblib
import pandas as pd
import matplotlib.pyplot as plt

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
    confusion_matrix,
    classification_report,
)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset" / "raw"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"

TRAIN_FILE = DATA / "UNSW_NB15_training-set.csv"
TEST_FILE = DATA / "UNSW_NB15_testing-set.csv"


def main():
    print("\n========== FINAL UNSW-NB15 MODEL ==========")

    # Load official training and testing datasets.
    train_df = pd.read_csv(TRAIN_FILE, low_memory=False)
    test_df = pd.read_csv(TEST_FILE, low_memory=False)

    X_train = train_df.drop(columns=["id", "attack_cat", "label"])
    y_train = train_df["label"].astype(int)

    X_test = test_df.drop(columns=["id", "attack_cat", "label"])
    y_test = test_df["label"].astype(int)

    categorical_columns = ["proto", "service", "state"]
    numeric_columns = [
        col for col in X_train.columns
        if col not in categorical_columns
    ]

    for col in numeric_columns:
        X_train[col] = pd.to_numeric(X_train[col], errors="coerce")
        X_test[col] = pd.to_numeric(X_test[col], errors="coerce")

    print("Training rows:", len(X_train))
    print("Testing rows:", len(X_test))

    # Fit preprocessing only on official training data.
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

    X_train_encoded = preprocessor.fit_transform(X_train)
    X_test_encoded = preprocessor.transform(X_test)

    feature_names = preprocessor.get_feature_names_out()

    # Find important features using training data only.
    print("\nFinding the top 30 features...")

    selection_model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
    )

    selection_model.fit(X_train_encoded, y_train)

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": selection_model.feature_importances_,
    }).sort_values("Importance", ascending=False)

    selected_features = importance_df.head(30)["Feature"].tolist()

    selected_indices = [
        list(feature_names).index(feature)
        for feature in selected_features
    ]

    X_train_selected = X_train_encoded[:, selected_indices]
    X_test_selected = X_test_encoded[:, selected_indices]

    print("Selected features:", len(selected_indices))

    # Train final Random Forest.
    print("\nTraining final Random Forest...")

    final_model = RandomForestClassifier(
        n_estimators=100,
        max_features="sqrt",
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )

    final_model.fit(X_train_selected, y_train)

    # Evaluate once on the official test dataset.
    print("\nEvaluating on official test data...")

    predictions = final_model.predict(X_test_selected)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions)
    recall = recall_score(y_test, predictions)
    f1 = f1_score(y_test, predictions)

    print("\n========== FINAL TEST RESULTS ==========")
    print(f"Accuracy:  {accuracy * 100:.2f}%")
    print(f"Precision: {precision * 100:.2f}%")
    print(f"Recall:    {recall * 100:.2f}%")
    print(f"F1 Score:  {f1 * 100:.2f}%")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        target_names=["Normal", "Attack"],
    ))

    # Save model and results.
    MODELS.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)

    model_bundle = {
        "preprocessor": preprocessor,
        "selected_indices": selected_indices,
        "selected_features": selected_features,
        "model": final_model,
    }

    joblib.dump(
        model_bundle,
        MODELS / "final_unsw_model.joblib",
    )

    pd.DataFrame({
        "Actual": y_test,
        "Predicted": predictions,
    }).to_csv(
        RESULTS / "final_unsw_predictions.csv",
        index=False,
    )

    importance_df.to_csv(
        RESULTS / "final_unsw_feature_importance.csv",
        index=False,
    )

    metrics = pd.DataFrame([{
        "Accuracy": round(accuracy * 100, 2),
        "Precision": round(precision * 100, 2),
        "Recall": round(recall * 100, 2),
        "F1 Score": round(f1 * 100, 2),
    }])

    metrics.to_csv(
        RESULTS / "final_unsw_metrics.csv",
        index=False,
    )

    print("\nFinal model saved successfully!")
    print("Model: models/final_unsw_model.joblib")
    print("Predictions: results/final_unsw_predictions.csv")
    print("Metrics: results/final_unsw_metrics.csv")
    print("\nFINAL MODEL COMPLETED!")


if __name__ == "__main__":
    main()
