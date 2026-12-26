
"""Cross-dataset evaluation: CTU-13 to UNSW-NB15."""

from pathlib import Path

import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

from train import load_botnet_normal_rows, chronological_split

ROOT = Path(__file__).resolve().parent
CTU_PATH = ROOT / "dataset" / "raw" / "capture20110810.binetflow"
UNSW_PATH = ROOT / "dataset" / "raw" / "UNSW_NB15_testing-set.csv"

RESULTS_DIR = ROOT / "results"
MODEL_DIR = ROOT / "models"

FEATURES = ["Dur", "TotBytes", "SrcBytes", "TotPkts"]


def prepare_ctu(data):
    """Create four common numeric features from CTU-13."""
    X = pd.DataFrame(index=data.index)

    X["Dur"] = pd.to_numeric(data["Dur"], errors="coerce")
    X["TotBytes"] = pd.to_numeric(data["TotBytes"], errors="coerce")
    X["SrcBytes"] = pd.to_numeric(data["SrcBytes"], errors="coerce")
    X["TotPkts"] = pd.to_numeric(data["TotPkts"], errors="coerce")

    return X


def prepare_unsw(data):
    """Convert UNSW-NB15 columns into the same four features."""
    X = pd.DataFrame(index=data.index)

    X["Dur"] = pd.to_numeric(data["dur"], errors="coerce")
    X["TotBytes"] = (
        pd.to_numeric(data["sbytes"], errors="coerce")
        + pd.to_numeric(data["dbytes"], errors="coerce")
    )
    X["SrcBytes"] = pd.to_numeric(data["sbytes"], errors="coerce")
    X["TotPkts"] = (
        pd.to_numeric(data["spkts"], errors="coerce")
        + pd.to_numeric(data["dpkts"], errors="coerce")
    )

    return X


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print("\n========== CROSS-DATASET EVALUATION ==========")

    # 1. Load CTU-13
    print("\nLoading CTU-13 dataset...")
    ctu = load_botnet_normal_rows(CTU_PATH)

    # 2. Chronological split
    ctu_train, _ = chronological_split(ctu)

    X_train = prepare_ctu(ctu_train)
    y_train = ctu_train["Target"].astype(int)

    # Fit missing-value replacements using CTU training data only.
    medians = X_train.median().fillna(0)
    X_train = X_train.fillna(medians)

    print("\nCTU training features:", X_train.shape)
    print("CTU training classes:")
    print(y_train.value_counts().rename(index={0: "Normal", 1: "Botnet"}))

    # 3. Train a separate model
    print("\nTraining Random Forest...")
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
        class_weight=None,
    )

    model.fit(X_train, y_train)

    # 4. Load UNSW-NB15 testing data
    print("\nLoading UNSW-NB15 testing dataset...")
    unsw = pd.read_csv(UNSW_PATH, low_memory=False)

    print("UNSW rows:", len(unsw))

    X_unsw = prepare_unsw(unsw)
    y_unsw = pd.to_numeric(unsw["label"], errors="raise").astype(int)

    # Use only CTU training medians for missing values.
    X_unsw = X_unsw.fillna(medians)

    # 5. Evaluate on the independent dataset
    print("\nPredicting UNSW-NB15 records...")
    predictions = model.predict(X_unsw)

    print("\n========== RESULTS ==========")
    print(f"Accuracy: {accuracy_score(y_unsw, predictions):.4f}")

    print("\nConfusion Matrix:")
    print("Rows = Actual, Columns = Predicted")
    print(confusion_matrix(y_unsw, predictions, labels=[0, 1]))

    print("\nClassification Report:")
    print(
        classification_report(
            y_unsw,
            predictions,
            labels=[0, 1],
            target_names=["Normal", "Attack"],
            zero_division=0,
        )
    )

    # 6. Evaluate each UNSW attack category separately
    results = unsw[["attack_cat", "label"]].copy()
    results["predicted"] = predictions

    print("\nAccuracy by UNSW category:")
    for category, group in results.groupby("attack_cat"):
        category_accuracy = accuracy_score(
            group["label"], group["predicted"]
        )
        print(f"{category}: {category_accuracy:.4f} ({len(group)} rows)")

    # 7. Save model separately
    bundle = {
        "model": model,
        "feature_columns": FEATURES,
        "training_medians": medians.to_dict(),
        "training_dataset": "CTU-13",
        "testing_dataset": "UNSW-NB15",
    }

    joblib.dump(
        bundle,
        MODEL_DIR / "cross_dataset_model.joblib",
    )

    results["correct_prediction"] = (
        results["label"] == results["predicted"]
    )

    results.to_csv(
        RESULTS_DIR / "unsw_cross_dataset_predictions.csv",
        index=False,
    )

    print("\nModel saved: models/cross_dataset_model.joblib")
    print("Predictions saved: results/unsw_cross_dataset_predictions.csv")
    print("\nCross-dataset evaluation completed!")


if __name__ == "__main__":
    main()
