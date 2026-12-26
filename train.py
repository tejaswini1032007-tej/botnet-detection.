"""Train and evaluate the chronological CTU-13 Random Forest baseline.

Run from the project root:
    python train.py
"""

from __future__ import annotations

import json
import os
import warnings
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.preprocessing import (
    fit_training_preprocessing,
    make_target,
    transform_with_training_schema,
)

ROOT = Path(__file__).resolve().parent
RAW_DATA = ROOT / "dataset" / "raw" / "capture20110810.binetflow"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
MODEL_PATH = MODEL_DIR / "botnet_detection_model.joblib"

CHUNK_SIZE = 250_000
TEST_FRACTION = 0.20
RANDOM_STATE = 42


def load_botnet_normal_rows(path: Path) -> pd.DataFrame:
    """Read the large .binetflow file in chunks and retain Botnet/Normal rows."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    kept_chunks = []
    total_rows = 0

    for chunk in pd.read_csv(path, chunksize=CHUNK_SIZE, low_memory=False):
        total_rows += len(chunk)
        labels = chunk["Label"].astype("string")
        mask = labels.str.contains("Botnet|Normal", case=False, na=False)
        selected = chunk.loc[mask].copy()
        if not selected.empty:
            kept_chunks.append(selected)

    if not kept_chunks:
        raise ValueError("No Botnet or Normal records were found in the raw dataset.")

    filtered = pd.concat(kept_chunks, ignore_index=True)
    filtered["Target"] = make_target(filtered["Label"])

    print(f"Rows read from source: {total_rows:,}")
    print(f"Botnet/Normal rows retained: {len(filtered):,}")
    print(
        "Class counts:",
        filtered["Target"].value_counts().sort_index().rename(
            index={0: "Normal", 1: "Botnet"}
        ).to_dict(),
    )
    return filtered


def chronological_split(data: pd.DataFrame):
    """Sort by StartTime, then reserve the latest 20% for testing."""
    if "StartTime" not in data.columns:
        raise ValueError("The dataset must contain a StartTime column.")

    working = data.copy()
    working["_parsed_time"] = pd.to_datetime(
        working["StartTime"], errors="coerce", utc=True
    )
    invalid_time_count = int(working["_parsed_time"].isna().sum())
    working = working.sort_values(
        "_parsed_time", kind="mergesort", na_position="last"
    ).reset_index(drop=True)

    split_at = int(len(working) * (1 - TEST_FRACTION))
    if split_at <= 0 or split_at >= len(working):
        raise ValueError("Not enough records to create chronological train/test sets.")

    train_data = working.iloc[:split_at].drop(columns="_parsed_time")
    test_data = working.iloc[split_at:].drop(columns="_parsed_time")

    if train_data["Target"].nunique() < 2:
        raise ValueError("Training partition contains only one class.")
    if test_data["Target"].nunique() < 2:
        warnings.warn(
            "Chronological test partition contains only one class; "
            "interpret class-specific metrics carefully."
        )

    print(f"Invalid/unparsed timestamps: {invalid_time_count:,}")
    print(f"Chronological training rows: {len(train_data):,}")
    print(f"Chronological testing rows: {len(test_data):,}")
    return train_data, test_data


def evaluate(name, y_true, y_pred):
    labels = [0, 1]
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=["Normal", "Botnet"],
        output_dict=True,
        zero_division=0,
    )

    print(f"\n{name}")
    print(f"Accuracy : {accuracy_score(y_true, y_pred):.6f}")
    print(f"Precision: {precision_score(y_true, y_pred, zero_division=0):.6f}")
    print(f"Recall   : {recall_score(y_true, y_pred, zero_division=0):.6f}")
    print(f"F1       : {f1_score(y_true, y_pred, zero_division=0):.6f}")
    print("Confusion matrix [rows=actual, columns=predicted]:")
    print(cm)
    print(pd.DataFrame(report).transpose().round(4))
    return cm, report


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    data = load_botnet_normal_rows(RAW_DATA)
    train_data, test_data = chronological_split(data)

    # Fit medians and one-hot feature schema ONLY on training rows.
    X_train, training_medians, feature_columns = fit_training_preprocessing(
        train_data
    )
    X_test = transform_with_training_schema(
        test_data, training_medians, feature_columns
    )
    y_train = train_data["Target"].astype("int8")
    y_test = test_data["Target"].astype("int8")

    print(f"\nTraining feature count: {len(feature_columns)}")
    print("Training-only numeric medians:", training_medians)
    print("Train matrix:", X_train.shape)
    print("Test matrix :", X_test.shape)

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight=None,
    )
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    cm, report = evaluate("Chronological holdout evaluation", y_test, predictions)

    # Additional diagnostic: remove exact feature rows also present in training.
    train_hashes = set(pd.util.hash_pandas_object(X_train, index=False))
    test_hashes = pd.util.hash_pandas_object(X_test, index=False)
    unique_mask = ~test_hashes.isin(train_hashes)
    X_test_unique = X_test.loc[unique_mask]
    y_test_unique = y_test.loc[unique_mask]

    print(
        f"\nExact feature duplicates removed from test diagnostic: "
        f"{int((~unique_mask).sum()):,}"
    )
    print(f"Unique test rows retained: {len(X_test_unique):,}")

    unique_predictions = model.predict(X_test_unique)
    unique_cm, unique_report = evaluate(
        "Chronological holdout after exact train/test feature deduplication",
        y_test_unique,
        unique_predictions,
    )

    importance = pd.DataFrame(
        {
            "Feature": feature_columns,
            "Importance": model.feature_importances_,
        }
    ).sort_values("Importance", ascending=False)
    importance.to_csv(RESULTS_DIR / "feature_importance.csv", index=False)

    # Keep the keys expected by the existing Streamlit app.
    model_bundle = {
        "model": model,
        "feature_columns": feature_columns,
        "training_medians": training_medians,
        "metadata": {
            "dataset": "CTU-13 capture20110810.binetflow",
            "split": "chronological",
            "test_fraction": TEST_FRACTION,
            "random_state": RANDOM_STATE,
            "label_mapping": {"Normal": 0, "Botnet": 1},
            "numeric_columns": [
                "Dur", "Sport", "Dport", "sTos",
                "dTos", "TotPkts", "TotBytes", "SrcBytes",
            ],
            "categorical_columns": ["Proto", "Dir", "State"],
            "scikit_learn_version": sklearn.__version__,
        },
    }
    joblib.dump(model_bundle, MODEL_PATH)

    # Save machine-readable evaluation details for later dashboard use.
    summary = {
        "dataset": "CTU-13 capture20110810.binetflow",
        "training_rows": int(len(train_data)),
        "test_rows": int(len(test_data)),
        "deduplicated_test_rows": int(len(X_test_unique)),
        "feature_count": int(len(feature_columns)),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision_botnet": float(precision_score(y_test, predictions, zero_division=0)),
        "recall_botnet": float(recall_score(y_test, predictions, zero_division=0)),
        "f1_botnet": float(f1_score(y_test, predictions, zero_division=0)),
        "confusion_matrix": cm.tolist(),
        "deduplicated_accuracy": float(
            accuracy_score(y_test_unique, unique_predictions)
        ) if len(y_test_unique) else None,
        "deduplicated_confusion_matrix": unique_cm.tolist(),
        "sklearn_version": sklearn.__version__,
    }
    with open(RESULTS_DIR / "baseline_metrics.json", "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    print(f"\nSaved model: {MODEL_PATH}")
    print(f"Saved feature importance: {RESULTS_DIR / 'feature_importance.csv'}")
    print(f"Saved metrics: {RESULTS_DIR / 'baseline_metrics.json'}")
    print("\nTraining pipeline completed.")


if __name__ == "__main__":
    main()
