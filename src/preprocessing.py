"""Leakage-safe preprocessing for the CTU-13 botnet detection project."""

from __future__ import annotations

import pandas as pd

NUMERIC_COLUMNS = [
    "Dur", "Sport", "Dport", "sTos",
    "dTos", "TotPkts", "TotBytes", "SrcBytes",
]
CATEGORICAL_COLUMNS = ["Proto", "Dir", "State"]
DROP_COLUMNS = ["StartTime", "SrcAddr", "DstAddr", "Label", "Target"]


def make_target(label_series: pd.Series) -> pd.Series:
    """Map CTU-13 labels to 0=Normal and 1=Botnet."""
    labels = label_series.astype("string")
    is_botnet = labels.str.contains("Botnet", case=False, na=False)
    is_normal = labels.str.contains("Normal", case=False, na=False)

    valid = is_botnet | is_normal
    if not valid.all():
        raise ValueError("Target conversion received labels other than Botnet/Normal.")

    return is_botnet.astype("int8").rename("Target")


def prepare_raw_features(data: pd.DataFrame) -> pd.DataFrame:
    """Keep model input columns and normalize their basic data types."""
    X = data.drop(columns=DROP_COLUMNS, errors="ignore").copy()

    for column in NUMERIC_COLUMNS:
        if column in X.columns:
            X[column] = pd.to_numeric(X[column], errors="coerce")

    for column in CATEGORICAL_COLUMNS:
        if column in X.columns:
            X[column] = X[column].astype("string").fillna("Unknown").astype(str)

    return X


def fit_training_preprocessing(
    training_data: pd.DataFrame,
) -> tuple[pd.DataFrame, dict, list[str]]:
    """Fit imputations and one-hot schema using training data only."""
    X = prepare_raw_features(training_data)

    medians = {}
    for column in NUMERIC_COLUMNS:
        if column in X.columns:
            median = X[column].median()
            # A fully missing numeric training column is safely filled with 0.
            medians[column] = 0.0 if pd.isna(median) else float(median)
            X[column] = X[column].fillna(medians[column])

    for column in CATEGORICAL_COLUMNS:
        if column in X.columns:
            X[column] = X[column].fillna("Unknown").astype(str)

    X = pd.get_dummies(
        X,
        columns=[c for c in CATEGORICAL_COLUMNS if c in X.columns],
        dtype="int8",
    )

    feature_columns = X.columns.tolist()
    X = X.reindex(columns=feature_columns, fill_value=0)
    return X, medians, feature_columns


def transform_with_training_schema(
    data: pd.DataFrame,
    training_medians: dict,
    feature_columns: list[str],
) -> pd.DataFrame:
    """Transform validation/test/upload data without refitting anything."""
    X = prepare_raw_features(data)

    for column in NUMERIC_COLUMNS:
        if column in X.columns:
            fill_value = training_medians.get(column, 0.0)
            X[column] = X[column].fillna(fill_value)

    for column in CATEGORICAL_COLUMNS:
        if column in X.columns:
            X[column] = X[column].fillna("Unknown").astype(str)

    X = pd.get_dummies(
        X,
        columns=[c for c in CATEGORICAL_COLUMNS if c in X.columns],
        dtype="int8",
    )

    # Unseen categories become all-zero values for their one-hot columns.
    X = X.reindex(columns=feature_columns, fill_value=0)
    return X
