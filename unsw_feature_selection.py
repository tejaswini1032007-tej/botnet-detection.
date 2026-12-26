
"""Feature selection experiment on UNSW-NB15."""

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset" / "raw"
RESULTS = ROOT / "results"

TRAIN_FILE = DATA / "UNSW_NB15_training-set.csv"


def main():
    print("\n========== UNSW FEATURE SELECTION ==========")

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

    print("\nTraining baseline Random Forest...")

    baseline = Pipeline([
        ("preprocessor", preprocessor),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=100,
                random_state=42,
                n_jobs=-1,
            ),
        ),
    ])

    baseline.fit(X_train, y_train)
    baseline_accuracy = accuracy_score(
        y_val, baseline.predict(X_val)
    )

    # Extract feature names and importance after fitting.
    fitted_preprocessor = baseline.named_steps["preprocessor"]
    feature_names = fitted_preprocessor.get_feature_names_out()
    importances = baseline.named_steps["classifier"].feature_importances_

    ranking = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importances,
    }).sort_values("Importance", ascending=False)

    RESULTS.mkdir(parents=True, exist_ok=True)

    ranking.to_csv(
        RESULTS / "unsw_feature_importance.csv",
        index=False,
    )

    print("\nTop 15 important features:")
    print(ranking.head(15).to_string(index=False))

    # Compare models using the top ranked encoded features.
    X_train_encoded = fitted_preprocessor.transform(X_train)
    X_val_encoded = fitted_preprocessor.transform(X_val)

    results = []

    for count in [5, 10, 15, 20, 30]:
        selected_features = ranking.head(count)["Feature"].tolist()
        indices = [
            list(feature_names).index(feature)
            for feature in selected_features
        ]

        print(f"\nTraining with top {count} features...")

        model = RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=-1,
        )

        model.fit(X_train_encoded[:, indices], y_train)
        predictions = model.predict(X_val_encoded[:, indices])

        accuracy = accuracy_score(y_val, predictions)
        f1 = f1_score(y_val, predictions)

        results.append({
            "Feature Count": count,
            "Accuracy": round(accuracy * 100, 2),
            "F1 Score": round(f1 * 100, 2),
        })

        print(f"Accuracy: {accuracy * 100:.2f}%")
        print(f"F1 Score: {f1 * 100:.2f}%")

    results_df = pd.DataFrame(results)
    results_df.to_csv(
        RESULTS / "unsw_feature_selection_comparison.csv",
        index=False,
    )

    print("\n========== FEATURE SELECTION SUMMARY ==========")
    print(results_df.to_string(index=False))
    print(f"\nBaseline accuracy: {baseline_accuracy * 100:.2f}%")

    plt.figure(figsize=(9, 5))
    plt.bar(
        ranking.head(15)["Feature"],
        ranking.head(15)["Importance"],
    )
    plt.xticks(rotation=75, ha="right")
    plt.title("Top 15 UNSW-NB15 Feature Importances")
    plt.ylabel("Importance")
    plt.tight_layout()
    plt.savefig(RESULTS / "unsw_top_features.png")
    plt.close()

    print("\nSaved feature rankings, comparison and graph.")
    print("\nFeature selection completed!")


if __name__ == "__main__":
    main()
