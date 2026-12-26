
import json
from pathlib import Path
import joblib

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from train import load_botnet_normal_rows, chronological_split
from src.preprocessing import (
    fit_training_preprocessing,
    transform_with_training_schema
)


# ==========================================================
# 1. PROJECT CONFIGURATION
# ==========================================================

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42
N_ESTIMATORS = 100

TOP_K_VALUES = [5, 10, 15, 20, 30]


# ==========================================================
# 2. LOAD AND PREPARE DATASET
# ==========================================================

print("\n========== PHASE 2: FEATURE SELECTION ==========\n")

data = load_botnet_normal_rows(
    ROOT / "dataset" / "raw" / "capture20110810.binetflow"
)

train_data, test_data = chronological_split(data)

X_train, training_medians, feature_columns = (
    fit_training_preprocessing(train_data)
)

X_test = transform_with_training_schema(
    test_data,
    training_medians,
    feature_columns
)

y_train = train_data["Target"].astype("int8")
y_test = test_data["Target"].astype("int8")

print("\nTraining shape:", X_train.shape)
print("Testing shape:", X_test.shape)
print("Total features:", len(feature_columns))


# ==========================================================
# 3. HELPER FUNCTION FOR MODEL TRAINING AND EVALUATION
# ==========================================================

results = []


def evaluate_model(experiment_name, selected_features):

    selected_features = list(selected_features)

    X_train_selected = X_train[selected_features]
    X_test_selected = X_test[selected_features]

    model = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    model.fit(X_train_selected, y_train)

    predictions = model.predict(X_test_selected)

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    tn, fp, fn, tp = cm.ravel()

    result = {
        "Experiment": experiment_name,
        "Feature_Count": len(selected_features),
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1,
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp)
    }

    results.append(result)

    print(f"\nExperiment: {experiment_name}")
    print("Features:", len(selected_features))
    print(f"Accuracy : {accuracy:.6f}")
    print(f"Precision: {precision:.6f}")
    print(f"Recall   : {recall:.6f}")
    print(f"F1-score : {f1:.6f}")

    print("\nConfusion Matrix:")
    print(cm)

    return model


# ==========================================================
# 4. EXPERIMENT 1: BASELINE WITH ALL FEATURES
# ==========================================================

print("\n========== EXPERIMENT 1: ALL FEATURES ==========")

baseline_model = evaluate_model(
    "All Features",
    feature_columns
)


# ==========================================================
# 5. EXPERIMENT 2: RANDOM FOREST FEATURE IMPORTANCE
# ==========================================================

print("\n========== EXPERIMENT 2: RF FEATURE SELECTION ==========")

importance_df = pd.DataFrame({
    "Feature": feature_columns,
    "Importance": baseline_model.feature_importances_
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
).reset_index(drop=True)

importance_df.to_csv(
    RESULTS_DIR / "rf_feature_ranking.csv",
    index=False
)

for k in TOP_K_VALUES:

    selected_features = (
        importance_df.head(k)["Feature"].tolist()
    )

    evaluate_model(
        f"RF Top {k} Features",
        selected_features
    )


# ==========================================================
# 6. EXPERIMENT 3: MUTUAL INFORMATION
# ==========================================================

print("\n========== EXPERIMENT 3: MUTUAL INFORMATION ==========")

# One-hot encoded categorical columns are treated as discrete.
discrete_mask = np.array([
    column.startswith(("Proto_", "Dir_", "State_"))
    for column in feature_columns
])

mi_scores = mutual_info_classif(
    X_train,
    y_train,
    discrete_features=discrete_mask,
    random_state=RANDOM_STATE
)

mi_df = pd.DataFrame({
    "Feature": feature_columns,
    "MI_Score": mi_scores
}).sort_values(
    by="MI_Score",
    ascending=False
).reset_index(drop=True)

mi_df.to_csv(
    RESULTS_DIR / "mutual_information_ranking.csv",
    index=False
)

for k in [10, 20, 30]:

    selected_features = (
        mi_df.head(k)["Feature"].tolist()
    )

    evaluate_model(
        f"Mutual Information Top {k}",
        selected_features
    )


# ==========================================================
# 7. EXPERIMENT 4: REMOVE SPORT
# ==========================================================

print("\n========== EXPERIMENT 4: WITHOUT SPORT ==========")

features_without_sport = [
    column for column in feature_columns
    if column != "Sport"
]

evaluate_model(
    "Without Sport",
    features_without_sport
)


# ==========================================================
# 8. SAVE EXPERIMENT RESULTS
# ==========================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1_Score",
    ascending=False
)

results_df.to_csv(
    RESULTS_DIR / "feature_selection_comparison.csv",
    index=False
)

print("\n========== FINAL COMPARISON ==========\n")

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.5f}"
    )
)


# ==========================================================
# 9. VISUALIZE MODEL ACCURACY
# ==========================================================

plt.figure(figsize=(13, 6))

plt.bar(
    results_df["Experiment"],
    results_df["Accuracy"]
)

plt.title("Feature Selection - Accuracy Comparison")
plt.xlabel("Feature Selection Method")
plt.ylabel("Accuracy")

plt.xticks(rotation=45, ha="right")
plt.ylim(0.90, 1.001)

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "feature_selection_accuracy.png",
    dpi=300
)

plt.show()


# ==========================================================
# 10. VISUALIZE F1-SCORE
# ==========================================================

plt.figure(figsize=(13, 6))

plt.bar(
    results_df["Experiment"],
    results_df["F1_Score"]
)

plt.title("Feature Selection - F1 Score Comparison")
plt.xlabel("Feature Selection Method")
plt.ylabel("F1 Score")

plt.xticks(rotation=45, ha="right")
plt.ylim(0.90, 1.001)

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "feature_selection_f1.png",
    dpi=300
)

plt.close()


# ==========================================================
# 11. SAVE BEST EXPERIMENT SUMMARY
# ==========================================================

best_result = results_df.iloc[0].to_dict()

with open(
    RESULTS_DIR / "best_feature_selection.json",
    "w"
) as file:

    json.dump(best_result, file, indent=4)

print("\n========== PHASE 2 COMPLETED ==========")


# 12. SAVE TOP 5 FEATURE MODEL
# ==========================================================

print("\n========== SAVING TOP 5 MODEL ==========")

# Select the five most important features
top_5_features = importance_df.head(5)["Feature"].tolist()

print("Selected Features:", top_5_features)

# Train a new Random Forest using only top 5 features
top_5_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

top_5_model.fit(
    X_train[top_5_features],
    y_train
)

# Evaluate on chronological test data
top_5_predictions = top_5_model.predict(
    X_test[top_5_features]
)

print(
    "Top 5 Model Accuracy:",
    accuracy_score(y_test, top_5_predictions) * 100,
    "%"
)

print("\nConfusion Matrix:")
print(
    confusion_matrix(
        y_test,
        top_5_predictions,
        labels=[0, 1]
    )
)

# Save separately without replacing the original model
model_bundle = {
    "model": top_5_model,
    "feature_columns": top_5_features,
    "training_medians": training_medians
}

MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

joblib.dump(
    model_bundle,
    MODEL_DIR / "botnet_detection_top5_model.joblib"
)

print("\nTop 5 model saved successfully!")