"""Run next to train.py:  python extra_experiments.py
Adds ROC-AUC, XGBoost and KNN comparison, and multiclass results. Saved models are not changed."""
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.preprocessing import transform_with_training_schema
from train import RAW_DATA, chronological_split, load_botnet_normal_rows

DROP = ["id", "attack_cat", "label"]
train = pd.read_csv("dataset/raw/UNSW_NB15_training-set.csv")
test = pd.read_csv("dataset/raw/UNSW_NB15_testing-set.csv")

# 1. ROC-AUC of the two saved models
unsw = joblib.load("models/final_unsw_model.joblib")
pre = unsw["preprocessor"]
X_train = pre.transform(train.drop(columns=DROP))
X_test = pre.transform(test.drop(columns=DROP))
score = unsw["model"].predict_proba(X_test[:, unsw["selected_indices"]])[:, 1]
print(f"\nUNSW-NB15 ROC-AUC: {roc_auc_score(test.label, score):.4f}")

ctu = joblib.load("models/botnet_detection_model.joblib")
_, ctu_test = chronological_split(load_botnet_normal_rows(RAW_DATA))
X_ctu = transform_with_training_schema(ctu_test, ctu["training_medians"], ctu["feature_columns"])
score = ctu["model"].predict_proba(X_ctu)[:, 1]
print(f"CTU-13 ROC-AUC: {roc_auc_score(ctu_test['Target'].astype(int), score):.4f}")

# 2. Model comparison on the official UNSW-NB15 split
models = {
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "XGBoost": XGBClassifier(n_estimators=200, random_state=42, n_jobs=-1),
    "KNN": make_pipeline(StandardScaler(with_mean=False), KNeighborsClassifier(5, n_jobs=-1)),
}
rows = []
for name, model in models.items():
    print("Training", name, "...")
    model.fit(X_train, train.label)
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]
    rows.append({"Model": name,
                 "Accuracy": accuracy_score(test.label, pred) * 100,
                 "Precision": precision_score(test.label, pred) * 100,
                 "Recall": recall_score(test.label, pred) * 100,
                 "F1": f1_score(test.label, pred) * 100,
                 "ROC-AUC": roc_auc_score(test.label, prob)})
table = pd.DataFrame(rows).round(4)
table.to_csv("results/model_comparison.csv", index=False)
print("\n", table.to_string(index=False))

# 3. Multiclass: which type of attack
multi = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1,
                               class_weight="balanced_subsample")
multi.fit(X_train, train.attack_cat)
report = classification_report(test.attack_cat, multi.predict(X_test), zero_division=0)
with open("results/multiclass_report.txt", "w") as f:
    f.write(report)
print("\nMulticlass results\n", report)
