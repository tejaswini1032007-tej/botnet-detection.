# Phase 1: Leakage-safe training pipeline

## What changed
- Added `src/preprocessing.py` to centralize feature preparation.
- Added `train.py` to train the chronological Random Forest baseline.
- Numeric medians and one-hot feature columns are learned from training rows only.
- The latest 20% of records by `StartTime` are held out for testing.
- The model bundle retains `model`, `feature_columns`, and `training_medians`, so the current `app.py` can continue loading it.
- Added baseline metrics and feature importance output.

## Run
Open a terminal in the `botnet-detection` project root:

```bash
python -m pip install -r requirements.txt
python train.py
```

The raw file must exist at:
`dataset/raw/capture20110810.binetflow`

Outputs:
- `models/botnet_detection_model.joblib`
- `results/feature_importance.csv`
- `results/baseline_metrics.json`

## Important interpretation
This is chronological holdout evaluation within the same CTU-13 capture. It is not cross-dataset evaluation.
Exact feature-row deduplication is reported as an additional diagnostic; it does not replace independent capture/dataset testing.

## Existing app compatibility
The saved bundle preserves the three keys currently used by `app.py`:
`model`, `feature_columns`, and `training_medians`.

## Version note
The existing uploaded model was serialized with scikit-learn 1.9.0. The requirements pin that version to avoid loading a model with a different scikit-learn version. After retraining, keep the training and deployment environments on the same scikit-learn version.
