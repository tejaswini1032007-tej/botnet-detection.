
import pandas as pd
from pathlib import Path

data_folder = Path("dataset/raw")

files = [
    "UNSW_NB15_training-set.csv",
    "UNSW_NB15_testing-set.csv"
]

for file in files:
    print("\n" + "=" * 60)
    print("FILE:", file)

    df = pd.read_csv(data_folder / file, low_memory=False)

    print("\nTotal rows and columns:", df.shape)

    print("\nColumn names:")
    print(df.columns.tolist())

    if "label" in df.columns:
        print("\nNormal / Attack distribution:")
        print(df["label"].value_counts(dropna=False))

    if "attack_cat" in df.columns:
        print("\nAttack category distribution:")
        print(df["attack_cat"].value_counts(dropna=False))

    print("\nMissing values:", df.isnull().sum().sum())
