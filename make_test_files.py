"""Run next to app.py:  python make_test_files.py"""
from pathlib import Path

import pandas as pd

out = Path("test_files")
out.mkdir(exist_ok=True)


def find(name):
    return next(Path("dataset").rglob(name), None)


def save(bad, good, n_bad, n_good, name):
    rows = pd.concat([bad.sample(min(n_bad, len(bad)), random_state=7),
                      good.sample(min(n_good, len(good)), random_state=7)])
    rows.sample(frac=1, random_state=7).to_csv(out / name, index=False)
    print("Created", out / name, "-", len(rows), "rows")


ctu = find("capture20110810.binetflow")
if ctu:
    bad, good = [], []
    for chunk in pd.read_csv(ctu, chunksize=200_000, low_memory=False):
        chunk["Target"] = chunk["Label"].str.contains("Botnet", case=False).astype(int)
        bad.append(chunk[chunk.Target == 1].sample(frac=0.05, random_state=1))
        good.append(chunk[chunk.Target == 0].sample(frac=0.002, random_state=1))
    bad, good = pd.concat(bad), pd.concat(good)
    save(bad, good, 400, 600, "ctu_high_alert.csv")
    save(bad, good, 20, 980, "ctu_low_alert.csv")
else:
    print("CTU file not found in the dataset folder.")

unsw = find("UNSW_NB15_testing-set.csv") or find("UNSW_NB15_training-set.csv")
if unsw:
    data = pd.read_csv(unsw, low_memory=False)
    save(data[data.label == 1], data[data.label == 0], 500, 500, "unsw_test.csv")
    print("UNSW rows came from", unsw.name)
else:
    print("UNSW file not found in the dataset folder.")
