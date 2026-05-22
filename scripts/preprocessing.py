"""Preprocessing step — runs inside the SageMaker SKLearn processing container.

Reads one CSV from /opt/ml/processing/input, does a standard clean + split +
scale, and writes train/validation/test splits to their output channels. The
last column is assumed to be the label; adjust ``LABEL_COLUMN`` for your data.

This is deliberately generic. Swap the body for your real feature engineering;
the contract with the pipeline is just the three output directories.
"""

import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

INPUT_DIR = "/opt/ml/processing/input"
LABEL_COLUMN = -1  # last column


def _find_csv(directory: str) -> str:
    for name in os.listdir(directory):
        if name.lower().endswith(".csv"):
            return os.path.join(directory, name)
    raise FileNotFoundError(f"No CSV found in {directory}")


def main() -> None:
    df = pd.read_csv(_find_csv(INPUT_DIR))
    df = df.dropna()

    label = df.columns[LABEL_COLUMN]
    y = df[label]
    X = df.drop(columns=[label])

    # Scale numeric features only; pass categoricals through untouched.
    numeric_cols = X.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 0:
        X[numeric_cols] = StandardScaler().fit_transform(X[numeric_cols])

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y if y.nunique() > 1 else None
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42,
        stratify=y_temp if y_temp.nunique() > 1 else None,
    )

    for split_name, X_split, y_split in [
        ("train", X_train, y_train),
        ("validation", X_val, y_val),
        ("test", X_test, y_test),
    ]:
        out_dir = f"/opt/ml/processing/{split_name}"
        os.makedirs(out_dir, exist_ok=True)
        # Label first column — the convention train.py and evaluate.py expect.
        pd.concat([y_split.reset_index(drop=True), X_split.reset_index(drop=True)], axis=1).to_csv(
            os.path.join(out_dir, f"{split_name}.csv"), index=False, header=False
        )
        print(f"Wrote {len(X_split)} rows to {out_dir}")


if __name__ == "__main__":
    main()
