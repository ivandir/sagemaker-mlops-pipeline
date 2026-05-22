"""Training entry point — runs inside the SageMaker SKLearn training container.

Trains a RandomForest classifier on the label-first CSVs produced by
preprocessing.py and saves the fitted model to SM_MODEL_DIR so SageMaker packs
it into model.tar.gz. Hyperparameters arrive as command-line args, which is how
SageMaker passes the estimator's ``hyperparameters``.
"""

import argparse
import os

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier


def _load(channel_dir: str) -> tuple:
    csv = next(
        os.path.join(channel_dir, f)
        for f in os.listdir(channel_dir)
        if f.endswith(".csv")
    )
    df = pd.read_csv(csv, header=None)
    y = df.iloc[:, 0]
    X = df.iloc[:, 1:]
    return X, y


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--max-depth", type=int, default=None)
    parser.add_argument("--train", default=os.environ.get("SM_CHANNEL_TRAIN"))
    parser.add_argument(
        "--validation", default=os.environ.get("SM_CHANNEL_VALIDATION")
    )
    parser.add_argument("--model-dir", default=os.environ.get("SM_MODEL_DIR"))
    args = parser.parse_args()

    X_train, y_train = _load(args.train)
    model = RandomForestClassifier(
        n_estimators=args.n_estimators, max_depth=args.max_depth, random_state=42
    )
    model.fit(X_train, y_train)

    if args.validation:
        X_val, y_val = _load(args.validation)
        print(f"Validation accuracy: {model.score(X_val, y_val):.4f}")

    joblib.dump(model, os.path.join(args.model_dir, "model.joblib"))
    print(f"Saved model to {args.model_dir}")


if __name__ == "__main__":
    main()
