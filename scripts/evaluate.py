"""Evaluation step — runs inside the SageMaker SKLearn processing container.

Unpacks the trained model, scores it on the held-out test split, and writes
evaluation.json in the shape the pipeline's quality gate reads:

    {"metrics": {"accuracy": {"value": 0.87}, ...}}

The ConditionStep pulls ``metrics.accuracy.value`` out of this file with JsonGet
and compares it to MinAccuracy. Keep the structure stable or the gate breaks.
"""

import json
import os
import tarfile

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

MODEL_DIR = "/opt/ml/processing/model"
TEST_DIR = "/opt/ml/processing/test"
OUTPUT_DIR = "/opt/ml/processing/evaluation"


def _load_model():
    tar_path = os.path.join(MODEL_DIR, "model.tar.gz")
    if os.path.exists(tar_path):
        with tarfile.open(tar_path) as tar:
            tar.extractall(path=MODEL_DIR)
    return joblib.load(os.path.join(MODEL_DIR, "model.joblib"))


def main() -> None:
    model = _load_model()

    csv = next(
        os.path.join(TEST_DIR, f) for f in os.listdir(TEST_DIR) if f.endswith(".csv")
    )
    df = pd.read_csv(csv, header=None)
    y_true = df.iloc[:, 0]
    X = df.iloc[:, 1:]
    y_pred = model.predict(X)

    report = {
        "metrics": {
            "accuracy": {"value": float(accuracy_score(y_true, y_pred))},
            "f1": {
                "value": float(
                    f1_score(y_true, y_pred, average="weighted", zero_division=0)
                )
            },
        }
    }

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(os.path.join(OUTPUT_DIR, "evaluation.json"), "w") as f:
        json.dump(report, f)
    print(f"Evaluation: {report}")


if __name__ == "__main__":
    main()
