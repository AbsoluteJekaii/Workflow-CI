"""
Training model untuk MLflow Project (dijalankan oleh workflow CI).

Dijalankan lewat:
    mlflow run MLProject --env-manager=local
atau langsung:
    python modelling.py --data_dir telco_churn_preprocessing
"""
import argparse
import os

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

TARGET = "Churn"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="telco_churn_preprocessing")
    parser.add_argument("--n_estimators", type=int, default=200)
    parser.add_argument("--max_depth", type=int, default=12)
    parser.add_argument("--min_samples_split", type=int, default=5)
    return parser.parse_args()


def load_data(data_dir):
    here = os.path.dirname(os.path.abspath(__file__))
    folder = data_dir if os.path.isabs(data_dir) else os.path.join(here, data_dir)
    train = pd.read_csv(os.path.join(folder, "train.csv"))
    test = pd.read_csv(os.path.join(folder, "test.csv"))
    return (
        train.drop(columns=[TARGET]).astype("float64"),
        test.drop(columns=[TARGET]).astype("float64"),
        train[TARGET],
        test[TARGET],
    )


if __name__ == "__main__":
    args = parse_args()
    X_train, X_test, y_train, y_test = load_data(args.data_dir)

    # Tracking URI mengikuti environment (MLFLOW_TRACKING_URI), default ./mlruns
    mlflow.sklearn.autolog()

    # Saat dijalankan lewat `mlflow run`, run sudah dibuat oleh MLflow Project
    # dan start_run() melanjutkan run tersebut.
    with mlflow.start_run():
        model = RandomForestClassifier(
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
            min_samples_split=args.min_samples_split,
            random_state=42,
            n_jobs=-1,
        )
        model.fit(X_train, y_train)
        accuracy = model.score(X_test, y_test)
        mlflow.log_metric("test_accuracy", accuracy)
        print(f"Akurasi data uji: {accuracy:.4f}")
