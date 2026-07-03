"""
MLflow Project modelling file for CI workflow.
This file uses local MLflow file tracking so it can run inside GitHub Actions without a running MLflow server.
"""

from pathlib import Path
import json

import joblib
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV

TARGET_COLUMN = "diagnosis"


def main():
    base_dir = Path(__file__).resolve().parent
    mlflow.set_tracking_uri(f"file:{base_dir / 'mlruns'}")
    mlflow.set_experiment("CI Breast Cancer Classification - Simforianus Jonathan")

    train_df = pd.read_csv(base_dir / "breast_cancer_preprocessing" / "train.csv")
    test_df = pd.read_csv(base_dir / "breast_cancer_preprocessing" / "test.csv")
    X_train = train_df.drop(columns=[TARGET_COLUMN])
    y_train = train_df[TARGET_COLUMN]
    X_test = test_df.drop(columns=[TARGET_COLUMN])
    y_test = test_df[TARGET_COLUMN]

    param_grid = {
        "n_estimators": [50, 100],
        "max_depth": [None, 5, 10],
        "min_samples_split": [2, 5],
    }
    search = GridSearchCV(
        RandomForestClassifier(random_state=42, class_weight="balanced"),
        param_grid=param_grid,
        scoring="f1",
        cv=3,
        n_jobs=-1,
    )

    artifact_dir = base_dir / "ci_artifacts_tmp"
    artifact_dir.mkdir(exist_ok=True)
    model_dir = base_dir / "model"
    model_dir.mkdir(exist_ok=True)

    with mlflow.start_run(run_name="ci_random_forest_training"):
        search.fit(X_train, y_train)
        model = search.best_estimator_
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred),
            "recall": recall_score(y_test, y_pred),
            "f1_score": f1_score(y_test, y_pred),
            "roc_auc": roc_auc_score(y_test, y_proba),
            "best_cv_f1": search.best_score_,
        }

        mlflow.log_params(search.best_params_)
        mlflow.log_param("model_type", "RandomForestClassifier")
        mlflow.log_param("source", "GitHub Actions CI")
        mlflow.log_metrics(metrics)

        ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
        plt.title("CI Confusion Matrix")
        cm_path = artifact_dir / "ci_confusion_matrix.png"
        plt.savefig(cm_path, bbox_inches="tight")
        plt.close()
        mlflow.log_artifact(str(cm_path))

        metrics_path = artifact_dir / "ci_metrics.json"
        metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        mlflow.log_artifact(str(metrics_path))

        mlflow.sklearn.log_model(model, artifact_path="model", input_example=X_test.head(3))
        joblib.dump(model, model_dir / "ci_best_model.joblib")
        mlflow.log_artifact(str(model_dir / "ci_best_model.joblib"), artifact_path="local_model")

        run_id = mlflow.active_run().info.run_id
        (base_dir / "latest_run_id.txt").write_text(run_id, encoding="utf-8")
        print(f"CI training completed. Run ID: {run_id}")
        print(metrics)


if __name__ == "__main__":
    main()
