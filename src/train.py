import os
import yaml
import mlflow
import mlflow.xgboost
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    ConfusionMatrixDisplay
)

from model import create_model


def load_config(config_path: str):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def load_dataset(path: str):
    df = pd.read_csv(path)

    features = ["Returns", "SMA_10", "SMA_50", "Close", "Lag_1", "Lag_2", "Lag_3"]
    X = df[features]
    y = df["Target"]

    return X, y


def save_classification_report(y_true, y_pred, path: str):
    report = classification_report(y_true, y_pred)

    with open(path, "w") as f:
        f.write(report)


def save_confusion_matrix(y_true, y_pred, path: str):
    disp = ConfusionMatrixDisplay.from_predictions(y_true, y_pred)
    plt.title("Confusion Matrix")
    plt.savefig(path, bbox_inches="tight")
    plt.close()


def main():
    config_path = "configs/xgboost_baseline.yaml"
    config = load_config(config_path)

    os.makedirs("reports", exist_ok=True)
    os.makedirs("reports/figures", exist_ok=True)

    mlflow.set_experiment(config["experiment_name"])

    X, y = load_dataset(config["data"]["processed_path"])

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config["data"]["test_size"],
        random_state=config["data"]["random_state"],
        shuffle=False
    )

    with mlflow.start_run(run_name=config["run_name"]):
        # Log configs
        mlflow.log_artifact(config_path)

        # Log params
        mlflow.log_param("symbol", config["data"]["symbol"])
        mlflow.log_param("model_type", config["model"]["type"])
        mlflow.log_param("n_estimators", config["model"]["n_estimators"])
        mlflow.log_param("max_depth", config["model"]["max_depth"])
        mlflow.log_param("learning_rate", config["model"]["learning_rate"])
        mlflow.log_param("subsample", config["model"]["subsample"])
        mlflow.log_param("colsample_bytree", config["model"]["colsample_bytree"])
        mlflow.log_param("threshold", config["training"]["threshold"])
        mlflow.log_param("test_size", config["data"]["test_size"])
        mlflow.log_param("random_state", config["data"]["random_state"])

        model = create_model(config)
        model.fit(X_train, y_train)

        preds_prob = model.predict_proba(X_test)[:, 1]

        threshold = config["training"]["threshold"]
        preds = (preds_prob >= threshold).astype(int)

        accuracy = accuracy_score(y_test, preds)
        precision = precision_score(y_test, preds, zero_division=0)
        recall = recall_score(y_test, preds, zero_division=0)
        f1 = f1_score(y_test, preds, zero_division=0)
        roc_auc = roc_auc_score(y_test, preds_prob)

        # Log metrics
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)
        mlflow.log_metric("f1", f1)
        mlflow.log_metric("roc_auc", roc_auc)

        # Save reports
        report_path = "reports/classification_report.txt"
        cm_path = "reports/figures/confusion_matrix.png"

        save_classification_report(y_test, preds, report_path)
        save_confusion_matrix(y_test, preds, cm_path)

        # Log artifacts
        mlflow.log_artifact(report_path)
        mlflow.log_artifact(cm_path)

        # Log model
        mlflow.xgboost.log_model(
            xgb_model=model,
            artifact_path="model"
        )

        print("Training finished.")
        print(f"Accuracy:  {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1:        {f1:.4f}")
        print(f"ROC-AUC:   {roc_auc:.4f}")


if __name__ == "__main__":
    main()