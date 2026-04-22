"""
Retrospectively log already-completed Kaggle training runs to MLflow.

Run once to populate the MLflow store with Model A and Model B:
    python -m src.training.log_to_mlflow

Then view locally:
    mlflow ui --port 5000
    -> open http://127.0.0.1:5000
"""
import os
import mlflow

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "file:./mlruns")
EXPERIMENT_NAME = "deepfake-detection"

MODEL_A = {
    "run_name": "model_A_efficientnet_b0",
    "params": {
        "backbone": "tf_efficientnet_b0",
        "input_size": 128,
        "num_classes": 1,
        "pretrained": True,
        "batch_size": 32,
        "epochs": 10,
        "lr": 1e-4,
        "optimizer": "Adam",
        "loss": "BCEWithLogitsLoss",
        "augmentation": "light (flip + colorjitter)",
        "train_samples": 100000,
        "val_samples": 20000,
        "test_samples": 20000,
        "dataset": "140k Real and Fake Faces (Kaggle)",
    },
    "epoch_metrics": [
        {"train_loss": 0.4450, "val_loss": 0.1630, "val_acc": 0.9370, "val_auc": 0.9845},
        {"train_loss": 0.1208, "val_loss": 0.1011, "val_acc": 0.9633, "val_auc": 0.9948},
        {"train_loss": 0.0626, "val_loss": 0.0680, "val_acc": 0.9750, "val_auc": 0.9975},
        {"train_loss": 0.0396, "val_loss": 0.0515, "val_acc": 0.9825, "val_auc": 0.9986},
        {"train_loss": 0.0283, "val_loss": 0.0385, "val_acc": 0.9870, "val_auc": 0.9992},
        {"train_loss": 0.0226, "val_loss": 0.0394, "val_acc": 0.9872, "val_auc": 0.9992},
        {"train_loss": 0.0177, "val_loss": 0.0390, "val_acc": 0.9890, "val_auc": 0.9992},
        {"train_loss": 0.0149, "val_loss": 0.0514, "val_acc": 0.9846, "val_auc": 0.9992},
        {"train_loss": 0.0129, "val_loss": 0.0303, "val_acc": 0.9899, "val_auc": 0.9996},
        {"train_loss": 0.0101, "val_loss": 0.0311, "val_acc": 0.9905, "val_auc": 0.9995},
    ],
    "best_val_auc": 0.9996,
    "test_metrics": {
        "test_accuracy":  0.9902,
        "test_precision": 0.9901,
        "test_recall":    0.9904,
        "test_f1":        0.9903,
        "test_auc":       0.9994,
        "test_tp": 9904, "test_fn": 96,
        "test_tn": 9901, "test_fp": 99,
    },
    "weights_path": "model_A.pth",
}

MODEL_B = {
    "run_name": "model_B_efficientnet_b2",
    "params": {
        "backbone": "tf_efficientnet_b2",
        "input_size": 224,
        "num_classes": 1,
        "pretrained": True,
        "batch_size": 32,
        "epochs": 10,
        "lr": 1e-4,
        "optimizer": "Adam",
        "loss": "BCEWithLogitsLoss",
        "augmentation": "heavy (flip + noise + blur + jpeg + colorjitter + dropout)",
        "train_samples": 100000,
        "val_samples": 20000,
        "test_samples": 20000,
        "dataset": "140k Real and Fake Faces (Kaggle)",
    },
    "epoch_metrics": [
        {"train_loss": 0.2927, "val_loss": 0.0221, "val_acc": 0.9919, "val_auc": 0.9997},
        {"train_loss": 0.1232, "val_loss": 0.0172, "val_acc": 0.9938, "val_auc": 1.0000},
        {"train_loss": 0.0893, "val_loss": 0.0070, "val_acc": 0.9972, "val_auc": 1.0000},
        {"train_loss": 0.0773, "val_loss": 0.0057, "val_acc": 0.9980, "val_auc": 1.0000},
        {"train_loss": 0.0639, "val_loss": 0.0037, "val_acc": 0.9987, "val_auc": 1.0000},
        {"train_loss": 0.0588, "val_loss": 0.0046, "val_acc": 0.9986, "val_auc": 1.0000},
        {"train_loss": 0.0530, "val_loss": 0.0072, "val_acc": 0.9974, "val_auc": 1.0000},
        {"train_loss": 0.0473, "val_loss": 0.0052, "val_acc": 0.9984, "val_auc": 1.0000},
        {"train_loss": 0.0442, "val_loss": 0.0052, "val_acc": 0.9981, "val_auc": 1.0000},
        {"train_loss": 0.0416, "val_loss": 0.0044, "val_acc": 0.9988, "val_auc": 1.0000},
    ],
    "best_val_auc": 1.0000,
    "test_metrics": {
        "test_accuracy":  0.9976,
        "test_precision": 0.9959,
        "test_recall":    0.9993,
        "test_f1":        0.9976,
        "test_auc":       1.0000,
        "test_tp": 9993, "test_fn": 7,
        "test_tn": 9959, "test_fp": 41,
    },
    "weights_path": "model_B.pth",
}


def log_run(config: dict) -> None:
    with mlflow.start_run(run_name=config["run_name"]) as run:
        print(f"Logging {config['run_name']} (run_id: {run.info.run_id})")

        mlflow.log_params(config["params"])

        for epoch_idx, metrics in enumerate(config["epoch_metrics"], start=1):
            mlflow.log_metrics(metrics, step=epoch_idx)

        mlflow.log_metric("best_val_auc", config["best_val_auc"])
        mlflow.log_metrics(config["test_metrics"])

        mlflow.set_tags({
            "stage": "completed",
            "source": "kaggle-notebook-backfill",
            "framework": "pytorch",
            "task": "binary-classification",
            "domain": "deepfake-detection",
        })

        if os.path.exists(config["weights_path"]):
            mlflow.log_artifact(config["weights_path"], artifact_path="weights")
            print(f"  logged weights: {config['weights_path']}")
        else:
            print(f"  skipped weights (missing): {config['weights_path']}")

        for script in ["src/training/model.py", "src/training/train.py", "src/training/dataset.py"]:
            if os.path.exists(script):
                mlflow.log_artifact(script, artifact_path="code")


def main() -> None:
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    log_run(MODEL_A)
    log_run(MODEL_B)

    print("\nDone. View runs with:")
    print("    mlflow ui --port 5000")


if __name__ == "__main__":
    main()
