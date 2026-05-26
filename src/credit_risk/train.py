import numpy as np
import mlflow
import mlflow.sklearn
from credit_risk.evaluate import compute_metrics


def run_experiment(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    model,
    params: dict,
    run_name: str,
    experiment_name: str = "credit-risk-scoring",
):
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name=run_name):
        model.set_params(**params)
        model.fit(X_train, y_train)

        y_proba = model.predict_proba(X_test)[:, 1]
        metrics = compute_metrics(y_test, y_proba)

        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(model, artifact_path="model")

    return model, metrics
