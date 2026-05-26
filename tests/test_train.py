import numpy as np
import pytest
import mlflow
from sklearn.linear_model import LogisticRegression
from credit_risk.train import run_experiment


@pytest.fixture(autouse=True)
def set_mlflow_tracking(tmp_path):
    mlflow.set_tracking_uri(f"file://{tmp_path}/mlruns")
    yield
    mlflow.end_run()


def _make_data():
    rng = np.random.default_rng(42)
    X_train = rng.random((100, 5))
    y_train = (X_train[:, 0] > 0.5).astype(int)
    X_test = rng.random((30, 5))
    y_test = (X_test[:, 0] > 0.5).astype(int)
    return X_train, y_train, X_test, y_test


def test_run_experiment_returns_model_and_metrics():
    X_train, y_train, X_test, y_test = _make_data()
    model = LogisticRegression(max_iter=200)
    result_model, metrics = run_experiment(
        X_train, y_train, X_test, y_test,
        model=model,
        params={"max_iter": 200},
        run_name="test_run",
        experiment_name="test_experiment",
    )
    assert hasattr(result_model, "predict_proba")
    assert set(metrics.keys()) == {"roc_auc", "gini", "ks_stat"}


def test_run_experiment_logs_to_mlflow():
    X_train, y_train, X_test, y_test = _make_data()
    model = LogisticRegression(max_iter=200)
    run_experiment(
        X_train, y_train, X_test, y_test,
        model=model,
        params={"max_iter": 200},
        run_name="test_run",
        experiment_name="test_experiment",
    )
    client = mlflow.tracking.MlflowClient()
    experiment = client.get_experiment_by_name("test_experiment")
    assert experiment is not None
    runs = client.search_runs(experiment.experiment_id)
    assert len(runs) == 1
    assert runs[0].data.metrics["roc_auc"] > 0
