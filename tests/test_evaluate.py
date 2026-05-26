import numpy as np
import pytest
from credit_risk.evaluate import compute_metrics


def test_returns_required_keys():
    y_true = np.array([0, 1])
    y_proba = np.array([0.3, 0.7])
    result = compute_metrics(y_true, y_proba)
    assert set(result.keys()) == {"roc_auc", "gini", "ks_stat"}


def test_perfect_classifier():
    y_true = np.array([0, 0, 1, 1])
    y_proba = np.array([0.1, 0.2, 0.8, 0.9])
    result = compute_metrics(y_true, y_proba)
    assert result["roc_auc"] == 1.0
    assert result["gini"] == 1.0
    assert result["ks_stat"] == pytest.approx(1.0, abs=0.01)


def test_gini_equals_two_auc_minus_one():
    y_true = np.array([0, 0, 1, 1, 0, 1])
    y_proba = np.array([0.1, 0.4, 0.35, 0.8, 0.2, 0.9])
    result = compute_metrics(y_true, y_proba)
    assert result["gini"] == pytest.approx(2 * result["roc_auc"] - 1, abs=0.001)


def test_values_are_rounded_to_4_decimal_places():
    y_true = np.array([0, 0, 1, 1])
    y_proba = np.array([0.2, 0.3, 0.7, 0.8])
    result = compute_metrics(y_true, y_proba)
    for key, val in result.items():
        assert round(val, 4) == val, f"{key} not rounded to 4 decimal places"
