import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def compute_metrics(y_true: np.ndarray, y_proba: np.ndarray) -> dict:
    auc = roc_auc_score(y_true, y_proba)
    gini = 2 * auc - 1
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    ks = float(np.max(tpr - fpr))
    return {
        "roc_auc": round(float(auc), 4),
        "gini": round(float(gini), 4),
        "ks_stat": round(float(ks), 4),
    }
