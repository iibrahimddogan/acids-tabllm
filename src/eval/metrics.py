"""Mandatory evaluation metrics for M1–M4 comparisons (Part 2 — Kişi 2)."""

from typing import Any

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scores: np.ndarray,
    inference_time_ms: float,
) -> dict[str, Any]:
    """Compute all required metrics and return a JSON-serializable dictionary.

    Zorunlu anahtarlar (INTERFACE.md ile birebir uyumlu olmalıdır):
    - `precision` (float)
    - `recall` (float)
    - `f1` (float)
    - `macro_f1` (float)
    - `fpr` (float): False Positive Rate = FP / (FP + TN)
    - `roc_auc` (float)
    - `inference_time_ms` (float)
    - `confusion_matrix` (list[list[int]]): [[TN, FP], [FN, TP]]

    `accuracy` is added because the paper reports it. Attack (1) is the positive
    class; a ratio with an empty denominator is 0.0.
    """
    if not len(y_true) == len(y_pred) == len(scores):
        raise ValueError("y_true, y_pred and scores must have the same length.")
    if len(np.unique(y_true)) != 2:
        raise ValueError("y_true must contain both classes (0 and 1).")

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn)
    return {
        "accuracy": (tp + tn) / len(y_true),
        "precision": precision,
        "recall": recall,
        "f1": 2 * tp / (2 * tp + fp + fn),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "fpr": fp / (fp + tn),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "inference_time_ms": float(inference_time_ms),
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }
