"""Mandatory evaluation metrics for M1–M4 comparisons (Part 2 — Kişi 2)."""

from typing import Any

import numpy as np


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
    """
    raise NotImplementedError(
        "Kişi 2 görevi: Precision, Recall, F1, Macro-F1, FPR, ROC-AUC, "
        "inference_time_ms ve confusion_matrix hesaplayan compute_metrics() yazın."
    )
