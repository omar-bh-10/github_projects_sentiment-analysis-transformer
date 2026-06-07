"""Evaluation metrics for sentiment classification.

The ``compute_metrics`` function plugs directly into HuggingFace's ``Trainer``
but is implemented with scikit-learn so it can be unit-tested in isolation.
"""
from __future__ import annotations

import numpy as np


def metrics_from_predictions(y_true, y_pred) -> dict[str, float]:
    """Compute accuracy, precision, recall and F1 (binary/macro-safe)."""
    from sklearn.metrics import (accuracy_score, precision_recall_fscore_support)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def compute_metrics(eval_pred) -> dict[str, float]:
    """HuggingFace Trainer-compatible metrics callback."""
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return metrics_from_predictions(labels, predictions)
