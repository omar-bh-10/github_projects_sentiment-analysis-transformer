import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from evaluate import metrics_from_predictions, compute_metrics


def test_perfect_predictions():
    y = [0, 1, 1, 0]
    m = metrics_from_predictions(y, y)
    assert m["accuracy"] == 1.0
    assert m["f1"] == 1.0


def test_half_correct():
    m = metrics_from_predictions([0, 1, 0, 1], [0, 0, 0, 0])
    assert 0.0 <= m["accuracy"] <= 1.0
    assert m["accuracy"] == 0.5


def test_compute_metrics_with_logits():
    logits = np.array([[2.0, 0.1], [0.1, 3.0]])
    labels = np.array([0, 1])
    m = compute_metrics((logits, labels))
    assert m["accuracy"] == 1.0
