import numpy as np

from scim.metrics import bedroc, binary_metrics, pr_curve_auc


def test_pr_curve_auc_uses_trapezoidal_definition():
    labels = [1, 0, 1, 0]
    scores = [0.9, 0.8, 0.7, 0.1]
    precision = np.asarray([1.0, 1.0, 0.5, 2.0 / 3.0, 0.5])
    recall = np.asarray([0.0, 0.5, 0.5, 1.0, 1.0])
    expected = float(np.trapz(precision, recall))
    assert pr_curve_auc(labels, scores) == expected
    assert binary_metrics(labels, scores)["aupr"] == expected


def test_bedroc_default_alpha():
    labels = np.asarray([1, 0, 0, 1, 0], dtype=np.int64)
    scores = np.asarray([0.9, 0.8, 0.7, 0.6, 0.5], dtype=np.float64)
    assert bedroc(labels, scores) == bedroc(labels, scores, alpha=80.5)
