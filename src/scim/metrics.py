from __future__ import annotations

from collections.abc import Sequence
import math

import numpy as np
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


def pr_curve_auc(labels: Sequence[int], scores: Sequence[float]) -> float:
    """Match the trapezoidal PRC-AUC used by the v1 DTI evaluator."""
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    positives = int(y.sum())
    if positives == 0:
        return float("nan")
    order = np.argsort(-s, kind="stable")
    ranked = y[order]
    true_positives = np.cumsum(ranked)
    precision = np.concatenate(([1.0], true_positives / np.arange(1, y.size + 1)))
    recall = np.concatenate(([0.0], true_positives / positives))
    return float(np.trapz(precision, recall))


def binary_metrics(labels: Sequence[int], scores: Sequence[float]) -> dict[str, float]:
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    if np.unique(y).size < 2:
        return {"auroc": float("nan"), "aupr": float("nan")}
    return {"auroc": float(roc_auc_score(y, s)), "aupr": pr_curve_auc(y, s)}


def classification_metrics(
    labels: Sequence[int],
    scores: Sequence[float],
    threshold: float,
) -> dict[str, float]:
    """Binary classification metrics at a threshold fixed on validation data."""
    y = np.asarray(labels, dtype=np.int64)
    prediction = np.asarray(scores, dtype=np.float64) >= float(threshold)
    metrics = binary_metrics(y, scores)
    metrics.update(
        {
            "threshold": float(threshold),
            "f1": float(f1_score(y, prediction, zero_division=0)),
            "balanced_accuracy": float(balanced_accuracy_score(y, prediction)),
            "precision": float(precision_score(y, prediction, zero_division=0)),
            "recall": float(recall_score(y, prediction, zero_division=0)),
            "mcc": float(matthews_corrcoef(y, prediction)),
        }
    )
    return metrics


def select_classification_threshold(
    labels: Sequence[int],
    scores: Sequence[float],
) -> tuple[float, dict[str, float]]:
    """Select the published robust threshold on validation predictions only.

    The primary objective is the minimum of F1, balanced accuracy, precision,
    recall, and MCC mapped to [0, 1]. The mean of those five terms is a small
    tie-breaking preference; exact remaining ties prefer the higher threshold.
    """
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    if y.size == 0 or np.unique(y).size < 2:
        raise ValueError("threshold selection requires both classes")
    candidates = np.unique(s)
    candidates = np.concatenate(
        ([np.nextafter(candidates.min(), -np.inf)], candidates)
    )
    best: tuple[float, float, float, dict[str, float]] | None = None
    for threshold in candidates:
        metrics = classification_metrics(y, s, float(threshold))
        terms = np.asarray(
            [
                metrics["f1"],
                metrics["balanced_accuracy"],
                metrics["precision"],
                metrics["recall"],
                (metrics["mcc"] + 1.0) / 2.0,
            ],
            dtype=np.float64,
        )
        objective = float(terms.min() + 0.01 * terms.mean())
        candidate = (objective, float(terms.mean()), float(threshold), metrics)
        if best is None or candidate[:3] > best[:3]:
            best = candidate
    assert best is not None
    report = dict(best[3])
    report["selection_objective"] = best[0]
    return best[2], report


def bedroc(labels: np.ndarray, scores: np.ndarray, alpha: float = 80.5) -> float:
    from rdkit.ML.Scoring.Scoring import CalcBEDROC

    order = np.argsort(-scores, kind="stable")
    ranked = [[int(labels[index])] for index in order]
    if labels.sum() == 0 or labels.sum() == labels.size:
        return float("nan")
    return float(CalcBEDROC(ranked, 0, alpha))


def tie_averaged_bedroc(labels: np.ndarray, scores: np.ndarray, alpha: float = 80.5) -> float:
    """Exact expected BEDROC for uniform permutations within equal-score blocks."""
    y, s = np.asarray(labels, dtype=int), np.asarray(scores, dtype=float)
    n, positive = len(y), int(y.sum())
    if not 0 < positive < n:
        return float("nan")
    order = np.argsort(-s, kind="stable")
    y, s = y[order], s[order]
    starts = np.r_[0, np.flatnonzero(s[1:] != s[:-1]) + 1]
    lengths = np.diff(np.r_[starts, n])
    weights = np.exp(-alpha * (np.arange(n) + 1) / n)
    expected = float(np.sum(np.add.reduceat(weights, starts) * np.add.reduceat(y, starts) / lengths))
    denominator = (1-math.exp(-alpha)) / (n * math.expm1(alpha/n))
    rie = expected / (positive * denominator)
    ratio = positive/n
    upper = (1-math.exp(-alpha*ratio)) / (ratio*(1-math.exp(-alpha)))
    lower = (1-math.exp(alpha*ratio)) / (ratio*(1-math.exp(alpha)))
    return (rie-lower)/(upper-lower)


def enrichment_factor(labels: np.ndarray, scores: np.ndarray, fraction: float) -> float:
    positives = float(labels.sum())
    if positives <= 0:
        return float("nan")
    count = max(1, int(np.ceil(labels.size * fraction)))
    top = labels[np.argsort(-scores, kind="stable")[:count]].sum()
    return float((top / count) / (positives / labels.size))


def robust_enrichment(labels: np.ndarray, scores: np.ndarray, fraction: float) -> float:
    positives = int(labels.sum())
    negatives = int(labels.size - positives)
    if positives == 0 or negatives == 0:
        return float("nan")
    count = max(1, int(np.ceil(labels.size * fraction)))
    order = np.argsort(-scores, kind="stable")[:count]
    tp = int(labels[order].sum())
    fp = count - tp
    tpr = tp / positives
    fpr = fp / negatives
    return float(tpr / max(fpr, 1.0 / negatives))


def targetwise_metrics(
    labels: Sequence[int],
    scores: Sequence[float],
    target_ids: Sequence[str],
    ligand_ids: Sequence[str] | None = None,
) -> tuple[dict[str, float], list[dict[str, float | str | int]]]:
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    targets = np.asarray(target_ids, dtype=str)
    rows: list[dict[str, float | str | int]] = []
    ligands = np.asarray(ligand_ids, dtype=str) if ligand_ids is not None else None
    for target in sorted(set(targets.tolist())):
        mask = targets == target
        target_y, target_s = y[mask], s[mask]
        if ligands is not None:
            target_ligands = ligands[mask]
            best: dict[str, int] = {}
            for index, ligand in enumerate(target_ligands.tolist()):
                if ligand not in best or target_s[index] > target_s[best[ligand]]:
                    best[ligand] = index
            selected = np.asarray(list(best.values()), dtype=np.int64)
            target_y, target_s = target_y[selected], target_s[selected]
        if np.unique(target_y).size < 2:
            continue
        row: dict[str, float | str | int] = {
            "target_id": target,
            "pairs": int(mask.sum()),
            "positives": int(target_y.sum()),
            "auroc": float(roc_auc_score(target_y, target_s)),
            "aupr": pr_curve_auc(target_y, target_s),
            "bedroc": bedroc(target_y, target_s),
        }
        for percent in (0.5, 1.0, 2.0, 5.0):
            fraction = percent / 100.0
            key = str(percent).replace(".", "p")
            row[f"ef_{key}"] = enrichment_factor(target_y, target_s, fraction)
            row[f"re_{key}"] = robust_enrichment(target_y, target_s, fraction)
        rows.append(row)
    aggregate: dict[str, float] = {"valid_targets": float(len(rows))}
    for key in ("auroc", "aupr", "bedroc", "ef_0p5", "ef_1p0", "ef_2p0", "ef_5p0", "re_0p5", "re_1p0", "re_2p0", "re_5p0"):
        values = np.asarray([float(row[key]) for row in rows], dtype=np.float64)
        aggregate[f"mean_{key}"] = float(np.nanmean(values)) if values.size else float("nan")
        aggregate[f"median_{key}"] = float(np.nanmedian(values)) if values.size else float("nan")
    return aggregate, rows
