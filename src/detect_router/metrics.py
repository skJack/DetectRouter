"""Small metric helpers without sklearn as a hard dependency."""

from __future__ import annotations

from typing import Iterable, List, Tuple

import numpy as np


def _auc(x: np.ndarray, y: np.ndarray) -> float:
    order = np.argsort(x)
    trapezoid = getattr(np, "trapezoid", np.trapz)
    return float(trapezoid(y[order], x[order]))


def roc_curve_auc(real_scores: Iterable[float], sample_scores: Iterable[float]) -> Tuple[List[float], List[float], float]:
    real = list(real_scores)
    samples = list(sample_scores)
    scores = np.asarray(real + samples, dtype=float)
    labels = np.asarray([0] * len(real) + [1] * len(samples))
    if scores.size == 0 or labels.min() == labels.max():
        return [0.0, 1.0], [0.0, 1.0], 0.5
    order = np.argsort(-scores, kind="mergesort")
    labels = labels[order]
    positives = max(int(labels.sum()), 1)
    negatives = max(int((1 - labels).sum()), 1)
    tps = np.cumsum(labels == 1)
    fps = np.cumsum(labels == 0)
    tpr = np.concatenate([[0.0], tps / positives, [1.0]])
    fpr = np.concatenate([[0.0], fps / negatives, [1.0]])
    return fpr.tolist(), tpr.tolist(), _auc(fpr, tpr)


def precision_recall_auc(real_scores: Iterable[float], sample_scores: Iterable[float]) -> Tuple[List[float], List[float], float]:
    real = list(real_scores)
    samples = list(sample_scores)
    scores = np.asarray(real + samples, dtype=float)
    labels = np.asarray([0] * len(real) + [1] * len(samples))
    if scores.size == 0 or labels.sum() == 0:
        return [1.0], [0.0], 0.0
    order = np.argsort(-scores, kind="mergesort")
    labels = labels[order]
    tps = np.cumsum(labels == 1)
    fps = np.cumsum(labels == 0)
    precision = tps / np.maximum(tps + fps, 1)
    recall = tps / max(int(labels.sum()), 1)
    precision = np.concatenate([[1.0], precision])
    recall = np.concatenate([[0.0], recall])
    return precision.tolist(), recall.tolist(), _auc(recall, precision)
