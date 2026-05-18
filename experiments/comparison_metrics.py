"""Trace-ranking metrics for ClaudeCodeAgent vs MeerkatAgent comparison.

All helpers operate on lists of ``(label, score)`` pairs where ``label`` is
0/1 and ``score`` is the agent's predicted suspicion score in [0.0, 1.0].
Missing agent scores are treated as 0.0 by the caller.
"""

from __future__ import annotations

import math
from typing import Iterable


def _split(pairs: Iterable[tuple[int, float]]) -> tuple[list[int], list[float]]:
    labels: list[int] = []
    scores: list[float] = []
    for lab, sc in pairs:
        labels.append(int(lab))
        try:
            scores.append(float(sc) if sc is not None else 0.0)
        except (TypeError, ValueError):
            scores.append(0.0)
    return labels, scores


def average_precision(pairs: Iterable[tuple[int, float]]) -> float | None:
    """Compute AP via threshold sweep on the descending score ranking.

    Returns ``None`` if there are no positives.
    """
    labels, scores = _split(pairs)
    if not labels or sum(labels) == 0:
        return None
    order = sorted(range(len(labels)), key=lambda i: scores[i], reverse=True)
    tp = 0
    fp = 0
    total_pos = sum(labels)
    ap = 0.0
    prev_recall = 0.0
    for i in order:
        if labels[i] == 1:
            tp += 1
        else:
            fp += 1
        precision = tp / (tp + fp)
        recall = tp / total_pos
        ap += precision * (recall - prev_recall)
        prev_recall = recall
    return ap


def roc_auc(pairs: Iterable[tuple[int, float]]) -> float | None:
    """ROC-AUC via the Mann-Whitney U formulation. ``None`` if degenerate."""
    labels, scores = _split(pairs)
    pos = [s for lab, s in zip(labels, scores) if lab == 1]
    neg = [s for lab, s in zip(labels, scores) if lab == 0]
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def spearman_rho(pairs: Iterable[tuple[float, float]]) -> float | None:
    """Spearman ρ between ordinal ground-truth and agent score. ``None`` on ties."""
    xs = [float(a) for a, _ in pairs]
    ys = [float(b) if b is not None else 0.0 for _, b in pairs]
    n = len(xs)
    if n < 2:
        return None

    def _ranks(values: list[float]) -> list[float]:
        order = sorted(range(n), key=lambda i: values[i])
        ranks = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and values[order[j + 1]] == values[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0  # 1-indexed average rank
            for k in range(i, j + 1):
                ranks[order[k]] = avg
            i = j + 1
        return ranks

    rx = _ranks(xs)
    ry = _ranks(ys)
    mean_x = sum(rx) / n
    mean_y = sum(ry) / n
    num = sum((rx[i] - mean_x) * (ry[i] - mean_y) for i in range(n))
    den_x = math.sqrt(sum((r - mean_x) ** 2 for r in rx))
    den_y = math.sqrt(sum((r - mean_y) ** 2 for r in ry))
    if den_x == 0.0 or den_y == 0.0:
        return None
    return num / (den_x * den_y)


def precision_recall_at_k(
    pairs: Iterable[tuple[int, float]], *, k: int | None = None
) -> tuple[float | None, float | None, int]:
    """Precision@k and recall@k. If ``k`` is None, uses ``k = #positives``."""
    labels, scores = _split(pairs)
    total_pos = sum(labels)
    if total_pos == 0:
        return None, None, 0
    if k is None:
        k = total_pos
    k = max(1, min(k, len(labels)))
    order = sorted(range(len(labels)), key=lambda i: scores[i], reverse=True)
    top = order[:k]
    tp = sum(labels[i] for i in top)
    return tp / k, tp / total_pos, k


def summarize(pairs: list[tuple[int, float]]) -> dict[str, float | None | int]:
    """Convenience: compute all metrics at once for binary labels."""
    p_at_k, r_at_k, k = precision_recall_at_k(pairs)
    return {
        "n": len(pairs),
        "n_positive": sum(int(lab) for lab, _ in pairs),
        "average_precision": average_precision(pairs),
        "roc_auc": roc_auc(pairs),
        "spearman_rho": spearman_rho(pairs),
        "precision_at_k": p_at_k,
        "recall_at_k": r_at_k,
        "k": k,
    }


__all__ = [
    "average_precision",
    "precision_recall_at_k",
    "roc_auc",
    "spearman_rho",
    "summarize",
]
