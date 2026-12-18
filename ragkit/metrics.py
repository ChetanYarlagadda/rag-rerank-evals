"""Retrieval metrics for the single-gold-chunk setting, plus bootstrap statistics."""
from __future__ import annotations

import math

import numpy as np


def rank_of(gold: int, ranked_ids: list[int]) -> int | None:
    """1-based rank of the gold id, or None when it was not retrieved."""
    try:
        return ranked_ids.index(gold) + 1
    except ValueError:
        return None


def per_query(rank: int | None) -> dict[str, float]:
    """Metrics for one query. With one relevant chunk, recall@k is 'gold in top k' and
    nDCG@10 reduces to 1 / log2(1 + rank)."""
    hit = lambda k: float(rank is not None and rank <= k)  # noqa: E731
    return {
        "hit@1": hit(1),
        "recall@5": hit(5),
        "recall@10": hit(10),
        "mrr@10": 1.0 / rank if rank and rank <= 10 else 0.0,
        "ndcg@10": 1.0 / math.log2(1 + rank) if rank and rank <= 10 else 0.0,
    }


def bootstrap_ci(values, n: int = 5000, seed: int = 0) -> tuple[float, float]:
    """95% percentile bootstrap interval of the mean."""
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n, len(v)))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def paired_bootstrap(a, b, n: int = 5000, seed: int = 0) -> tuple[float, float, float, float]:
    """Mean of (a - b) over the same queries, its 95% interval, and a two-sided p-value."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(n, len(d)))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    p = 2 * min((means <= 0).mean(), (means >= 0).mean())
    return float(d.mean()), float(lo), float(hi), float(min(1.0, p))
