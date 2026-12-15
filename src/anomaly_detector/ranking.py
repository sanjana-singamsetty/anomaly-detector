"""Rank metrics for the on-call engineer: which moved first and how far (D20)."""
from __future__ import annotations

import numpy as np

Z_CROSS = 3.0
WINDOW = 30


def rank_metrics(z: np.ndarray, start: int, page: int, window: int = WINDOW) -> list[int]:
    """Rank columns of z by earliest |z| >= 3 in [start - window, page + window], ties by peak |z|.

    Metrics that never cross rank after all that do, ordered by peak |z|.
    Note: page + window looks 30 min past the page; the ranking is shown on the incident
    view while the engineer works it, not at the moment of paging.
    """
    lo, hi = max(0, start - window), min(len(z), page + window + 1)
    a = np.nan_to_num(np.abs(z[lo:hi]), nan=0.0)
    if len(a) == 0:
        return list(range(z.shape[1]))
    crossed = a >= Z_CROSS
    first = np.where(crossed.any(axis=0), crossed.argmax(axis=0), len(a) + 1)
    peak = a.max(axis=0)
    order = np.lexsort((-peak, first))
    return order.tolist()
