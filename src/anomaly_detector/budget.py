"""Threshold from the alert budget, not a fixed score (D16)."""
from __future__ import annotations

import numpy as np

from .grouping import group_alerts


def union_days(intervals: list[tuple[int, int]], day_len: int = 1440) -> float:
    """Length of the union of [a, b) minute intervals, in days."""
    total, cur_a, cur_b = 0, None, None
    for a, b in sorted(intervals):
        if cur_b is None or a > cur_b:
            if cur_b is not None:
                total += cur_b - cur_a
            cur_a, cur_b = a, b
        else:
            cur_b = max(cur_b, b)
    if cur_b is not None:
        total += cur_b - cur_a
    return total / day_len


def count_incidents(scores: list[np.ndarray], th: float, gap: int) -> int:
    n = 0
    for s in scores:
        alert = np.nan_to_num(s, nan=-np.inf) >= th
        n += len(group_alerts(alert, gap)[0])
    return n


def budget_threshold(scores: list[np.ndarray], days: float, budget: float, gap: int, iters: int = 30) -> float:
    """Lowest threshold, scanning down from the top, whose page count stays <= budget * days.

    Page count is not monotone in the threshold: at very low thresholds every point alerts
    and a machine collapses into a single giant incident. So we walk down from the maximum
    score through a log-spaced quantile ladder, stop at the first ladder step that breaks the
    budget, and bisect between it and the last step that held.
    `scores` must come from the tuning period only; the result is frozen for scoring.
    """
    target = budget * days
    allv = np.concatenate([s[~np.isnan(s)] for s in scores]) if scores else np.array([0.0])
    top = float(allv.max()) + 1e-9
    tails = np.logspace(-7, np.log10(0.5), 120)  # fraction of points above the threshold
    ladder = np.quantile(allv, 1.0 - tails)
    ok = top
    bad = None
    for th in ladder:
        if count_incidents(scores, th, gap) <= target:
            ok = float(th)
        else:
            bad = float(th)
            break
    if bad is None:
        return ok
    for _ in range(iters):
        mid = 0.5 * (ok + bad)
        if count_incidents(scores, mid, gap) <= target:
            ok = mid
        else:
            bad = mid
    return ok
