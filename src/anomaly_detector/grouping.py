"""Alert points -> incidents -> pages (D9, D21).

An incident is a run of alert points on one machine whose gaps (non-alert steps in
between) are <= gap. gap=0 means only contiguous runs merge (naive paging: every
excursion is its own page). The page fires at the incident's first point, which is
known causally the moment it happens.
"""
from __future__ import annotations

import numpy as np


def group_alerts(alert: np.ndarray, gap: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (starts, ends, incident_id per point with -1 for non-alert points)."""
    alert = np.asarray(alert, dtype=bool)
    ids = np.full(len(alert), -1, dtype=np.int64)
    idx = np.flatnonzero(alert)
    if len(idx) == 0:
        e = np.array([], dtype=np.int64)
        return e, e, ids
    new = np.concatenate([[True], np.diff(idx) > gap + 1])
    inc = np.cumsum(new) - 1
    ids[idx] = inc
    starts = idx[new]
    ends = idx[np.concatenate([new[1:], [True]])]
    return starts, ends, ids


def apply_daily_cap(times: np.ndarray, budget: int | None, day_len: int = 1440) -> np.ndarray:
    """Hard cap: in time order, at most `budget` pages per calendar day; the rest are suppressed.

    `times` are absolute minutes (any order). Returns a bool mask 'paged' aligned with `times`.
    """
    times = np.asarray(times)
    if budget is None or len(times) == 0:
        return np.ones(len(times), dtype=bool)
    order = np.argsort(times, kind="stable")
    day = times[order] // day_len
    paged_sorted = np.zeros(len(times), dtype=bool)
    # rank within day
    first = np.concatenate([[True], day[1:] != day[:-1]])
    grp_start = np.maximum.accumulate(np.where(first, np.arange(len(day)), 0))
    rank = np.arange(len(day)) - grp_start
    paged_sorted = rank < budget
    paged = np.empty(len(times), dtype=bool)
    paged[order] = paged_sorted
    return paged
