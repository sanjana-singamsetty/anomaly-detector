"""Event-level evaluation (D17-D20). No point-adjust."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import homogeneity_completeness_v_measure

GRACE = 5  # minutes after segment end in which a page still counts


def match_pages(page_times, segs, grace: int = GRACE):
    """Match pages (sorted test indices) to labeled segments.

    A page is a TP if it falls in [start, end + grace] of a segment not yet paged.
    A repeat page into an already-paged segment is a FP (it spent budget).
    Returns (tp mask per page, {segment index: first TP page time}).
    """
    page_times = np.sort(np.asarray(page_times, dtype=np.int64))
    tp = np.zeros(len(page_times), dtype=bool)
    detected: dict[int, int] = {}
    if not segs:
        return tp, detected
    s = np.array([a for a, _ in segs])
    e = np.array([b for _, b in segs]) + grace
    for i, t in enumerate(page_times):
        cand = np.flatnonzero((s <= t) & (t <= e))
        for c in cand:
            if int(c) not in detected:
                detected[int(c)] = int(t)
                tp[i] = True
                break
    return tp, detected


def delay_stats(delays) -> dict:
    d = np.asarray(delays, dtype=float)
    if len(d) == 0:
        return {"median": None, "p75": None, "n": 0}
    return {"median": float(np.median(d)), "p75": float(np.percentile(d, 75)), "n": int(len(d))}


def grouping_quality(true_ids, pred_ids) -> dict:
    """V-measure of predicted incident id vs true segment id over in-segment alert points."""
    if len(true_ids) < 2:
        return {"v_measure": None, "homogeneity": None, "completeness": None, "n_points": int(len(true_ids))}
    h, c, v = homogeneity_completeness_v_measure(true_ids, pred_ids)
    return {"v_measure": float(v), "homogeneity": float(h), "completeness": float(c), "n_points": int(len(true_ids))}


def hit_rate_at_p(ranked: list[int], truth: list[int], p: float) -> float:
    """HitRate@P%: share of ground-truth dims found in the top floor(P*|GT|) ranked dims."""
    if not truth:
        return float("nan")
    k = int(np.floor(p * len(truth)))
    return len(set(ranked[:k]) & set(truth)) / len(truth)
