"""System E: a LightGBM page re-ranker on top of System C's candidate incidents.

System C pages the first point of every incident whose score crosses a budget threshold.
System E lowers that threshold (a candidate budget of CAND_MULT x the page budget), groups
candidates the same way, and lets a small gradient-boosted model decide which candidates
deserve a page. The decision is taken at t_d = min(start + HOLD, end): features use only
points <= t_d, so the model is causal and HOLD minutes is the delay it may add.

Time discipline (no peeking at the score range):
  tune range [t0, t1) is split into  fit  [t0, t0 + FIT_FRAC*(t1-t0))  -> train the model
                                     calib [rest of the tune range)    -> pick the probability
                                                                          threshold from the budget
  score range [t1, t2) is only replayed.
The page label for training is "t_d falls inside [segment start, segment end + 5 min]", the
same rule the evaluation uses for a true positive.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .budget import union_days
from .grouping import apply_daily_cap, group_alerts
from .metrics import GRACE, match_pages
from .replay import owner_of, owners, rng, summarize, tune_thresholds
from .scoring import combine

CAND_MULT = 4
HOLD = 3
FIT_FRAC = 0.6
Z_CROSS = 3.0
FEATURES = [
    "s_max", "s_mean", "s_at_start", "s_over_th", "top3_max", "zif_max", "zae_max",
    "n_metrics_over3", "duration", "hour", "min_since_prev", "prev_24h", "alert_frac_60",
]
LGBM_PARAMS = dict(n_estimators=150, learning_rate=0.05, num_leaves=7, min_child_samples=20,
                   subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                   random_state=0, verbose=-1)


@dataclass
class Candidates:
    """Candidate incidents of one machine. Times are test-half indices."""
    start: np.ndarray
    t_d: np.ndarray
    X: np.ndarray  # (n, len(FEATURES)) float32
    label: np.ndarray  # 1 if t_d is inside a labeled segment (+ grace)
    ids: np.ndarray  # incident id per test point (-1 = no alert), for V-measure


def candidates_for(f, zae: np.ndarray, w: float, gap: int, th: float, hold: int = HOLD) -> Candidates:
    s = combine(f.top3, f.zif, w)
    alert = np.nan_to_num(s, nan=-np.inf) >= th
    st, en, ids = group_alerts(alert, gap)
    td = np.minimum(st + hold, en)
    n_over = (np.nan_to_num(np.abs(f.z), nan=0.0) >= Z_CROSS).sum(axis=1)
    csum_alert = np.concatenate([[0], np.cumsum(alert)])
    rows = []
    for i, (a, d) in enumerate(zip(st, td)):
        win = slice(a, d + 1)
        prev_end = en[i - 1] if i else None
        since = float(a - prev_end) if prev_end is not None else 1440.0
        prev24 = float(np.sum((st[:i] >= a - 1440)))
        lo60 = max(0, a - 60)
        frac60 = float(csum_alert[a] - csum_alert[lo60]) / max(1, a - lo60)
        rows.append([
            np.nanmax(s[win]), np.nanmean(s[win]), s[a], s[a] / th if th > 0 else 0.0,
            np.nanmax(f.top3[win]), np.nanmax(f.zif[win]), np.nanmax(zae[win]),
            float(n_over[win].max()), float(d - a + 1), float(((f.offset + a) // 60) % 24),
            min(since, 1440.0), prev24, frac60,
        ])
    X = np.asarray(rows, dtype=np.float32).reshape(-1, len(FEATURES))
    lab = np.zeros(len(st), dtype=np.int8)
    for s0, e0 in f.segs:
        lab[(td >= s0) & (td <= e0 + GRACE)] = 1
    return Candidates(st, td, X, lab, ids)


def _in(c: Candidates, f, lo, hi):
    a, b = rng(f, lo, hi)
    return (c.t_d >= a) & (c.t_d < b)


def fit_ranker(feats, cands, lo, hi):
    from lightgbm import LGBMClassifier

    X = np.concatenate([cands[f.name].X[_in(cands[f.name], f, lo, hi)] for f in feats])
    y = np.concatenate([cands[f.name].label[_in(cands[f.name], f, lo, hi)] for f in feats])
    model = LGBMClassifier(**LGBM_PARAMS).fit(X, y)
    return model, {"n_train": int(len(y)), "n_pos": int(y.sum())}


def prob_threshold(feats, cands, probs, budget, lo, hi, scope="team") -> dict[str, float]:
    """Per owner: lowest probability threshold whose page count on [lo, hi) stays <= budget * days."""
    ths = {}
    for o, fs in owners(feats, scope).items():
        p = np.concatenate([probs[f.name][_in(cands[f.name], f, lo, hi)] for f in fs])
        days = union_days([(f.offset + rng(f, lo, hi)[0], f.offset + rng(f, lo, hi)[1]) for f in fs])
        k = int(np.floor(budget * days))
        if k <= 0 or len(p) == 0:
            ths[o] = 1.0 + 1e-9
        elif k >= len(p):
            ths[o] = float(p.min())
        else:
            ths[o] = float(np.sort(p)[::-1][k - 1])
    return ths


def run_reranked(feats, cands, probs, ths, budget, lo, hi, cap=True, scope="team") -> dict:
    """Replay up to `hi`, page candidates with prob >= owner threshold at t_d under the daily cap,
    evaluate pages and segments in [lo, hi). Mirrors replay.run_system."""
    per_owner = {}
    for o, fs in owners(feats, scope).items():
        recs = []
        for mi, f in enumerate(fs):
            c = cands[f.name]
            _, b = rng(f, lo, hi)
            keep = (probs[f.name] >= ths[o]) & (c.t_d < b)
            for t in c.t_d[keep]:
                recs.append((f.offset + int(t), mi, int(t)))
        times = np.array([r[0] for r in recs], dtype=np.int64)
        paged = apply_daily_cap(times, budget if cap else None)
        res = dict(pages=0, tp=0, suppressed=0, segments=0, detected=0, delays=[], vm_true=[], vm_pred=[],
                   hit100=[], hit150=[], max_pages_per_day=0, days=0.0)
        day_counts: dict[int, int] = {}
        iv = []
        for mi, f in enumerate(fs):
            a, b = rng(f, lo, hi)
            iv.append((f.offset + a, f.offset + b))
            mine = [(r, p) for r, p in zip(recs, paged) if r[1] == mi and a <= r[2] < b]
            res["suppressed"] += sum(1 for _, p in mine if not p)
            page_t = np.array(sorted(r[2] for r, p in mine if p), dtype=np.int64)
            for t in page_t:
                d = (f.offset + int(t)) // 1440
                day_counts[d] = day_counts.get(d, 0) + 1
            seg_list = [s_ for s_ in f.segs if a <= s_[0] < b]
            tp, det = match_pages(page_t, seg_list)
            res["pages"] += len(page_t)
            res["tp"] += int(tp.sum())
            res["segments"] += len(seg_list)
            res["detected"] += len(det)
            for k, t in det.items():
                res["delays"].append(t - seg_list[k][0])
            ids = cands[f.name].ids
            for j, (s0, e0) in enumerate(seg_list):
                pts = ids[s0:min(e0 + 1, b)]
                pts = pts[pts >= 0]
                res["vm_true"].extend([f"{f.name}:{j}"] * len(pts))
                res["vm_pred"].extend([f"{f.name}:{p}" for p in pts])
        res["days"] = union_days(iv)
        res["max_pages_per_day"] = max(day_counts.values(), default=0)
        per_owner[o] = res
    return summarize(per_owner)


def evaluate_rerank(feats, zae: dict, w: float, gap: int, budget: int, t0: float, t1: float, t2: float,
                    hold: int = HOLD, cand_mult: int = CAND_MULT, scope: str = "team") -> dict:
    """Full System E on one split. Returns the summary plus the fitted model and config."""
    t_fit = t0 + FIT_FRAC * (t1 - t0)
    cand_th = tune_thresholds(feats, scope, w, gap, budget * cand_mult, t0, t_fit)
    cands = {f.name: candidates_for(f, zae[f.name], w, gap, cand_th[owner_of(f, scope)], hold=hold) for f in feats}
    model, info = fit_ranker(feats, cands, t0, t_fit)
    probs = {n: (model.predict_proba(c.X)[:, 1] if len(c.X) else np.zeros(0)) for n, c in cands.items()}
    ths = prob_threshold(feats, cands, probs, budget, t_fit, t1, scope)
    res = run_reranked(feats, cands, probs, ths, budget, t1, t2, scope=scope)
    res["config"] = {"w": w, "gap": gap, "hold": hold, "cand_mult": cand_mult, "fit_range": [t0, t_fit],
                     "calib_range": [t_fit, t1], "score_range": [t1, t2], "cand_thresholds": cand_th,
                     "prob_thresholds": ths, **info,
                     "feature_importance": dict(zip(FEATURES, map(int, model.feature_importances_)))}
    return {"result": res, "model": model, "cands": cands, "probs": probs}


HOLD_GRID = (0, 3, 5)
MULT_GRID = (2, 4, 8)


def tune_hold_mult(feats, zae, w, gap, budget, t0, t1, scope="team"):
    """Pick (hold, cand_mult) for System E inside the tune range only.

    Nested split of [t0, t1): an inner System E is fitted and calibrated on the first 60% and
    replayed on the last 40%. Objective = detected segments there (same as C's tuning objective),
    ties -> fewer pages, then the shorter hold.
    """
    t_in = t0 + 0.6 * (t1 - t0)
    grid = []
    for h in HOLD_GRID:
        for m in MULT_GRID:
            r = evaluate_rerank(feats, zae, w, gap, budget, t0, t_in, t1, hold=h, cand_mult=m, scope=scope)
            p = r["result"]["pooled"]
            grid.append({"hold": h, "cand_mult": m, "detected": p["detected"], "pages": p["pages"],
                         "precision": p["precision"]})
    best = max(grid, key=lambda x: (x["detected"], -x["pages"], -x["hold"]))
    return best["hold"], best["cand_mult"], grid
