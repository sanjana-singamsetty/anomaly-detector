"""NAB secondary check (D21): each series is its own service, budget 1 page/day.

Fit (baseline, scale, threshold) on the first 40% of each cleaned series; score the last
60%. Systems: A (|z|, naive paging, no cap) and C-univariate (|z|, grouping, hard cap).
No IsolationForest: with one series there is nothing multivariate for it to add.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .baseline import fit_baseline
from .budget import budget_threshold
from .data import load_nab
from .download import manifest
from .grouping import apply_daily_cap, group_alerts
from .metrics import delay_stats

STEP_MIN = 5
FIT_FRAC = 0.4
NAB_BUDGET = 1
NAB_GAP_STEPS = 6  # 30 min, fixed (no labelled tuning set on NAB)
SYSTEMS = {"A_baseline": (0, False), "C_univariate": (NAB_GAP_STEPS, True)}


def nab_paths() -> list[str]:
    return sorted(p[len("data/"):] for p in manifest()["nab"] if p.startswith("data/"))


def eval_series(raw: Path, path: str) -> dict:
    s, rep, windows, points = load_nab(raw, path)
    x = s.to_numpy()[:, None]
    minutes = (s.index.asi8 // 60_000_000_000).astype(np.int64)
    n = len(x)
    k = int(FIT_FRAC * n)
    lo = np.nanpercentile(x[:k], 1)
    hi = np.nanpercentile(x[:k], 99)
    base = fit_baseline(x[:k], minutes[:k], abs_floor=max(0.01 * (hi - lo), 1e-9))
    # no clip on NAB: with one series, clipped ties at 50 can exceed the budget and leave no
    # usable threshold (seen on ec2_cpu_utilization_24ae8d). The scale floor already prevents inf.
    score = np.abs(base.z(x, minutes, clip=None))[:, 0]
    fit_days = k * STEP_MIN / 1440
    score_start = minutes[k]
    win = [(int(a.value // 60_000_000_000), int(b.value // 60_000_000_000)) for a, b in windows]
    pts = [int(p.value // 60_000_000_000) for p in points]
    win_scored = [(i, w) for i, w in enumerate(win) if w[0] >= score_start]
    win_excluded = [w for w in win if w[0] < score_start]
    out = {"series": path, "data_quality": rep, "windows_total": len(win), "windows_scored": len(win_scored),
           "score_days": round((n - k) * STEP_MIN / 1440, 2), "systems": {}}
    for name, (gap, cap) in SYSTEMS.items():
        th = budget_threshold([score[:k]], fit_days, NAB_BUDGET, gap)
        alert = np.nan_to_num(score, nan=-np.inf) >= th
        st, _, _ = group_alerts(alert, gap)
        t = minutes[st]
        paged = apply_daily_cap(t, NAB_BUDGET if cap else None)
        t = t[paged & (t >= score_start)]
        # pages inside windows excluded (started in the fit part) are not scored either way
        t = np.array([u for u in t if not any(a <= u <= b for a, b in win_excluded)], dtype=np.int64)
        detected, tp = {}, 0
        for u in sorted(t):
            for i, (a, b) in win_scored:
                if a <= u <= b and i not in detected:
                    detected[i] = int(u)
                    tp += 1
                    break
        d_start = [detected[i] - win[i][0] for i in detected]
        d_label = []
        for i in detected:
            inside = [p for p in pts if win[i][0] <= p <= win[i][1]]
            if inside:
                d_label.append(detected[i] - inside[0])
        out["systems"][name] = {
            "threshold": float(th), "pages": int(len(t)), "tp": tp, "fp": int(len(t) - tp),
            "detected": len(detected), "windows": len(win_scored),
            "delay_from_window_start_min": delay_stats(d_start),
            "delay_from_label_min": delay_stats(d_label),
            "delays_start": d_start, "delays_label": d_label,
        }
    return out


def run(raw: Path, out_path: Path, log=print) -> dict:
    series = [eval_series(raw, p) for p in nab_paths()]
    pooled = {}
    for name in SYSTEMS:
        tp = sum(s["systems"][name]["tp"] for s in series)
        pages = sum(s["systems"][name]["pages"] for s in series)
        det = sum(s["systems"][name]["detected"] for s in series)
        wins = sum(s["systems"][name]["windows"] for s in series)
        days = sum(s["score_days"] for s in series)
        ds = [d for s in series for d in s["systems"][name]["delays_start"]]
        dl = [d for s in series for d in s["systems"][name]["delays_label"]]
        pooled[name] = {
            "pages": pages, "tp": tp, "precision": tp / pages if pages else None,
            "detected": det, "windows": wins, "recall": det / wins if wins else None,
            "pages_per_series_day": pages / days if days else None,
            "delay_from_window_start_min": delay_stats(ds),
            "delay_from_label_min": delay_stats(dl),
        }
    res = {"budget_per_series_day": NAB_BUDGET, "fit_frac": FIT_FRAC, "gap_steps_C": NAB_GAP_STEPS,
           "n_series": len(series), "pooled": pooled, "series": series}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=1, default=float))
    log(f"wrote {out_path}: " + ", ".join(f"{k} precision={v['precision']} recall={v['recall']}" for k, v in pooled.items()))
    return res
