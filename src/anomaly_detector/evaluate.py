"""SMD evaluation: time splits, tuning, systems, budgets, scopes, folds -> results/smd.json (D13-D20).

Every tuned value (w, gap, thresholds) is chosen on a tune range [0, t) of each machine's
test half and scored on a later range [t, s). Never random splits.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .replay import SYSTEMS, resolve, run_system, tune_thresholds
from .scoring import W_GRID

GAP_GRID = (5, 15, 30)
HEADLINE_SPLIT = (0.0, 0.4, 1.0)  # tune [0, .4), score [.4, 1)
FOLDS = [(0.0, 0.30, 0.53), (0.0, 0.53, 0.77), (0.0, 0.77, 1.0)]
BUDGETS = (1, 2, 3, 5, 8, 10)
TARGETS = {"precision": 0.70, "median_delay_min": 5.0, "v_measure": 0.80}


def tune_w_gap(feats, budget, t0, t1, scope="team"):
    """Pick (w, gap) for System C maximising detected segments on the tune range, with cap on."""
    grid = []
    for w in W_GRID:
        for g in GAP_GRID:
            ths = tune_thresholds(feats, scope, w, g, budget, t0, t1)
            r = run_system(feats, scope, w, g, True, budget, ths, t0, t1)["pooled"]
            grid.append({"w": w, "gap": g, "detected": r["detected"], "pages": r["pages"], "precision": r["precision"]})
    best = max(grid, key=lambda x: (x["detected"], -x["pages"], -x["gap"]))
    return best["w"], best["gap"], grid


def evaluate_split(feats, budget, t0, t1, t2, scope="team", w_gap=None, rank=False):
    assert t0 < t1 <= t2, "score range must come after the tune range"
    if w_gap is None:
        w, g, grid = tune_w_gap(feats, budget, t0, t1, scope)
    else:
        (w, g), grid = w_gap, None
    out = {"tuned": {"w": w, "gap": g, "grid": grid, "tune_range": [t0, t1], "score_range": [t1, t2]}, "systems": {}}
    for name in SYSTEMS:
        sw, sg, cap = resolve(name, w, g)
        ths = tune_thresholds(feats, scope, sw, sg, budget, t0, t1)  # tune range only
        res = run_system(feats, scope, sw, sg, cap, budget, ths, t1, t2, rank=rank and name == "C_full")
        res["config"] = {"w": sw, "gap": sg, "hard_cap": cap, "thresholds": ths}
        out["systems"][name] = res
    return out


def spread(values):
    v = [x for x in values if x is not None]
    if not v:
        return {"mean": None, "min": None, "max": None, "n": 0}
    return {"mean": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v)), "n": len(v)}


def run(feats, out_path: Path, budget: int = 5, log=print) -> dict:
    t_start = time.time()
    t0, t1, t2 = HEADLINE_SPLIT
    log("headline: tuning w/gap and thresholds on tune range ...")
    head = evaluate_split(feats, budget, t0, t1, t2, rank=True)
    w, g = head["tuned"]["w"], head["tuned"]["gap"]
    log(f"  tuned w={w} gap={g}")

    curve = {}
    for b in BUDGETS:
        curve[str(b)] = {k: v["pooled"] for k, v in evaluate_split(feats, b, t0, t1, t2, w_gap=(w, g))["systems"].items()}
    log("budget curve done")

    scopes = {}
    for sc in ("machine", "fleet"):
        r = evaluate_split(feats, budget, t0, t1, t2, scope=sc, w_gap=(w, g))
        scopes[sc] = {k: v["pooled"] for k, v in r["systems"].items()}
    log("scopes done")

    folds = []
    for (a, b_, c) in FOLDS:
        r = evaluate_split(feats, budget, a, b_, c)
        folds.append(r)
        log(f"fold tune[{a},{b_}) score[{b_},{c}) w={r['tuned']['w']} gap={r['tuned']['gap']} "
            f"C precision={r['systems']['C_full']['pooled']['precision']}")

    fold_spread = {}
    for name in SYSTEMS:
        vals = {"precision": [], "recall": [], "median_delay": [], "v_measure": []}
        for r in folds:
            for o in r["systems"][name]["owners"].values():
                vals["precision"].append(o["precision"])
                vals["recall"].append(o["recall"])
                vals["median_delay"].append(o["delay"]["median"])
                vals["v_measure"].append(o["grouping"]["v_measure"])
        fold_spread[name] = {k: spread(v) for k, v in vals.items()}

    c = head["systems"]["C_full"]
    hard_cap_ok = all(o["max_pages_per_day"] <= budget for o in c["owners"].values())
    assert hard_cap_ok, "hard cap violated"
    result = {
        "budget": budget,
        "scope": "team",
        "targets": TARGETS,
        "split": {"tune": [t0, t1], "score": [t1, t2], "unit": "fraction of each machine's test half"},
        "n_machines": len(feats),
        "n_segments_total": int(sum(len(f.segs) for f in feats)),
        "test_minutes_total": int(sum(f.n for f in feats)),
        "headline": head,
        "budget_curve": curve,
        "scopes": scopes,
        "folds": folds,
        "fold_spread": fold_spread,
        "checks": {
            "hard_cap_holds_C": hard_cap_ok,
            "max_pages_per_team_day_C": max(o["max_pages_per_day"] for o in c["owners"].values()),
            "tuned_on_tune_range_only": True,
        },
        "runtime_sec": round(time.time() - t_start, 1),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=1, default=float))
    log(f"wrote {out_path} in {result['runtime_sec']}s")
    return result
