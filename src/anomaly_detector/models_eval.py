"""Lightweight model comparison -> results/models.json.

Systems compared at the same budget, scope and splits as results/smd.json:
  C  = current full system (IsolationForest blend, grouping, hard cap)       - from replay.run_system
  D  = C with the IsolationForest swapped for a tiny autoencoder (w, gap re-tuned)
  E  = C's candidates re-ranked by a LightGBM page model (hold, cand_mult tuned in the tune range)
Every tuned value comes from the tune range of its split. The score range is only replayed.
"""
from __future__ import annotations

import dataclasses
import json
import time
from pathlib import Path

import numpy as np

from .evaluate import FOLDS, HEADLINE_SPLIT, evaluate_split, spread, tune_w_gap
from .rerank import FEATURES, evaluate_rerank, tune_hold_mult


def _owner_spread(results):
    vals = {"precision": [], "recall": [], "median_delay": [], "v_measure": []}
    for r in results:
        for o in r["owners"].values():
            vals["precision"].append(o["precision"])
            vals["recall"].append(o["recall"])
            vals["median_delay"].append(o["delay"]["median"])
            vals["v_measure"].append(o["grouping"]["v_measure"])
    return {k: spread(v) for k, v in vals.items()}


def run_split(feats, zae, budget, t0, t1, t2):
    c_split = evaluate_split(feats, budget, t0, t1, t2)
    w, g = c_split["tuned"]["w"], c_split["tuned"]["gap"]
    c = c_split["systems"]["C_full"]

    fd = [dataclasses.replace(f, zif=zae[f.name]) for f in feats]
    d_split = evaluate_split(fd, budget, t0, t1, t2)
    d = d_split["systems"]["C_full"]
    d["config"]["tuned"] = {"w": d_split["tuned"]["w"], "gap": d_split["tuned"]["gap"]}

    h, m, grid = tune_hold_mult(feats, zae, w, g, budget, t0, t1)
    e_full = evaluate_rerank(feats, zae, w, g, budget, t0, t1, t2, hold=h, cand_mult=m)
    e = e_full["result"]
    e["config"]["grid"] = grid
    return {"split": [t0, t1, t2], "C_full": c, "D_autoencoder": d, "E_reranker": e}, e_full


def run(feats, zae, out_path: Path, budget: int = 5, log=print):
    t_start = time.time()
    head, e_head = run_split(feats, zae, budget, *HEADLINE_SPLIT)
    log("headline: " + ", ".join(f"{k} precision={head[k]['pooled']['precision']:.3f}"
                                 for k in ("C_full", "D_autoencoder", "E_reranker")))
    folds = []
    for (a, b, c) in FOLDS:
        r, _ = run_split(feats, zae, budget, a, b, c)
        folds.append(r)
        log(f"fold score[{b},{c}): " + ", ".join(f"{k}={r[k]['pooled']['precision']:.3f}"
                                                  for k in ("C_full", "D_autoencoder", "E_reranker")))
    names = ("C_full", "D_autoencoder", "E_reranker")
    out = {
        "budget": budget, "scope": "team", "features": FEATURES,
        "headline": head, "folds": folds,
        "fold_spread": {n: _owner_spread([fo[n] for fo in folds]) for n in names},
        "runtime_sec": round(time.time() - t_start, 1),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=1, default=float))
    log(f"wrote {out_path} in {out['runtime_sec']}s")
    return out, e_head
