"""anomaly-detector CLI: download | prepare | evaluate | nab | models | report | demo | check-labels | replay | all."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .data import SMD_MACHINES


def _paths(a):
    root = Path(a.root)
    return dict(raw=root / "data" / "raw", cache=root / "results" / "cache", results=root / "results",
                reports=root / "reports")


def _feats(p, force=False):
    from .replay import prepare_all

    return prepare_all(p["raw"], p["cache"], SMD_MACHINES, force=force)


def cmd_download(a, p):
    from .download import download

    print("download:", download(p["raw"]))
    return 0


def cmd_prepare(a, p):
    _feats(p, force=a.force)
    print(f"features cached in {p['cache']}")
    return 0


def cmd_evaluate(a, p):
    from .evaluate import run

    run(_feats(p), p["results"] / "smd.json", budget=a.budget)
    return 0


def cmd_nab(a, p):
    from .nab import run

    run(p["raw"], p["results"] / "nab.json")
    return 0


def cmd_check_labels(a, p):
    from .labels_check import run

    run(p["raw"], _feats(p), p["reports"] / "label_checks", p["results"] / "label_checks.json")
    return 0


def cmd_demo(a, p):
    from .demo import load_results, run

    res = load_results(p["results"] / "smd.json")
    return run(p["raw"], _feats(p), res, p["reports"], machine=a.machine)


def cmd_report(a, p):
    from .report import run

    run(p["results"], p["reports"])
    return 0


def cmd_replay(a, p):
    """Replay one system at a budget/scope on the headline split and print per-owner numbers."""
    from .evaluate import HEADLINE_SPLIT, tune_w_gap
    from .replay import resolve, run_system, tune_thresholds

    feats = _feats(p)
    t0, t1, t2 = HEADLINE_SPLIT
    w, g, _ = tune_w_gap(feats, a.budget, t0, t1, a.scope) if a.system.startswith("C") else (0, 0, None)
    sys_name = {"A": "A_baseline", "B": "B_residual", "C": "C_full", "C-no-grouping": "C_no_grouping"}[a.system]
    sw, sg, cap = resolve(sys_name, w, g)
    ths = tune_thresholds(feats, a.scope, sw, sg, a.budget, t0, t1)
    r = run_system(feats, a.scope, sw, sg, cap, a.budget, ths, t1, t2)
    print(f"system {sys_name} w={sw} gap={sg} hard_cap={cap} budget={a.budget}/{a.scope}/day  (score range {t1}-{t2})")
    print(f"{'owner':<14}{'pages/day':>10}{'max/day':>8}{'precision':>10}{'recall':>8}{'med delay':>10}{'V':>6}")
    rows = list(r["owners"].items()) + [("POOLED", r["pooled"])]
    for o, x in rows:
        def fmt(v, f="{:.2f}"):
            return f.format(v) if v is not None else "-"
        print(f"{o:<14}{fmt(x['pages_per_day']):>10}{x['max_pages_per_day']:>8}{fmt(x['precision']):>10}"
              f"{fmt(x['recall']):>8}{fmt(x['delay']['median'], '{:.0f}'):>10}{fmt(x['grouping']['v_measure']):>6}")
    return 0


def cmd_models(a, p):
    """Lightweight models: autoencoder (D) and LightGBM page re-ranker (E) vs C -> results/models.json,
    then ONNX export + static demo data (artifacts/, space/)."""
    from .autoencoder import prepare_ae
    from .export import run as export_run
    from .models_eval import run

    feats = _feats(p)
    zae = prepare_ae(p["raw"], p["cache"], SMD_MACHINES, force=getattr(a, "force", False))
    res, e_head = run(feats, zae, p["results"] / "models.json", budget=a.budget)
    out = export_run(Path(a.root), feats, e_head, res, p["raw"])
    return 0 if out["parity_ok"] else 3


def cmd_all(a, p):
    t = time.time()
    for name, fn in [("download", cmd_download), ("prepare", cmd_prepare), ("evaluate", cmd_evaluate),
                     ("nab", cmd_nab), ("check-labels", cmd_check_labels), ("demo", cmd_demo), ("models", cmd_models),
                     ("report", cmd_report)]:
        print(f"== {name}")
        rc = fn(a, p)
        if rc:
            print(f"step {name} failed with exit code {rc}", file=sys.stderr)
            return rc
    print(f"all done in {time.time() - t:.0f}s")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="anomaly-detector", description=__doc__)
    ap.add_argument("--root", default=".", help="project folder (holds data/, results/, reports/)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("download", help="fetch SMD + NAB subset into data/raw (idempotent)")
    sp = sub.add_parser("prepare", help="fit baselines + residual models, cache per-machine features")
    sp.add_argument("--force", action="store_true")
    se = sub.add_parser("evaluate", help="SMD evaluation -> results/smd.json")
    se.add_argument("--budget", type=int, default=5)
    sub.add_parser("nab", help="NAB secondary check -> results/nab.json")
    sub.add_parser("check-labels", help="label PNGs + doubtful-label list")
    sd = sub.add_parser("demo", help="inject an outage and check System C pages it")
    sd.add_argument("--machine", default="machine-1-1")
    sm = sub.add_parser("models", help="autoencoder + LightGBM re-ranker vs C, ONNX export -> results/models.json")
    sm.add_argument("--budget", type=int, default=5)
    sm.add_argument("--force", action="store_true", help="refit the autoencoders")
    sub.add_parser("report", help="build reports/REPORT.md from results/*.json")
    sr = sub.add_parser("replay", help="replay one system and print per-owner numbers")
    sr.add_argument("--budget", type=int, default=5)
    sr.add_argument("--scope", choices=["team", "machine", "fleet"], default="team")
    sr.add_argument("--system", choices=["A", "B", "C", "C-no-grouping"], default="C")
    sa = sub.add_parser("all", help="download, prepare, evaluate, nab, check-labels, demo, report")
    sa.add_argument("--budget", type=int, default=5)
    sa.add_argument("--machine", default="machine-1-1")
    sa.set_defaults(force=False)
    a = ap.parse_args(argv)
    p = _paths(a)
    return {"download": cmd_download, "prepare": cmd_prepare, "evaluate": cmd_evaluate, "nab": cmd_nab,
            "check-labels": cmd_check_labels, "demo": cmd_demo, "report": cmd_report, "replay": cmd_replay, "models": cmd_models,
            "all": cmd_all}[a.cmd](a, p)


if __name__ == "__main__":
    raise SystemExit(main())
