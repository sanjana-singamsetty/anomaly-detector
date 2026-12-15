"""Injected-outage demo (D23).

Takes System C with the thresholds frozen by the headline evaluation, injects a
30-minute outage (4 metrics ramping to +k sigma over 10 min, then holding) at a quiet
minute in a score-period machine, replays the machine's whole team with the hard daily
cap, and checks that a page fires and an injected metric ranks in the top 5.

k is swept over SIGMAS. The spec's +8 sigma sits below the score level the 5/day budget
forces (normal SMD test traffic already produces many 8-sigma minutes), so the demo reports
the smallest magnitude that pages. Exit code is non-zero if no magnitude is caught.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .baseline import fit_baseline
from .data import load_smd_machine
from .grouping import apply_daily_cap, group_alerts
from .ranking import rank_metrics
from .replay import Features, rng
from .residual import fit_residual
from .scoring import combine, top_k_abs

INJ_LEN, RAMP, N_METRICS = 30, 10, 4
SIGMAS = (8.0, 16.0, 24.0, 32.0, 40.0, 48.0)


def _team_pages(feats: list[Features], w, gap, th, budget, upto_abs: int):
    recs = []
    for f in feats:
        s = combine(f.top3, f.zif, w)
        alert = np.nan_to_num(s, nan=-np.inf) >= th
        st, _, _ = group_alerts(alert, gap)
        for x in st:
            if f.offset + int(x) < upto_abs:
                recs.append((f.offset + int(x), f.name, int(x)))
    paged = apply_daily_cap(np.array([r[0] for r in recs], dtype=np.int64), budget)
    return [(r, p) for r, p in zip(recs, paged)]


def run(raw: Path, feats: list[Features], results: dict, out_dir: Path, machine: str = "machine-1-1", log=print) -> int:
    head = results["headline"]["systems"]["C_full"]["config"]
    w, gap, budget = head["w"], head["gap"], results["budget"]
    team_feats = [f for f in feats if f.team == next(f.team for f in feats if f.name == machine)]
    th = head["thresholds"][team_feats[0].team]
    f = next(f for f in team_feats if f.name == machine)
    m = load_smd_machine(raw, machine)
    tr_min = np.arange(len(m.train))
    te_min = m.test_offset + np.arange(len(m.test))
    base = fit_baseline(m.train, tr_min)
    z_tr = base.z(m.train, tr_min)
    rm = fit_residual(z_tr, seed=0)

    # inject into the 4 metrics with the largest train variability (not flat ones)
    dims = [int(d) for d in np.argsort(-np.nanstd(m.train, axis=0))[:N_METRICS]]
    s0 = combine(f.top3, f.zif, w)
    a, b = rng(f, results["split"]["score"][0], results["split"]["score"][1])
    t0 = None
    # quiet minute: no label and no alert in [t-60, t+90], and the team still has budget that day
    for t in range(a + 120, b - 200, 30):
        if f.labels[t - 60:t + 90].any() or (np.nan_to_num(s0[t - 60:t + 90], nan=-np.inf) >= th).any():
            continue
        day = (f.offset + t) // 1440
        before = [r for r, p in _team_pages(team_feats, w, gap, th, budget, f.offset + t) if p and r[0] // 1440 == day]
        if len(before) < budget:
            t0 = t
            break
    if t0 is None:
        log("no quiet minute found")
        return 2
    lines = [
        "anomaly-detector demo: injected outage replayed through System C (frozen thresholds)",
        f"machine={machine} team={f.team} w={w} gap={gap}min threshold={th:.3f} budget={budget}/team/day",
        f"injected metrics {dims} (0-indexed), ramp over {RAMP} min, held to {INJ_LEN} min",
        f"injected at test minute {t0} (synthetic clock day {(f.offset + t0) // 1440}, minute-of-day {(f.offset + t0) % 1440})",
        "",
    ]
    caught_at, plot_args = None, None
    for sigma in SIGMAS:
        x = m.test.copy()
        ramp = np.minimum(np.arange(INJ_LEN) + 1, RAMP) / RAMP * sigma
        for d in dims:
            x[t0:t0 + INJ_LEN, d] += ramp * base.scale[d]
        z_te = base.z(x, te_min)
        f2 = Features(f.name, f.team, f.offset, top_k_abs(z_te), rm.score(z_te), z_te.astype(np.float32),
                      f.labels, f.segs, f.interp)
        s2 = combine(f2.top3, f2.zif, w)
        team2 = [f2 if g.name == machine else g for g in team_feats]
        pages = _team_pages(team2, w, gap, th, budget, f.offset + t0 + INJ_LEN + 5)
        hit = [(r, p) for r, p in pages if r[1] == machine and t0 <= r[2] <= t0 + INJ_LEN + 5]
        peak = float(np.nanmax(s2[t0:t0 + INJ_LEN]))
        if hit:
            (_, _, t), paged = hit[0]
            top5 = rank_metrics(z_te, t0, t)[:5]
            in_top5 = sorted(set(dims) & set(top5))
            ok = bool(paged) and len(in_top5) >= 1
            lines.append(f"+{sigma:>4.0f} sigma: peak score {peak:6.2f} -> {'PAGED' if paged else 'SUPPRESSED by cap'} "
                         f"at minute {t}, delay {t - t0} min; top-5 metrics {top5}, injected in top-5: "
                         f"{len(in_top5)}/{N_METRICS} -> {'CAUGHT' if ok else 'MISSED'}")
        else:
            ok = False
            lines.append(f"+{sigma:>4.0f} sigma: peak score {peak:6.2f} < threshold {th:.2f} -> no page -> MISSED")
        if ok and caught_at is None:
            caught_at = sigma
            plot_args = (z_te, s2, hit[0][0][2])
    if plot_args is None:
        plot_args = (z_te, s2, None)
    lines.append("")
    lines.append(f"RESULT: {'CAUGHT at +%g sigma (smallest magnitude that pages at this budget)' % caught_at if caught_at else 'MISSED at every magnitude'}")
    caught = caught_at is not None
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "demo.txt").write_text("\n".join(lines) + "\n")
    for ln in lines:
        log(ln)
    _plot(out_dir / "figures" / "demo.png", plot_args[0], plot_args[1], th, dims, t0, plot_args[2])
    return 0 if caught else 1


def _plot(path: Path, z, s, th, dims, t0, page):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lo, hi = t0 - 120, t0 + 120
    t = np.arange(lo, hi) - t0
    fig, ax = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
    for d in dims:
        ax[0].plot(t, z[lo:hi, d], label=f"metric {d}")
    ax[0].set_ylabel("robust z")
    ax[0].legend(fontsize=8, loc="upper left")
    ax[1].plot(t, s[lo:hi], color="black", label="combined score S")
    ax[1].axhline(th, color="tab:red", ls="--", label="budget threshold")
    if page is not None:
        ax[1].axvline(page - t0, color="tab:green", label="page")
    ax[1].axvspan(0, INJ_LEN, color="orange", alpha=0.2, label="injected outage")
    ax[1].set_xlabel("minutes from injection start")
    ax[1].legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def load_results(path: Path) -> dict:
    return json.loads(Path(path).read_text())
