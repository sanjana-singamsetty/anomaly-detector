"""Per-machine features and the time-ordered replay of Systems A/B/C (D13, D15).

Replay semantics: each machine's train half is streamed first to fit the frozen
baseline and residual model; its test half is then streamed minute by minute on the
shared synthetic clock. Scores are causal (point t uses x_t and frozen parameters),
so computing them in one vectorised pass gives the same pages as a loop would.
Pages are counted per budget owner (team / machine / fleet) per calendar day.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .baseline import fit_baseline
from .budget import budget_threshold, union_days
from .data import Machine, load_smd_machine, match_interpretation, segments
from .grouping import apply_daily_cap, group_alerts
from .metrics import delay_stats, grouping_quality, hit_rate_at_p, match_pages
from .ranking import rank_metrics
from .residual import fit_residual
from .scoring import combine, top_k_abs

SYSTEMS = {
    # name: (w or "tuned", gap or "tuned", hard cap?)
    "A_baseline": (0.0, 0, False),
    "B_residual": (1.0, 0, False),
    "C_full": ("tuned", "tuned", True),
    "C_no_grouping": ("tuned", 0, True),
    "A_with_cap": (0.0, 0, True),  # fairness check: baseline score under the same hard cap
}


@dataclass
class Features:
    name: str
    team: str
    offset: int  # absolute minute of test row 0
    top3: np.ndarray  # (n,)
    zif: np.ndarray  # (n,)
    z: np.ndarray  # (n, M) float32
    labels: np.ndarray
    segs: list = field(default_factory=list)
    interp: dict = field(default_factory=dict)  # segment index -> dims

    @property
    def n(self) -> int:
        return len(self.top3)


def build_features(m: Machine, seed: int = 0) -> Features:
    tr_min = np.arange(len(m.train))
    te_min = m.test_offset + np.arange(len(m.test))
    base = fit_baseline(m.train, tr_min)
    z_tr = base.z(m.train, tr_min)
    z_te = base.z(m.test, te_min)
    rm = fit_residual(z_tr, seed=seed)
    segs = segments(m.labels)
    return Features(
        m.name, m.team, m.test_offset, top_k_abs(z_te), rm.score(z_te), z_te.astype(np.float32),
        m.labels, segs, match_interpretation(segs, m.interp),
    )


def save_features(f: Features, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    interp_keys = np.array(sorted(f.interp), dtype=np.int64)
    interp_flat = [",".join(map(str, f.interp[k])) for k in interp_keys]
    np.savez_compressed(
        path, name=f.name, team=f.team, offset=f.offset, top3=f.top3, zif=f.zif, z=f.z,
        labels=f.labels, interp_keys=interp_keys, interp_vals=np.array(interp_flat, dtype=object),
    )


def load_features(path: Path) -> Features:
    d = np.load(path, allow_pickle=True)
    labels = d["labels"]
    segs = segments(labels)
    interp = {int(k): [int(x) for x in v.split(",") if x] for k, v in zip(d["interp_keys"], d["interp_vals"])}
    return Features(str(d["name"]), str(d["team"]), int(d["offset"]), d["top3"], d["zif"], d["z"], labels, segs, interp)


def prepare_all(raw: Path, cache: Path, machines, force: bool = False, log=print) -> list[Features]:
    out = []
    for name in machines:
        p = cache / f"{name}.npz"
        if p.exists() and not force:
            out.append(load_features(p))
            continue
        f = build_features(load_smd_machine(raw, name))
        save_features(f, p)
        log(f"prepared {name}: test={f.n} segments={len(f.segs)}")
        out.append(f)
    return out


# ------------------------------------------------------------------ owners


def owner_of(f: Features, scope: str) -> str:
    return {"team": f.team, "machine": f.name, "fleet": "fleet"}[scope]


def owners(feats: list[Features], scope: str) -> dict[str, list[Features]]:
    g: dict[str, list[Features]] = {}
    for f in feats:
        g.setdefault(owner_of(f, scope), []).append(f)
    return g


def rng(f: Features, lo: float, hi: float) -> tuple[int, int]:
    return int(round(lo * f.n)), int(round(hi * f.n))


# ------------------------------------------------------------------ thresholds


def tune_thresholds(feats, scope, w, gap, budget, lo, hi) -> dict[str, float]:
    """Per-owner budget thresholds from the tuning range [lo, hi) only."""
    ths = {}
    for o, fs in owners(feats, scope).items():
        scores, iv = [], []
        for f in fs:
            a, b = rng(f, lo, hi)
            scores.append(combine(f.top3, f.zif, w)[a:b])
            iv.append((f.offset + a, f.offset + b))
        ths[o] = budget_threshold(scores, union_days(iv), budget, gap)
    return ths


# ------------------------------------------------------------------ run one system


def run_system(feats, scope, w, gap, cap, budget, ths, lo, hi, rank=False) -> dict:
    """Replay test halves up to `hi`; evaluate pages and segments that start in [lo, hi).

    Pages from before `lo` still spend the daily cap (they happened), but are not scored.
    """
    per_owner = {}
    for o, fs in owners(feats, scope).items():
        recs = []  # (abs_time, machine idx, start, end)
        ids_by_m = []
        for mi, f in enumerate(fs):
            _, b = rng(f, lo, hi)
            s = combine(f.top3, f.zif, w)[:b]
            alert = np.nan_to_num(s, nan=-np.inf) >= ths[o]
            st, en, ids = group_alerts(alert, gap)
            ids_by_m.append(ids)
            for x, y in zip(st, en):
                recs.append((f.offset + int(x), mi, int(x), int(y)))
        times = np.array([r[0] for r in recs], dtype=np.int64)
        paged = apply_daily_cap(times, budget if cap else None)
        res = dict(pages=0, tp=0, suppressed=0, segments=0, detected=0, delays=[], vm_true=[], vm_pred=[],
                   hit100=[], hit150=[], max_pages_per_day=0, days=0.0, examples=[])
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
            segs_in = [(i, s_) for i, s_ in enumerate(f.segs) if a <= s_[0] < b]
            seg_list = [s_ for _, s_ in segs_in]
            tp, det = match_pages(page_t, seg_list)
            res["pages"] += len(page_t)
            res["tp"] += int(tp.sum())
            res["segments"] += len(seg_list)
            res["detected"] += len(det)
            for k, t in det.items():
                res["delays"].append(t - seg_list[k][0])
            # grouping quality over alert points inside labeled segments (score range)
            ids = ids_by_m[mi]
            for j, (s0, e0) in enumerate(seg_list):
                pts = ids[s0:min(e0 + 1, b)]
                pts = pts[pts >= 0]
                res["vm_true"].extend([f"{f.name}:{j}"] * len(pts))
                res["vm_pred"].extend([f"{f.name}:{p}" for p in pts])
            if rank:
                for k, t in det.items():
                    gi = segs_in[k][0]
                    if gi in f.interp:
                        order = rank_metrics(f.z, int(seg_list[k][0]), int(t))
                        truth = f.interp[gi]
                        res["hit100"].append(hit_rate_at_p(order, truth, 1.0))
                        res["hit150"].append(hit_rate_at_p(order, truth, 1.5))
        res["days"] = union_days(iv)
        res["max_pages_per_day"] = max(day_counts.values(), default=0)
        per_owner[o] = res
    return summarize(per_owner)


def _ratio(a, b):
    return float(a / b) if b else None


def summarize(per_owner: dict) -> dict:
    def one(r):
        gq = grouping_quality(r["vm_true"], r["vm_pred"])
        out = dict(
            pages=r["pages"], tp=r["tp"], fp=r["pages"] - r["tp"], suppressed=r["suppressed"],
            precision=_ratio(r["tp"], r["pages"]), segments=r["segments"], detected=r["detected"],
            recall=_ratio(r["detected"], r["segments"]), delay=delay_stats(r["delays"]),
            grouping=gq, days=round(r["days"], 3), pages_per_day=_ratio(r["pages"], r["days"]),
            max_pages_per_day=r["max_pages_per_day"],
        )
        if r["hit100"]:
            out["hitrate@100"] = float(np.mean(r["hit100"]))
            out["hitrate@150"] = float(np.mean(r["hit150"]))
            out["hitrate_n"] = len(r["hit100"])
        return out

    pooled = {k: [] for k in ("delays", "vm_true", "vm_pred", "hit100", "hit150")}
    tot = dict(pages=0, tp=0, suppressed=0, segments=0, detected=0, max_pages_per_day=0, days=0.0)
    for r in per_owner.values():
        for k in pooled:
            pooled[k].extend(r[k])
        for k in ("pages", "tp", "suppressed", "segments", "detected", "days"):
            tot[k] += r[k]
        tot["max_pages_per_day"] = max(tot["max_pages_per_day"], r["max_pages_per_day"])
    tot.update(pooled)
    return {"pooled": one(tot), "owners": {o: one(r) for o, r in per_owner.items()}}


def resolve(system: str, tuned_w: float, tuned_gap: int):
    w, g, cap = SYSTEMS[system]
    return (tuned_w if w == "tuned" else w), (tuned_gap if g == "tuned" else g), cap
