"""Label hand-check images and a doubtful-label list (D25). Flags only; never relabels."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .data import load_smd_machine

DOUBT_Q = 90  # percentile of the machine's own unlabeled test minutes


def run(raw: Path, feats, out_png: Path, out_json: Path, n_png: int = 8, seed: int = 0, log=print) -> dict:
    """A segment is 'doubtful' if its peak top-3 |z| score never exceeds the 90th percentile of the
    same machine's unlabeled test minutes, i.e. it looks no more unusual than an ordinary minute.
    (An absolute |z| >= 3 rule flagged nothing: SMD test halves drift, so every segment crosses 3.)"""
    rows = []
    for f in feats:
        ref = float(np.nanpercentile(f.top3[f.labels == 0], DOUBT_Q))
        for i, (s, e) in enumerate(f.segs):
            peak = float(np.nanmax(f.top3[s:e + 1])) if e >= s else 0.0
            dims = f.interp.get(i, [])
            peak_lab = float(np.nanmax(np.abs(f.z[s:e + 1][:, dims]))) if dims else None
            rows.append({"machine": f.name, "segment": i, "start": s, "end": e, "len": e - s + 1,
                         "peak_top3": peak, "normal_p90_top3": ref, "peak_abs_z_labeled_dims": peak_lab,
                         "doubtful": peak <= ref})
    doubtful = [r for r in rows if r["doubtful"]]
    res = {"rule": f"doubtful if peak top-3 |z| inside the segment <= p{DOUBT_Q} of the machine's unlabeled minutes",
           "n_segments": len(rows), "n_doubtful": len(doubtful), "doubtful": doubtful, "segments": rows}
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res, indent=1))
    # PNGs: a seeded sample, half doubtful (if any) and half ordinary
    rnd = np.random.default_rng(seed)
    pick = []
    if doubtful:
        pick += [doubtful[i] for i in rnd.choice(len(doubtful), min(n_png // 2, len(doubtful)), replace=False)]
    others = [r for r in rows if not r["doubtful"]]
    pick += [others[i] for i in rnd.choice(len(others), n_png - len(pick), replace=False)]
    _pngs(raw, feats, pick, out_png)
    log(f"label check: {len(doubtful)}/{len(rows)} segments doubtful; {len(pick)} PNGs in {out_png}")
    return res


def _pngs(raw, feats, picks, out_dir: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    cache = {}
    for r in picks:
        f = next(x for x in feats if x.name == r["machine"])
        if f.name not in cache:
            cache[f.name] = load_smd_machine(raw, f.name)
        m = cache[f.name]
        s, e = r["start"], r["end"]
        lo, hi = max(0, s - 180), min(len(m.test), e + 180)
        dims = f.interp.get(r["segment"], [])[:6] or list(np.argsort(-np.abs(f.z[s:e + 1]).max(axis=0))[:6])
        fig, ax = plt.subplots(figsize=(9, 3.5))
        for d in dims:
            ax.plot(np.arange(lo, hi), m.test[lo:hi, d], lw=0.8, label=f"dim {d}")
        ax.axvspan(s, e, color="red", alpha=0.15, label="labeled segment")
        ax.set_title(f"{f.name} seg {r['segment']} len={r['len']}m peak top3={r['peak_top3']:.1f} vs normal p90={r['normal_p90_top3']:.1f}"
                     + (" DOUBTFUL" if r["doubtful"] else ""))
        ax.set_xlabel("test minute")
        ax.legend(fontsize=7, ncol=4, loc="upper left")
        fig.tight_layout()
        fig.savefig(out_dir / f"{f.name}_seg{r['segment']}.png", dpi=90)
        plt.close(fig)
