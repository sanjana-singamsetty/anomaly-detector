import sys, numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from anomaly_detector import baseline as B
from anomaly_detector.data import SMD_MACHINES, load_smd_machine, segments, match_interpretation
from anomaly_detector.replay import Features
from anomaly_detector.residual import fit_residual
from anomaly_detector.scoring import top_k_abs
from anomaly_detector.evaluate import tune_w_gap

def feat(args):
    name, sf, af = args
    m = load_smd_machine(Path('data/raw'), name)
    trm = np.arange(len(m.train)); tem = m.test_offset + np.arange(len(m.test))
    b = B.fit_baseline(m.train, trm, abs_floor=af)
    r = m.train - b.expected(trm)
    b.scale = np.maximum(b.scale, sf * np.nanstd(r, axis=0))
    zt = b.z(m.train, trm); ze = b.z(m.test, tem)
    rm = fit_residual(zt, n_estimators=100)
    segs = segments(m.labels)
    return Features(name, 'team-' + name.split('-')[1], m.test_offset, top_k_abs(ze), rm.score(ze), ze.astype(np.float32), m.labels, segs, {})

for sf, af in [(0.05, 0.01), (0.25, 0.01), (0.5, 0.01), (0.05, 0.05), (0.25, 0.05), (1.0, 0.01)]:
    if True:
        fs = list(map(feat, [(n, sf, af) for n in SMD_MACHINES]))
    w, g, grid = tune_w_gap(fs, 5, 0, 0.4)
    best = max(grid, key=lambda x: x['detected'])
    med = np.median([np.nanmedian(f.top3[:int(.4*f.n)]) for f in fs])
    print(f"std_frac={sf} abs={af} tune: best w={w} g={g} detected={best['detected']} pages={best['pages']} prec={best['precision']:.3f} median top3(tune)={med:.2f}", flush=True)
