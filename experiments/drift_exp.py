import numpy as np, pandas as pd
from pathlib import Path
from anomaly_detector import baseline as B
from anomaly_detector.data import SMD_MACHINES, load_smd_machine, segments
from anomaly_detector.replay import Features
from anomaly_detector.residual import fit_residual
from anomaly_detector.scoring import top_k_abs
from anomaly_detector.evaluate import tune_w_gap

def feat(name, hl, scale_hl):
    m = load_smd_machine(Path('data/raw'), name)
    x = np.vstack([m.train, m.test]); mins = np.arange(len(x)); ntr = len(m.train)
    b = B.fit_baseline(m.train, mins[:ntr])
    r = x - b.expected(mins)
    if hl:
        L = pd.DataFrame(r).ewm(halflife=hl, min_periods=1).mean().shift(1).fillna(0).to_numpy()
        r = r - L
    if scale_hl:
        S = pd.DataFrame(np.abs(r)).ewm(halflife=scale_hl, min_periods=1).mean().shift(1).bfill().to_numpy() * 1.25
        z = np.clip(r / np.maximum(S, b.scale[None, :] * 0.25 + 1e-3), -50, 50)
    else:
        rt = r[:ntr]; med = np.median(rt, 0); mad = 1.4826*np.median(np.abs(rt-med),0)
        sc = np.maximum(np.maximum(mad, 0.5*rt.std(0)), 0.01)
        z = np.clip(r / sc, -50, 50)
    rm = fit_residual(z[:ntr], n_estimators=100)
    ze = z[ntr:]
    return Features(name, 'team-' + name.split('-')[1], ntr, top_k_abs(ze), rm.score(ze), ze.astype(np.float32), m.labels, segments(m.labels), {})

for hl, shl in [(0, 0), (360, 0), (1440, 0), (4320, 0), (1440, 1440)]:
    fs = [feat(n, hl, shl) for n in SMD_MACHINES]
    w, g, grid = tune_w_gap(fs, 5, 0, 0.4)
    best = max(grid, key=lambda x: (x['detected'], -x['pages']))
    med = np.median([np.nanmedian(f.top3[:int(.4*f.n)]) for f in fs])
    print(f"level_hl={hl} scale_hl={shl}: w={w} g={g} tune detected={best['detected']} pages={best['pages']} prec={best['precision']:.3f} med top3={med:.2f}", flush=True)
