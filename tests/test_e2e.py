"""End-to-end on synthetic machines: budget, cap, and detection all behave."""
import numpy as np

from anomaly_detector.data import Machine, segments
from anomaly_detector.evaluate import evaluate_split
from anomaly_detector.replay import build_features


def _machine(name, seed, n=6 * 1440, m=6):
    rnd = np.random.default_rng(seed)
    t = np.arange(2 * n)
    season = np.sin(((t // 60) % 24) / 24 * 2 * np.pi)[:, None]
    x = 0.3 + 0.1 * season + 0.02 * rnd.standard_normal((2 * n, m))
    labels = np.zeros(n, dtype=np.int8)
    for s in rnd.choice(np.arange(200, n - 200, 240), 12, replace=False):
        x[n + s:n + s + 20, :3] += 0.5
        labels[s:s + 20] = 1
    return Machine(name, x[:n], x[n:], labels, [])


def test_e2e_synthetic_team_replay():
    feats = [build_features(_machine(f"machine-1-{i}", i)) for i in range(1, 4)]
    assert all(len(f.segs) == 12 for f in feats)
    r = evaluate_split(feats, budget=5, t0=0.0, t1=0.4, t2=1.0)
    c = r["systems"]["C_full"]
    assert c["pooled"]["max_pages_per_day"] <= 5  # hard cap
    assert c["pooled"]["precision"] > 0.8  # obvious synthetic incidents are found
    assert c["pooled"]["delay"]["median"] <= 2
    assert c["pooled"]["grouping"]["v_measure"] > 0.8
