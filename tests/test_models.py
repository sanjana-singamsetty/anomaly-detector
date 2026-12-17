"""Lightweight models: autoencoder, LightGBM re-ranker (causality, time discipline, budget)."""
import dataclasses

import numpy as np
import pytest

from anomaly_detector.autoencoder import fit_ae
from anomaly_detector.replay import build_features
from anomaly_detector.rerank import FEATURES, candidates_for, evaluate_rerank

from test_e2e import _machine

pytest.importorskip("lightgbm")


def test_autoencoder_scores_anomalies_higher():
    rnd = np.random.default_rng(0)
    base = rnd.standard_normal((4000, 1))
    z = np.hstack([base + 0.1 * rnd.standard_normal((4000, 1)) for _ in range(8)])  # correlated metrics
    ae = fit_ae(z)
    normal = ae.score(z[:200])
    broken = z[:200].copy()
    broken[:, :4] *= -1  # break the correlation without making values large
    assert np.median(ae.score(broken)) > np.median(normal) + 3


def test_candidate_features_are_causal():
    f = build_features(_machine("machine-1-1", 1))
    zae = np.zeros(f.n)
    c1 = candidates_for(f, zae, 0.5, 15, th=4.0, hold=3)
    assert c1.X.shape[1] == len(FEATURES) and len(c1.start) > 0
    # change everything after the first decision time: the first candidate's features must not move
    t = int(c1.t_d[0])
    g = dataclasses.replace(f, top3=f.top3.copy(), zif=f.zif.copy(), z=f.z.copy())
    g.top3[t + 1:] += 100
    g.zif[t + 1:] += 100
    g.z[t + 1:] += 100
    c2 = candidates_for(g, zae, 0.5, 15, th=4.0, hold=3)
    np.testing.assert_allclose(c1.X[0], c2.X[0])
    assert c1.t_d[0] - c1.start[0] <= 3


def test_rerank_holds_cap_and_uses_tune_range_only():
    feats = [build_features(_machine(f"machine-1-{i}", i)) for i in range(1, 4)]
    zae = {f.name: np.zeros(f.n) for f in feats}
    r = evaluate_rerank(feats, zae, 0.5, 15, budget=5, t0=0.0, t1=0.4, t2=1.0, hold=3, cand_mult=4)
    res = r["result"]
    assert res["pooled"]["max_pages_per_day"] <= 5
    cfg = res["config"]
    assert cfg["fit_range"][1] <= cfg["calib_range"][0] <= cfg["calib_range"][1] <= cfg["score_range"][0]
    assert res["pooled"]["precision"] is not None
