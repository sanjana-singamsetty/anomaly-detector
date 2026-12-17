"""Tiny dense autoencoder on robust-z vectors (System D's residual model).

A per-machine MLP 38 -> 16 -> 6 -> 16 -> 38 (about 1.5k weights) is fitted on the train
half only, on z-vectors clipped to +/-Z_IN_CLIP and divided by Z_IN_CLIP. The anomaly score
is the mean squared reconstruction error, turned into a robust z against the train errors,
the same way the IsolationForest score is. Scoring a point uses only that point and frozen
weights, so it is causal and exportable to ONNX (see export.py).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor

from .baseline import fit_baseline
from .data import load_smd_machine

Z_IN_CLIP = 10.0
HIDDEN = (16, 6, 16)
MAX_TRAIN_ROWS = 20000


def ae_input(z: np.ndarray) -> np.ndarray:
    return np.clip(np.nan_to_num(z, nan=0.0), -Z_IN_CLIP, Z_IN_CLIP) / Z_IN_CLIP


@dataclass
class AEModel:
    mlp: MLPRegressor
    center: float
    scale: float

    def raw_error(self, z: np.ndarray) -> np.ndarray:
        x = ae_input(z)
        return ((self.mlp.predict(x) - x) ** 2).mean(axis=1)

    def score(self, z: np.ndarray) -> np.ndarray:
        """Robust z of the reconstruction error. All-NaN rows -> NaN."""
        out = (self.raw_error(z) - self.center) / self.scale
        out[np.isnan(z).all(axis=1)] = np.nan
        return out


def fit_ae(z_train: np.ndarray, seed: int = 0) -> AEModel:
    zt = z_train[~np.isnan(z_train).any(axis=1)]
    rnd = np.random.default_rng(seed)
    if len(zt) > MAX_TRAIN_ROWS:
        zt = zt[rnd.choice(len(zt), MAX_TRAIN_ROWS, replace=False)]
    x = ae_input(zt)
    mlp = MLPRegressor(hidden_layer_sizes=HIDDEN, activation="relu", alpha=1e-4, batch_size=256,
                       learning_rate_init=2e-3, max_iter=40, early_stopping=True, validation_fraction=0.1,
                       n_iter_no_change=5, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        mlp.fit(x, x)
    m = AEModel(mlp, 0.0, 1.0)
    e = m.raw_error(zt)
    c = float(np.median(e))
    s = float(1.4826 * np.median(np.abs(e - c)))
    m.center, m.scale = c, max(s, 1e-9)
    return m


def ae_scores_for_machine(raw: Path, name: str, seed: int = 0) -> tuple[np.ndarray, AEModel]:
    """Refit the frozen baseline on the train half (same as replay.build_features), fit the AE on
    train z, score the test half. Returns (z_AE over the test half, fitted model)."""
    m = load_smd_machine(raw, name)
    tr_min = np.arange(len(m.train))
    te_min = m.test_offset + np.arange(len(m.test))
    base = fit_baseline(m.train, tr_min)
    ae = fit_ae(base.z(m.train, tr_min), seed=seed)
    return ae.score(base.z(m.test, te_min)), ae


def prepare_ae(raw: Path, cache: Path, machines, force: bool = False, log=print) -> dict[str, np.ndarray]:
    out = {}
    for name in machines:
        p = cache / "ae" / f"{name}.npz"
        if p.exists() and not force:
            out[name] = np.load(p)["zae"]
            continue
        zae, _ = ae_scores_for_machine(raw, name)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p, zae=zae)
        log(f"autoencoder {name}: test={len(zae)}")
        out[name] = zae
    return out
