"""IsolationForest residual model on robust-z residual vectors (D11)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import IsolationForest


@dataclass
class ResidualModel:
    forest: IsolationForest
    center: float
    scale: float

    def score(self, z: np.ndarray) -> np.ndarray:
        """Robust z of the IF anomaly score (higher = more anomalous). NaN rows -> NaN."""
        out = np.full(len(z), np.nan)
        ok = ~np.isnan(z).any(axis=1)
        if ok.any():
            a = -self.forest.score_samples(z[ok])
            out[ok] = (a - self.center) / self.scale
        return out


def fit_residual(z_train: np.ndarray, seed: int = 0, n_estimators: int = 200) -> ResidualModel:
    zt = z_train[~np.isnan(z_train).any(axis=1)]
    f = IsolationForest(n_estimators=n_estimators, random_state=seed, n_jobs=-1).fit(zt)
    a = -f.score_samples(zt)
    c = float(np.median(a))
    s = float(1.4826 * np.median(np.abs(a - c)))
    return ResidualModel(f, c, max(s, 1e-6))
