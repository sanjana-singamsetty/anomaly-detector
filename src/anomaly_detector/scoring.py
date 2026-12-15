"""Combined anomaly score (D12): S = w * z_IF + (1 - w) * mean(top-3 |z|)."""
from __future__ import annotations

import numpy as np

W_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)


def top_k_abs(z: np.ndarray, k: int = 3) -> np.ndarray:
    """Mean of the k largest |z| per row. Rows that are all-NaN give NaN."""
    a = np.abs(z)
    allnan = np.isnan(a).all(axis=1)
    a = np.nan_to_num(a, nan=0.0)
    k = min(k, a.shape[1])
    part = np.partition(a, a.shape[1] - k, axis=1)[:, -k:]
    out = part.mean(axis=1)
    out[allnan] = np.nan
    return out


def combine(top3: np.ndarray, z_if: np.ndarray | None, w: float) -> np.ndarray:
    if w == 0.0 or z_if is None:
        return top3.copy()
    if w == 1.0:
        return z_if.copy()
    return w * z_if + (1.0 - w) * top3
