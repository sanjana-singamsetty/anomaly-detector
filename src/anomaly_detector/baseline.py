"""Seasonal baseline (day-of-week x hour) and robust z-scores (D10).

All parameters are fitted on the train part only; scoring a point uses only that
point and the frozen parameters, so batch scoring equals streaming scoring.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

Z_CLIP = 50.0
MIN_BIN = 30


def season_keys(minutes: np.ndarray, step_min: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """(hour-of-week key 0..167, hour-of-day key 0..23) for absolute minutes."""
    m = np.asarray(minutes) * 1  # copy
    hour = (m // 60) % 24
    dow = (m // 1440) % 7
    return (dow * 24 + hour).astype(int), hour.astype(int)


@dataclass
class SeasonalBaseline:
    how: np.ndarray  # (168, M) medians per hour-of-week (NaN when bin too small)
    hod: np.ndarray  # (24, M) medians per hour-of-day
    glob: np.ndarray  # (M,) global median
    scale: np.ndarray  # (M,) robust scale of train residuals

    def expected(self, minutes: np.ndarray) -> np.ndarray:
        k_how, k_hod = season_keys(minutes)
        e = self.how[k_how]
        fb = self.hod[k_hod]
        e = np.where(np.isnan(e), fb, e)
        return np.where(np.isnan(e), self.glob[None, :], e)

    def z(self, x: np.ndarray, minutes: np.ndarray, clip: float | None = Z_CLIP) -> np.ndarray:
        """Robust z, clipped to +/-clip. NaN input stays NaN (missing never alerts)."""
        r = (x - self.expected(minutes)) / self.scale[None, :]
        return r if clip is None else np.clip(r, -clip, clip)


def _grouped_median(x: np.ndarray, keys: np.ndarray, n_keys: int) -> tuple[np.ndarray, np.ndarray]:
    df = pd.DataFrame(x)
    g = df.groupby(keys)
    med = g.median().reindex(range(n_keys)).to_numpy()
    cnt = g.count().reindex(range(n_keys)).fillna(0).to_numpy()
    return med, cnt


def fit_baseline(x: np.ndarray, minutes: np.ndarray, abs_floor: float = 1e-2, std_frac: float = 0.5) -> SeasonalBaseline:
    """Fit per-metric medians by hour-of-week, falling back to hour-of-day when n < MIN_BIN.

    scale = 1.4826 * MAD(train residuals), floored at max(std_frac * residual std, abs_floor).
    abs_floor = 0.01 because SMD metrics are min-max normalised to ~[0, 1]: a metric that is
    flat in train would otherwise get scale ~0 and a z of 50 on any tiny wiggle.
    std_frac = 0.5 (spec said 0.05) was chosen on the SMD tune range only: many SMD metrics are
    spiky/quantised so MAD << std, and the tighter scale floods the score with noise (NOTES.md).
    """
    x = np.asarray(x, dtype=float)
    k_how, k_hod = season_keys(minutes)
    how, how_n = _grouped_median(x, k_how, 168)
    how[how_n < MIN_BIN] = np.nan
    hod, hod_n = _grouped_median(x, k_hod, 24)
    hod[hod_n < MIN_BIN] = np.nan
    glob = np.nanmedian(x, axis=0)
    base = SeasonalBaseline(how, hod, glob, np.ones(x.shape[1]))
    r = x - base.expected(minutes)
    med = np.nanmedian(r, axis=0)
    mad = 1.4826 * np.nanmedian(np.abs(r - med), axis=0)
    floor = np.maximum(std_frac * np.nanstd(r, axis=0), abs_floor)
    base.scale = np.maximum(np.nan_to_num(mad), floor)
    return base
