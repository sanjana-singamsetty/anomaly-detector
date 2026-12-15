"""Loading and cleaning for SMD and NAB.

SMD has no timestamps. We build a synthetic 1-minute clock per machine: train row 0
is minute 0 = 2026-01-05 00:00 (a Monday), and the test half follows directly (D7).
Minute m therefore has day-of-week (m // 1440) % 7 and hour (m // 60) % 24.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

CLOCK_START = pd.Timestamp("2026-01-05 00:00")  # Monday
SMD_MACHINES = (
    [f"machine-1-{i}" for i in range(1, 9)]
    + [f"machine-2-{i}" for i in range(1, 10)]
    + [f"machine-3-{i}" for i in range(1, 12)]
)


def team_of(machine: str) -> str:
    """On-call team = SMD machine group (D8)."""
    return "team-" + machine.split("-")[1]


@dataclass
class Machine:
    name: str
    train: np.ndarray  # (T_train, M) float
    test: np.ndarray  # (T_test, M) float
    labels: np.ndarray  # (T_test,) int 0/1
    interp: list = field(default_factory=list)  # [(start, end, [dims 0-indexed])] in test index

    @property
    def team(self) -> str:
        return team_of(self.name)

    @property
    def test_offset(self) -> int:
        """Absolute synthetic minute of test row 0."""
        return len(self.train)


def segments(labels: np.ndarray) -> list[tuple[int, int]]:
    """Contiguous runs of 1s as inclusive (start, end) index pairs."""
    lab = np.asarray(labels).astype(np.int8)
    d = np.diff(np.concatenate([[0], lab, [0]]))
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1) - 1
    return list(zip(starts.tolist(), ends.tolist()))


def parse_interpretation(text: str) -> list[tuple[int, int, list[int]]]:
    """Lines like '15849-16368:1,9,10' -> (15849, 16368, [0, 8, 9]). Dims are 1-indexed in the file."""
    out = []
    for line in text.strip().splitlines():
        if not line.strip():
            continue
        rng, dims = line.split(":")
        a, b = rng.split("-")
        out.append((int(a), int(b), [int(d) - 1 for d in dims.split(",") if d.strip()]))
    return out


def match_interpretation(segs, interp) -> dict[int, list[int]]:
    """Map segment index -> 0-indexed dims, matched by largest range overlap (not by order)."""
    out = {}
    for i, (s, e) in enumerate(segs):
        best, best_ov = None, 0
        for a, b, dims in interp:
            ov = min(e, b) - max(s, a) + 1
            if ov > best_ov:
                best, best_ov = dims, ov
        if best is not None:
            out[i] = best
    return out


def load_smd_machine(root: Path, name: str) -> Machine:
    root = Path(root) / "smd"
    train = pd.read_csv(root / "train" / f"{name}.txt", header=None).to_numpy(dtype=np.float64)
    test = pd.read_csv(root / "test" / f"{name}.txt", header=None).to_numpy(dtype=np.float64)
    labels = np.loadtxt(root / "test_label" / f"{name}.txt", dtype=np.int8)
    interp = parse_interpretation((root / "interpretation_label" / f"{name}.txt").read_text())
    if len(labels) != len(test):
        raise ValueError(f"{name}: label length {len(labels)} != test length {len(test)}")
    return Machine(name, train, test, labels, interp)


# ---------------------------------------------------------------- NAB

NAB_FILES = None  # resolved from the manifest at runtime


def clean_series(df: pd.DataFrame, freq: str = "5min", max_ffill: int = 3) -> tuple[pd.Series, dict]:
    """Sort, mean-collapse duplicates, snap to a fixed grid, ffill short gaps (D6).

    Returns the cleaned series (NaN where a long gap remains) and a repair report.
    """
    ts = pd.to_datetime(df["timestamp"])
    raw = pd.Series(df["value"].to_numpy(dtype=float), index=ts)
    backwards = int((np.diff(ts.to_numpy()).astype("timedelta64[s]").astype(np.int64) < 0).sum())
    s = raw.sort_index()
    n_dup = int(s.index.duplicated().sum())
    s = s.groupby(level=0).mean()
    snapped = s.index.floor(freq)
    n_offgrid = int((snapped != s.index).sum())
    s = s.groupby(snapped).mean()
    grid = pd.date_range(s.index[0], s.index[-1], freq=freq)
    s = s.reindex(grid)
    n_missing = int(s.isna().sum())
    s = s.ffill(limit=max_ffill)
    n_long_gap = int(s.isna().sum())
    report = dict(
        rows=len(df),
        backwards_steps=backwards,
        duplicates_collapsed=n_dup,
        off_grid=n_offgrid,
        missing_filled=n_missing - n_long_gap,
        missing_left_nan=n_long_gap,
        grid_points=len(s),
    )
    return s, report


def load_nab(root: Path, path: str):
    """Returns (clean series, repair report, windows as list of (start, end) Timestamps, label points)."""
    root = Path(root) / "nab"
    df = pd.read_csv(root / "data" / path)
    s, rep = clean_series(df)
    windows = json.loads((root / "labels" / "combined_windows.json").read_text())[path]
    points = json.loads((root / "labels" / "combined_labels.json").read_text())[path]
    windows = [(pd.Timestamp(a), pd.Timestamp(b)) for a, b in windows]
    points = [pd.Timestamp(p) for p in points]
    return s, rep, windows, points
