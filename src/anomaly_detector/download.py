"""Fetch SMD (all machines) and an infrastructure subset of NAB into data/raw/.

Idempotent: files already present with the expected size are skipped.
"""
from __future__ import annotations

import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from importlib import resources
from pathlib import Path

SMD_BASE = "https://raw.githubusercontent.com/NetManAIOps/OmniAnomaly/master/"
NAB_BASE = "https://raw.githubusercontent.com/numenta/NAB/master/"


def manifest() -> dict:
    return json.loads(resources.files("anomaly_detector").joinpath("manifest.json").read_text())


def _fetch(url: str, dest: Path, size: int | None) -> str:
    if dest.exists() and (size is None or dest.stat().st_size == size):
        return "skip"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    if size is not None and tmp.stat().st_size != size:
        tmp.unlink()
        raise RuntimeError(f"size mismatch for {url}")
    tmp.rename(dest)
    return "ok"


def download(root: Path, which: str = "all") -> dict:
    m = manifest()
    jobs = []
    if which in ("all", "smd"):
        for p, s in m["smd"].items():
            jobs.append((SMD_BASE + p, root / "smd" / p.split("ServerMachineDataset/", 1)[1], s))
    if which in ("all", "nab"):
        for p, s in m["nab"].items():
            jobs.append((NAB_BASE + p, root / "nab" / p, s))
    stats = {"ok": 0, "skip": 0}
    with ThreadPoolExecutor(8) as ex:
        for res in ex.map(lambda j: _fetch(*j), jobs):
            stats[res] += 1
    return stats
