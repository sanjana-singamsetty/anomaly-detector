"""Checks against the real downloaded data and results (run with: pytest -m data)."""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.data


def test_smd_loads_and_labels_align():
    from anomaly_detector.data import SMD_MACHINES, load_smd_machine

    if not (ROOT / "data/raw/smd").exists():
        pytest.skip("SMD not downloaded")
    total = 0
    for name in SMD_MACHINES:
        m = load_smd_machine(ROOT / "data/raw", name)
        assert m.train.shape[1] == m.test.shape[1] == 38
        assert all(0 <= d < 38 for _, _, dims in m.interp for d in dims)
        from anomaly_detector.data import segments

        total += len(segments(m.labels))
    assert total == 327


def test_results_respect_budget_and_split():
    p = ROOT / "results/smd.json"
    if not p.exists():
        pytest.skip("run `anomaly-detector evaluate` first")
    r = json.loads(p.read_text())
    assert r["checks"]["hard_cap_holds_C"]
    for o in r["headline"]["systems"]["C_full"]["owners"].values():
        assert o["max_pages_per_day"] <= r["budget"]
    t = r["headline"]["tuned"]
    assert t["tune_range"][1] <= t["score_range"][0]


def test_report_numbers_come_from_results():
    rep = ROOT / "reports/REPORT.md"
    if not rep.exists():
        pytest.skip("no report")
    r = json.loads((ROOT / "results/smd.json").read_text())
    c = r["headline"]["systems"]["C_full"]["pooled"]
    assert f"{c['precision']:.2f}" in rep.read_text()
    assert f"{c['grouping']['v_measure']:.2f}" in rep.read_text()
