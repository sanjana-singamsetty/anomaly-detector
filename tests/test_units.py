import numpy as np
import pandas as pd

from anomaly_detector.baseline import fit_baseline
from anomaly_detector.budget import budget_threshold, count_incidents, union_days
from anomaly_detector.data import clean_series, match_interpretation, parse_interpretation, segments
from anomaly_detector.grouping import apply_daily_cap, group_alerts
from anomaly_detector.metrics import grouping_quality, hit_rate_at_p, match_pages
from anomaly_detector.ranking import rank_metrics
from anomaly_detector.scoring import combine, top_k_abs


def test_segments_inclusive():
    assert segments(np.array([0, 1, 1, 0, 0, 1])) == [(1, 2), (5, 5)]
    assert segments(np.zeros(4)) == []


def test_interpretation_is_one_indexed_and_matched_by_overlap():
    rows = parse_interpretation("10-20:1,38\n40-45:2\n")
    assert rows[0] == (10, 20, [0, 37])
    # segment order differs from row order and one segment has no row
    m = match_interpretation([(41, 44), (0, 3), (12, 18)], rows)
    assert m == {0: [1], 2: [0, 37]}


def test_clean_series_dups_backwards_gaps():
    ts = ["2020-01-01 00:00", "2020-01-01 00:05", "2020-01-01 00:05", "2020-01-01 00:15",
          "2020-01-01 00:10", "2020-01-01 01:00"]
    df = pd.DataFrame({"timestamp": ts, "value": [1, 2, 4, 5, 6, 7]})
    s, rep = clean_series(df, "5min", max_ffill=3)
    assert rep["duplicates_collapsed"] == 1 and rep["backwards_steps"] == 1
    assert s.loc["2020-01-01 00:05"] == 3.0  # mean of duplicates
    assert s.loc["2020-01-01 00:30"] == 5.0  # short gap ffilled from 00:15 (3 steps)
    assert np.isnan(s.loc["2020-01-01 00:35"])  # beyond 3 steps stays NaN
    assert rep["missing_left_nan"] == 5


def test_seasonal_baseline_and_scale_floor():
    minutes = np.arange(14 * 1440)
    hour = (minutes // 60) % 24
    rnd = np.random.default_rng(0)
    x = np.c_[np.sin(hour / 24 * 2 * np.pi) + 0.01 * rnd.standard_normal(len(minutes)), np.zeros(len(minutes))]
    b = fit_baseline(x, minutes)
    z = b.z(x, minutes)
    assert np.median(np.abs(z[:, 0])) < 1.5  # seasonal shape removed
    assert b.scale[1] >= 0.01  # flat metric gets the absolute floor, not ~0
    # causal: z at t does not depend on anything after t
    x2 = x.copy()
    x2[5000:] += 100
    assert np.allclose(b.z(x2, minutes)[:5000], z[:5000])


def test_top_k_and_combine():
    z = np.array([[1.0, -5.0, 2.0, 0.0], [np.nan] * 4])
    t = top_k_abs(z, 3)
    assert t[0] == (5 + 2 + 1) / 3 and np.isnan(t[1])
    assert combine(np.array([2.0]), np.array([4.0]), 0.25)[0] == 0.25 * 4 + 0.75 * 2


def test_group_alerts_gap():
    a = np.array([1, 1, 0, 0, 1, 0, 0, 0, 1], dtype=bool)
    st, en, ids = group_alerts(a, gap=0)
    assert st.tolist() == [0, 4, 8]
    st, en, ids = group_alerts(a, gap=2)
    assert st.tolist() == [0, 8] and en.tolist() == [4, 8]
    assert ids.tolist() == [0, 0, -1, -1, 0, -1, -1, -1, 1]


def test_daily_cap_is_hard_and_in_time_order():
    t = np.array([1440 + 50, 10, 20, 30, 1440 + 1, 40])
    paged = apply_daily_cap(t, 2)
    assert paged.tolist() == [True, True, True, False, True, False]
    assert apply_daily_cap(t, None).all()


def test_budget_threshold_handles_non_monotone_count():
    # random noise with a few spikes: at a very low threshold everything merges into one incident
    rnd = np.random.default_rng(1)
    s = rnd.standard_normal(10 * 1440)
    s[rnd.choice(len(s), 30, replace=False)] += 20
    th = budget_threshold([s], days=10, budget=3, gap=0)
    assert count_incidents([s], th, 0) <= 30
    assert th > 3  # not the degenerate "everything alerts" answer (min of the data)
    assert count_incidents([s], th - 0.5, 0) > 30  # and it is the lowest such threshold, roughly
    assert union_days([(0, 1440), (720, 2880), (5000, 5000 + 1440)]) == 3.0


def test_match_pages_repeat_is_fp_and_grace():
    segs = [(10, 20), (100, 100)]
    tp, det = match_pages([12, 15, 104, 200], segs, grace=5)
    assert tp.tolist() == [True, False, True, False]
    assert det == {0: 12, 1: 104}


def test_hit_rate_and_v_measure():
    assert hit_rate_at_p([3, 1, 2, 0], [1, 2], 1.0) == 0.5
    assert hit_rate_at_p([3, 1, 2, 0], [1, 2], 1.5) == 1.0  # top-3 for |GT|=2
    assert hit_rate_at_p([1, 2], [1, 2], 1.0) == 1.0
    g = grouping_quality(["a", "a", "b", "b"], [0, 0, 1, 1])
    assert abs(g["v_measure"] - 1.0) < 1e-9
    g = grouping_quality(["a", "a", "b", "b"], [0, 1, 2, 3])  # split into pages -> low completeness
    assert abs(g["homogeneity"] - 1.0) < 1e-9 and g["completeness"] < 0.6


def test_rank_metrics_earliest_then_peak():
    z = np.zeros((100, 4))
    z[50:, 2] = 10  # crosses first
    z[55:, 0] = 30  # crosses later but bigger
    z[50:, 3] = 4  # same time as 2, smaller peak
    assert rank_metrics(z, 50, 60)[:3] == [2, 3, 0]
