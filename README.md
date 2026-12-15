# anomaly-detector: infrastructure anomaly detection under a hard alert budget

Watches multivariate server metrics, groups alerts into incidents, and pages an on-call team at most
**B times per day** (default 5). The threshold comes from the budget, not from a fixed score.
Replayed on the Server Machine Dataset (SMD, 28 machines × 38 metrics, 1-minute) with an
infrastructure subset of NAB as a sanity check.

Pipeline per machine: seasonal (day-of-week × hour) median baseline → robust z per metric →
IsolationForest on the z-vector → score `S = w·z_IF + (1−w)·mean(top-3 |z|)` → alert points →
incidents (same machine, gaps ≤ G min) → pages (incident start) → hard daily cap per team →
metrics ranked by who moved first and how far.

## Quickstart

```bash
python3 -m venv --system-site-packages .venv && .venv/bin/pip install -e '.[dev]'
.venv/bin/anomaly-detector all        # download (~0.5 GB, skipped if present) → prepare → evaluate → nab → check-labels → demo → report  (~30 s after download)
.venv/bin/python -m pytest -q          # offline unit + synthetic end-to-end tests
.venv/bin/python -m pytest -q -m data  # checks on the downloaded data and generated results
```

Needs Python ≥ 3.10 with numpy, pandas, scikit-learn, scipy, matplotlib (no torch).

## CLI

| command | what it does |
|---|---|
| `download` | SMD + 21 NAB infrastructure series into `data/raw/` (size-checked, idempotent) |
| `prepare [--force]` | fit baseline + IsolationForest per machine, cache features in `results/cache/` |
| `evaluate [--budget 5]` | systems A/B/C/C-no-grouping, budget curve, scopes, 3 time folds → `results/smd.json` |
| `nab` | NAB secondary check → `results/nab.json` |
| `check-labels` | flags doubtful SMD label segments, PNGs in `reports/label_checks/` |
| `demo [--machine machine-1-1]` | injects an outage, replays System C with frozen thresholds; exit ≠ 0 if missed |
| `report` | `reports/REPORT.md` + figures, generated only from `results/*.json` |
| `replay --system {A,B,C,C-no-grouping} --scope {team,machine,fleet} --budget N` | per-owner table |

## Results (from `reports/REPORT.md`, score period, 5 pages/team/day)

| System | precision | recall | median delay | V-measure | max pages in a team-day |
|---|---|---|---|---|---|
| A. seasonal baseline, naive paging | 0.16 | 0.62 | 3 min | 0.75 | 141 (no cap) |
| B. IsolationForest residual, naive paging | 0.05 | 0.19 | 3.5 min | 0.43 | 108 (no cap) |
| A with the same hard cap (fairness check) | 0.32 | 0.28 | 4 min | 0.75 | 5 |
| **C. full system** | **0.31** | 0.29 | **4 min** | **0.98** | **5** |

Targets: precision ≥ 0.70 **not met** (0.31; spread over folds × teams 0.24–0.62; 0.66 at 1 page/team/day),
median delay ≤ 5 min met, grouping V-measure ≥ 0.80 met, hard budget never exceeded.
On this split most of C's precision gain over A comes from the hard cap itself (A with the cap is level
with C); grouping is what lifts V-measure. Over 3 time folds × 3 teams C leads A-with-cap
(precision 0.42 vs 0.35, recall 0.40 vs 0.33). Numbers in this table are copied from the generated report. Full tables,
fold spread, budget curve, NAB, label check, demo and limitations: [reports/REPORT.md](reports/REPORT.md).

Design and every judgment call: [SPEC.md](SPEC.md), [GRILL.md](GRILL.md), [NOTES.md](NOTES.md).
