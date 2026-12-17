# anomaly-detector: infrastructure anomaly detection under a hard alert budget

Watches multivariate server metrics, groups alerts into incidents, and pages an on-call team at most
**B times per day** (default 5). The threshold comes from the budget, not from a fixed score.
Replayed on the Server Machine Dataset (SMD, 28 machines × 38 metrics, 1-minute) with an
infrastructure subset of NAB as a sanity check.

Pipeline per machine: seasonal (day-of-week × hour) median baseline → robust z per metric →
IsolationForest on the z-vector → score `S = w·z_IF + (1−w)·mean(top-3 |z|)` → alert points →
incidents (same machine, gaps ≤ G min) → pages (incident start) → hard daily cap per team →
metrics ranked by who moved first and how far.

## Installation and run guide

### Requirements

- Python 3.10 or newer (verified on 3.12, macOS arm64). No GPU, no torch.
- About 1 GB of disk: 0.5 GB for the datasets, plus the environment and results.
- Internet only for the first `download`; everything after that runs offline.

### 1. Install

From this folder:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.lock.txt   # exact versions the results were verified with
.venv/bin/pip install -e . --no-deps
```

Or, without the lock file: `.venv/bin/pip install -e '.[dev]'` (pyproject.toml keeps
pandas < 3 and numpy < 2; pandas 3 makes two tests fail with
`ValueError: assignment destination is read-only`).

Check the install:

```bash
.venv/bin/python -m pytest -q          # offline unit + synthetic end-to-end tests: expect "12 passed"
```

### 2. Run the whole pipeline

```bash
.venv/bin/anomaly-detector all
```

This runs download (~0.5 GB, skipped if `data/raw/` is already there) → prepare → evaluate → nab →
check-labels → demo → report. About 30 s once the data is downloaded. Then:

```bash
open reports/REPORT.md                 # macOS; on Linux: xdg-open reports/REPORT.md
.venv/bin/python -m pytest -q -m data  # checks on the downloaded data and generated results
```

### 3. Run single steps

```bash
.venv/bin/anomaly-detector download
.venv/bin/anomaly-detector prepare --force                         # refit after changing the model
.venv/bin/anomaly-detector evaluate --budget 3                     # try a tighter page budget
.venv/bin/anomaly-detector demo --machine machine-1-1              # injected outage; exit code ≠ 0 if missed
.venv/bin/anomaly-detector replay --system C --scope team --budget 5
.venv/bin/anomaly-detector report                                  # rebuild REPORT.md from results/*.json
```

### Troubleshooting

| Problem | Fix |
|---|---|
| `ValueError: assignment destination is read-only` | pandas 3 is installed: `.venv/bin/pip install -r requirements.lock.txt` |
| `anomaly-detector: command not found` | use `.venv/bin/anomaly-detector`, or `source .venv/bin/activate` first |
| `.venv` copied from another folder fails | venvs only work where they were made: `rm -rf .venv` and repeat step 1 |
| download fails or is cut off | run `.venv/bin/anomaly-detector download` again; files already complete are skipped, the rest are fetched again |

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
