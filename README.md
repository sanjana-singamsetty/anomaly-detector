# anomaly-detector: infrastructure anomaly detection under a hard alert budget

Watches multivariate server metrics, groups alerts into incidents, and pages an on-call team at most
**B times per day** (default 5). The threshold comes from the budget, not from a fixed score.
Replayed on the Server Machine Dataset (SMD, 28 machines × 38 metrics, 1-minute) with an
infrastructure subset of NAB as a sanity check.

Pipeline per machine: seasonal (day-of-week × hour) median baseline → robust z per metric →
IsolationForest on the z-vector → score `S = w·z_IF + (1−w)·mean(top-3 |z|)` → alert points →
incidents (same machine, gaps ≤ G min) → pages (incident start) → hard daily cap per team →
metrics ranked by who moved first and how far.

**Lightweight models (v0.2).** Two small models are compared against that system at the same budget:
a per-machine dense autoencoder (≈1.5k weights, System D) and a LightGBM page re-ranker (150 trees,
7 leaves, System E) that decides which candidate incidents deserve a page. Both export to ONNX
(71 KB and 7 KB) and the re-ranker runs in the browser in a static Hugging Face Space (`space/`).

## Installation and run guide

### Requirements

- Python 3.10 or newer (verified on 3.12, macOS arm64). No GPU, no torch. LightGBM and ONNX Runtime are CPU wheels.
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
.venv/bin/python -m pytest -q          # offline unit + synthetic end-to-end tests: expect "15 passed"
```

### 2. Run the whole pipeline

```bash
.venv/bin/anomaly-detector all
```

This runs download (~0.5 GB, skipped if `data/raw/` is already there) → prepare → evaluate → nab →
check-labels → demo → models → report. About 1 minute once the data is downloaded. Then:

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
.venv/bin/anomaly-detector models                                  # autoencoder + LightGBM re-ranker vs C, ONNX export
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
| `models [--budget 5] [--force]` | Systems D (autoencoder) and E (LightGBM re-ranker) vs C on the headline split and 3 folds → `results/models.json`; ONNX export to `artifacts/` and `space/`, parity check (exit 3 if it fails) |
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

## Lightweight models (from `reports/REPORT.md`, same budget and split)

| System | pages | precision | recall | median delay | precision over 3 folds × 3 teams |
|---|---|---|---|---|---|
| C. full system (IsolationForest blend) | 203 | 0.31 | 0.29 | 4 min | 0.42 [0.24, 0.62] |
| D. tiny autoencoder instead of the IsolationForest | 190 | 0.34 | 0.30 | 4 min | 0.39 [0.18, 0.58] |
| E. LightGBM page re-ranker | 156 | 0.37 | 0.27 | 5 min | 0.38 [0.22, 0.54] |

E has the best precision on the headline split but not on average across folds, so it is a
modest, unstable gain, not a fix: the 0.70 target is still not met. Tuning for D chose w = 0 on the
headline split (the autoencoder score was not rewarded in the tune range). All of E's settings come
from the tune range (fit on its first 60%, threshold on the last 40%, hold and candidate budget by
a nested split). ONNX Runtime matches Python to 1e-7.

## Release: Kaggle notebook, Hugging Face model, dataset and Space

```bash
.venv/bin/python release/make_notebook.py      # writes notebooks/kaggle.ipynb
.venv/bin/python release/publish_hf.py --dry-run
```

On Kaggle: File → Import notebook → `notebooks/kaggle.ipynb`, turn Internet on, add the secret
`HF_TOKEN`, Run All. It clones this repo, installs the lock file, reruns every step and publishes
`anomaly-detector-page-ranker` (model), `smd-page-candidates` (dataset) and `anomaly-detector-demo`
(static Space, free tier). To preview the Space locally: `cd space && python3 -m http.server`.

Design and every judgment call: [SPEC.md](SPEC.md), [GRILL.md](GRILL.md), [NOTES.md](NOTES.md).
