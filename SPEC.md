# SPEC: 04 · Anomaly detector with an alert budget

Source plan: `~/Downloads/tara projects/04-anomaly-detector/TODO.md` (read only). Every decision below is argued with evidence in `GRILL.md` (Q-numbers in brackets).

## Goal

Watch multivariate infrastructure metrics and flag incidents under a hard daily alert budget. The system is replayed on the Server Machine Dataset (primary) and an infrastructure subset of the Numenta Anomaly Benchmark (secondary). It reports the measured precision at a budget of 5 pages per day, the median detection delay, the incident grouping quality, and a three-way comparison of baseline, residual model and full system.

These are targets, not promises [Q5]: precision ≥ 0.70 at 5 pages/day, median delay ≤ 5 min, and grouping ≥ 0.80. The report prints the measured values next to the targets, pass or fail.

## Decisions and reasons

| # | Decision | Reason |
|---|---|---|
| D1 | Build in this folder and leave `Downloads/tara projects/` untouched [Q1] | The run rules forbid edits outside the folder, and the source folder only holds TODO.md |
| D2 | Python 3.12, numpy/pandas/sklearn/scipy/matplotlib, pytest, no torch [Q3] | Already installed. Torch is absent. Isolation forest is a TODO option |
| D3 | SMD is primary, NAB is a secondary sanity check [Q4] | The goal is multivariate. SMD is 38 metrics at 1-minute sampling, so a 5-minute delay is measurable |
| D4 | Package `anomaly_detector` (src layout), `.venv` with `--system-site-packages`, editable install, console script `anomaly-detector` [Q7] | Fast and repeatable, gives one CLI |
| D5 | Data downloaded to gitignored `data/raw/` from GitHub raw: SMD (all 28 machines, ~486 MB) and NAB subset (17 AWS + 4 realKnownCause) [Q8, Q9] | MIT-licensed, small enough for 8.9 GB free, infrastructure only |
| D6 | Cleaning: sort, mean-collapse duplicates, fixed grid, ffill ≤3 steps, longer gaps NaN, report counts [Q10] | NAB has real duplicates, gaps and a backwards clock step |
| D7 | SMD synthetic clock: train starts 2026-01-05 00:00 Mon at 1-min steps, test follows directly [Q11] | SMD has no timestamps, and the seasonal baseline needs only consistent phase |
| D8 | Budget owner = on-call team = SMD machine group (1-*, 2-*, 3-*), 5 pages/day/team. Also report budgets 1–10 and per-machine and fleet scopes [Q12] | 0.66 incidents/machine-day makes a per-machine budget cap precision near 0.13, while teams see ~6 incidents/day, close to the budget |
| D9 | Alert point → incident (same machine, gaps ≤ G min) → page (incident start). The budget counts pages [Q13, Q21] | On-call budgets count interruptions. Cross-machine grouping would rely on the fake alignment |
| D10 | Seasonal baseline = train median per (dow, hour), falling back to hour when n<30. Robust z with MAD floor and clip at 50 [Q14, Q36] | Matches the TODO. Many SMD metrics are constant, so MAD can be 0 |
| D11 | Residual model = IsolationForest (200 trees, seed 0) on robust-z residual vectors, its score robust-z'd vs train [Q15] | Matches the TODO, deterministic and fast |
| D12 | Score S = w·z_IF + (1−w)·mean(top-3 \|z\|), w ∈ {0, .25, .5, .75, 1} tuned on the tune period. All features causal [Q16] | Combines both signals, damps one flapping metric, and batch equals streaming |
| D13 | Systems: A baseline (w=0, naive paging), B residual (w=1, naive paging), C full (tuned w, grouping, cap), plus a C-no-grouping ablation [Q17] | The TODO asks for a 3-way comparison. The ablation isolates what grouping adds |
| D14 | Split per machine: train half = fit, test half first 40% = tune, last 60% = score. Spread from 3 expanding folds × 3 teams [Q18] | The TODO says never use random splits and to report the spread |
| D15 | "30-day replay" = stream the full 33–40-day timeline per machine in time order, evaluated on the labeled score part only [Q19] | SMD labels cover only 16.4–20 days per machine |
| D16 | Threshold = lowest score with tune-period pages ≤ B per team-day, frozen. Hard runtime cap of B per calendar day, overflow logged as `suppressed` [Q20] | "Threshold from the alert budget, not a fixed score", and the budget is hard |
| D17 | Precision on pages. TP = page within [seg start, seg end + 5 min] of a not-yet-paged segment. Repeat pages are FP. No point-adjust [Q22] | Strict, event-level, budget-honest |
| D18 | Delay = first TP page − segment start (min). Median and p75 reported next to recall [Q23] | Detected-only delay is biased low, so recall is shown beside it |
| D19 | Grouping quality = V-measure (plus homogeneity and completeness) of predicted incident id vs true segment id over in-segment alert points [Q24] | The TODO gives no definition. This is a standard bounded score |
| D20 | Metric ranking: earliest \|z\|≥3 then peak \|z\| in [start−30, page+30]. Evaluated with HitRate@100/150 vs `interpretation_label` (1-indexed, matched to segments by overlap) [Q25] | The TODO asks for "how early and how far", the label checks found 1-indexed dims, and 3 machines have row/segment mismatches |
| D21 | NAB: each series is its own service with budget 1/day, fit and calibrate on the first 40%, score the last 60%. Delay from window start and from label point. Systems A and C-univariate only [Q26] | Windows are centered ±~day on the label point, and 1–4 windows per series makes 5/day meaningless |
| D22 | Report generated entirely from `results/*.json`, including the filled resume bullet [Q27] | README: "Every number on a resume must come from an eval script" |
| D23 | Demo injects a 4-metric ramp-to-+8σ outage for 30 min at a quiet minute on a score-period machine, replays System C with frozen thresholds, and exits non-zero if missed [Q28] | The TODO asks for an injected outage caught. The demo doubles as a check |
| D24 | Offline pytest suite on synthetic fixtures, with data tests marked `data` [Q29] | Trustworthy eval code |
| D25 | `check-labels` renders label PNGs. The build run reviews a sample and only *flags* doubtful labels in NOTES.md [Q30] | TODO risk. Relabeling unattended would be tuning the benchmark |
| D26 | Seeds fixed. Full run target < ~10 min [Q31] | Reproducible |
| D27 | Local commits on branch `build`, never push. Data, venv and caches ignored. REPORT.md and figures committed [Q32] | Run rules |

## What will exist by morning

```
pyproject.toml                  package + console script, deps, pytest config
README.md                       what it is, quickstart, CLI, results summary linking REPORT.md
GRILL.md  SPEC.md  NOTES.md     this design work and the decision log
.gitignore                      data/, .venv/, results/cache, __pycache__
src/anomaly_detector/
  __main__.py, cli.py           argparse CLI: download | prepare | replay | evaluate | report | demo | check-labels | all
  download.py                   SMD + NAB subset fetch, size-checked, idempotent
  data.py                       loading, cleaning (D6), synthetic clocks (D7), segments, interpretation matching
  baseline.py                   seasonal baseline + robust z (D10)
  residual.py                   IsolationForest residual model (D11)
  scoring.py                    combined score (D12)
  budget.py                     budget threshold search + hard daily cap (D16)
  grouping.py                   alert points → incidents → pages (D9)
  metrics.py                    precision, recall, delay, V-measure, HitRate@P (D17–D20)
  ranking.py                    metric ranking for on-call (D20)
  replay.py                     time-ordered replay over teams/machines, systems A/B/C (D13, D15)
  evaluate.py                   splits, tuning grids, folds, budgets, scopes → results/*.json (D14)
  nab.py                        NAB secondary evaluation (D21)
  report.py                     REPORT.md + figures from results (D22)
  demo.py                       injected outage demo (D23)
  labels_check.py               label PNGs (D25)
tests/                          offline unit + e2e tests (D24)
reports/REPORT.md               generated evaluation report with measured numbers
reports/figures/*.png           precision-vs-budget, demo, examples
reports/demo.txt                demo transcript
reports/label_checks/*.png      label hand-check images
results/*.json                  raw eval outputs the report is built from
```

Mapping to the source TODO's Definition of done:

| TODO item | Delivered by |
|---|---|
| Replay over labeled windows from NAB and/or SMD | `replay.py`, `evaluate.py`, `nab.py` |
| Precision ≥ 0.70 at 5 alerts/day | measured, in REPORT.md headline table |
| Median detection delay ≤ 5 min | measured, in REPORT.md |
| Incident grouping quality ≥ 0.80 | measured (V-measure), in REPORT.md |
| Evaluation report comparing baseline, residual model, full system | `reports/REPORT.md` |
| CLI and demo | `anomaly-detector` CLI, `anomaly-detector demo` |

## Out of scope tonight

- **Video recording** of the demo. It needs the user. The runnable demo, transcript and PNG are delivered.
- **Blog post** on the alert-budget framing. It needs the user's voice. The report's framing section can seed it.
- **Updating `Downloads/tara projects/04-anomaly-detector/TODO.md`** checkboxes or status (outside the folder, D1).
- **Testing on real production logs** (TODO risk 3). There is no access, and it is stated as a limitation.
- **Autoencoder** residual model. Torch is not installed, and IF is the chosen option.
- **Cross-machine alert correlation.** SMD has no real shared clock.
- **Relabeling benchmark windows.** They are flagged only.
- **Running `add_tara_reminders.py`**, pushing, publishing, or any network action other than downloading the two public datasets and pip resolving already-installed dependencies.

## How to check it works (morning)

```bash
cd ~/sleepytoken/2026-12-15/build-the-project-in-users-sanjanasingam
source .venv/bin/activate
pytest -q                                   # offline suite: all pass
anomaly-detector all                        # download (skips if present) → prepare → evaluate → report → demo
echo $?                                     # 0, and the demo caught the injected outage
open reports/REPORT.md                      # headline table: A / B / C / C-no-grouping at 5 pages/team/day
anomaly-detector replay --budget 5 --scope team --system C   # prints per-team pages/day ≤ 5 and precision/delay
```

Acceptance checks the build must pass before calling itself done:

1. `pytest -q` passes, and `pytest -m data -q` passes once data is downloaded.
2. `anomaly-detector all` finishes with exit code 0 in about 10 minutes or less.
3. In `results/`, System C's pages per team per calendar day in the score period are never above 5 (the hard cap holds).
4. Headline numbers come only from the score period, and tuned parameters come only from the tune period (asserted in code).
5. Every number in `reports/REPORT.md` traces to a key in `results/*.json`.
6. The REPORT shows measured precision, delay and V-measure next to the targets, plus spread across folds and teams, without hiding failures.
7. `reports/demo.txt` shows the injected outage paged, its delay, and the injected metrics among the top-5 ranked.
