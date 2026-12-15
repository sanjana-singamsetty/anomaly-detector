# DONE: anomaly detector with an alert budget

## What was made
A Python package + CLI (`anomaly-detector`) that watches 38-metric server telemetry, scores it with a
seasonal baseline + robust z + IsolationForest residual model, groups alerts into incidents, and pages
each on-call team at most 5 times per day with a threshold set from that budget. It is replayed on the
Server Machine Dataset (28 machines) with a NAB infrastructure subset as a sanity check, and produces a
generated evaluation report, an injected-outage demo, label hand-check images, and a test suite.

Built in this folder (not in `~/Downloads/tara projects/04-anomaly-detector`, per the run rules), on the
local git branch `build`. Nothing was pushed.

## Try it
```bash
cd ~/sleepytoken/2026-12-15/build-the-project-in-users-sanjanasingam
.venv/bin/anomaly-detector all && open reports/REPORT.md     # ~30 s (data already downloaded)
```
Also: `.venv/bin/python -m pytest -q` and `.venv/bin/anomaly-detector replay --system C`.

## Measured (score period, 5 pages/team/day, System C)
| target | goal | measured | |
|---|---|---|---|
| precision | ≥ 0.70 | 0.31 (folds × teams 0.24–0.62; 0.66 at 1 page/team/day) | FAIL |
| median detection delay | ≤ 5 min | 4 min (recall 0.29) | PASS |
| grouping quality (V-measure) | ≥ 0.80 | 0.98 | PASS |
| hard budget | ≤ 5/team/day | max 5 | PASS |

Honest caveat: on the headline split the baseline score with the same hard cap is level with C on
precision (0.32 vs 0.31); C's edge shows across folds (0.42 vs 0.35) and in grouping (0.98 vs 0.75).

## What was checked and how
- `.venv/bin/python -m pytest -q` → 12 passed (unit tests for cleaning, 1-indexed interpretation labels
  and overlap matching, baseline causality and scale floor, grouping, hard cap, non-monotone threshold
  search, TP/FP matching, HitRate, V-measure, ranking; a synthetic end-to-end replay).
- `.venv/bin/python -m pytest -q -m data` → 3 passed (all 28 SMD machines load with 327 segments and
  dims in range; results respect the cap and tune-before-score split; report numbers match results).
- Clean run `rm -rf results reports && anomaly-detector all` → exit 0 in 29 s; rerun gave identical
  numbers (seeded).
- Demo: injected outage caught at +40σ (8 min delay, 3/4 injected metrics in top-5); +8σ…+32σ are
  below the budget threshold and are reported as missed. Figures were viewed.

## What is left
- Precision target not met; ideas in NOTES.md "Open problems".
- Demo video, blog post, ticking TODO.md in ~/Downloads, testing on real production logs: need you.
- Files in `/tmp` from these runs (`nab_tree.json`, `smd_tree.json`, `grill_peek/`, `ad_all.log`) can be deleted by you.
- To move the project to `~/Downloads/tara projects/04-anomaly-detector`, copy this folder (data/ and
  .venv/ are gitignored; `anomaly-detector download` re-fetches data).
