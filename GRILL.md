# GRILL: 04 · Anomaly detector with an alert budget

Grill-me run, 2026-12-15, unattended. The user is asleep, so every question below is asked and answered by Claude.
Each answer gives a recommendation (the decision) and the evidence behind it. Evidence comes from:

- `TASK.md` (this folder): "build the project in /Users/sanjanasingamsetty/Downloads/tara projects/04-anomaly-detector following its TODO.md"
- `TODO.md` in that folder (read only, quoted as **TODO**)
- `README.md` one level up, "Tara Projects: AI Engineering Portfolio" (read only, quoted as **README**)
- Facts checked tonight with commands and web lookups (marked **Checked**)

## Design tree

```
Goal: flag infra incidents under a hard daily alert budget
├── R1 Where, how much, which stack, which data, what "done" means
│   ├── R2 Environment, download, cleaning, clocks, who the budget belongs to, what an alert is
│   │   ├── R3 Baseline, residual model, score combination, the 3 compared systems, tuning split
│   │   │   ├── R4 Budget threshold, grouping, paging, precision, delay, grouping quality, metric ranking
│   │   │   │   └── R5 NAB scoring, report, demo, tests, label hand-check, determinism, git, CLI surface
│   │   │   │       └── R6 Closing checks: anything still assumed?
```

---

## Round 1: decisions with no prerequisites

**Q1. Where does the project get built? TASK.md says "in /Users/.../Downloads/tara projects/04-anomaly-detector", but tonight's rules say stay inside the current folder.**

A: Build it in the current folder (`sleepytoken/2026-12-15/build-the-project-in-users-sanjanasingam`). Do not write anything into `Downloads/tara projects/`, and that includes not ticking the checkboxes in its TODO.md.
Evidence: the run rules say "Stay inside the current folder. Do not edit or delete anything outside it." The rules are the higher instruction. The source folder holds only `TODO.md`, so there is no existing code to edit in place (**Checked**: `ls -la 04-anomaly-detector` → only `TODO.md`). README ground rule 4 asks for "One repo per project", and this folder is already a git repo with no commits, so it can serve as that repo. In the morning the user can move it or point `Downloads/.../04-anomaly-detector` at it. Recorded in NOTES.md.

**Q2. The TODO is a 4-week, ~40-hour plan. What, concretely, has to exist by morning?**

A: Every Definition-of-done item that code can produce: the replay, the precision/delay/grouping measurements, the evaluation report comparing the three systems, and the CLI and demo. Out of scope: a screen *recording* of the demo and the blog post. Those need the user. The demo still ships as a runnable command that writes a transcript and a PNG.
Evidence: **TODO** Definition of done has six items, and all except "record" and "post" are software. **README** list 04 under "Suggested start" as "the smallest scope with a clear eval", so this is the project to build to completion.

**Q3. Language and stack?**

A: Python 3.12 with numpy, pandas, scikit-learn, scipy and matplotlib, plus pytest for tests. No PyTorch.
Evidence: **Checked**: `/opt/anaconda3/bin/python3` is 3.12.7 with numpy 1.26.4, pandas 2.2.1, sklearn 1.5.1, scipy 1.13.1, matplotlib 3.9.2 and pytest 7.4.4. `import torch` fails. **TODO** Week 2 names "isolation forest or a small autoencoder", and isolation forest is in sklearn. Group is "Classical ML". The machine is an Apple M3 with 8 cores and 16 GB RAM, which is plenty for per-machine IsolationForest.

**Q4. Which dataset is primary: NAB, SMD, or both?**

A: SMD is the primary dataset and carries every headline number. NAB is a secondary univariate sanity check on an infrastructure-only subset.
Evidence: **TODO** Goal is "Watch **multivariate** infrastructure metrics". **Checked**: SMD has 28 machines × 38 metrics (CPU, network, memory) at 1-minute intervals over about 5 weeks, with a train half (unlabeled) and a test half (labeled) per machine, plus `interpretation_label` listing which dimensions caused each anomaly (OmniAnomaly README; papers citing SMD). NAB files are single series at 5-minute intervals, and many are not infrastructure (Tweets, taxi, ad exchange, traffic). The 1-minute SMD sampling is the only one that makes "median detection delay ≤ 5 minutes" measurable at a useful resolution. At NAB's 5-minute sampling, 5 minutes is a single sample.

**Q5. Do the headline targets (precision ≥ 0.70 at 5/day, delay ≤ 5 min, grouping ≥ 0.80) have to be met for the project to count as done?**

A: No. They are targets, and the report states the measured numbers as they come out, pass or fail, next to the targets. Tuning on the scoring period to hit a target is forbidden.
Evidence: **README** ground rules: "1. Measure before you claim. Every number on a resume must come from an eval script", "2. Targets are planning goals, not results. Replace them with what you measure.", "3. ... Never tune on the test set." **TODO** Notes: "Tune on earlier data and score on later data. Never use random splits."

**Q6. Does any of the source text try to direct work outside this task?**

A: No. TODO.md and README.md are plain plans. `add_tara_reminders.py` (one level up) creates Apple Reminders through `osascript`. It is outside this task, so it will not be run. Recorded in NOTES.md.
Evidence: read all three files.

---

## Round 2: opened by R1 (built here, Python, SMD-first, measure-don't-promise)

**Q7. How is the environment set up and how is the project packaged?**

A: A `pyproject.toml` package named `anomaly_detector` with a `src/` layout and a console script `anomaly-detector`, also runnable as `python -m anomaly_detector`. The environment is a `.venv` created with `python3 -m venv --system-site-packages` from the anaconda Python, with `pip install -e .[dev]`. System site-packages already holds every dependency, so the install needs no or minimal downloads and is quick to repeat.
Evidence: Q3 versions. **README** rule 4 asks for "a README, an eval report, and a demo" per repo, and a package with a CLI covers the "CLI" deliverable.

**Q8. How is data acquired and where does it live?**

A: `anomaly-detector download` fetches raw files over HTTPS from `raw.githubusercontent.com` into `data/raw/` (gitignored). It fetches SMD `train/`, `test/`, `test_label/` and `interpretation_label/` for all 28 machines (about 486 MB) and the NAB subset from Q9 plus `labels/combined_windows.json` and `combined_labels.json` (a few MB). Downloaded data is never committed. The download is idempotent: it skips files already present with the expected size.
Evidence: **Checked**: GitHub API tree listing shows all SMD files total 485,982,236 bytes, and `machine-1-1` test is 9.7 MB. `git ls-remote` reaches both repos. Disk has 8.9 GB free on a 96%-full volume, so 0.5 GB is fine, but nothing larger gets pulled. Both repos are MIT licensed (GitHub license API), which allows the download. Not vendoring the data keeps the repo small.

**Q9. Which NAB files?**

A: Infrastructure-relevant files only: all 17 of `realAWSCloudwatch/*` plus 4 `realKnownCause` files (`machine_temperature_system_failure`, `ec2_request_latency_system_failure`, `cpu_utilization_asg_misconfiguration`, `ambient_temperature_system_failure`). Excluded: Tweets, AdExchange, Traffic, nyc_taxi, rogue_agent_* (keyboard events), and artificial*.
Evidence: **TODO** Risk "Benchmark differs from real traffic". The goal is infrastructure metrics. **Checked**: `ec2_cpu_utilization_c6585a` has zero label windows, and it stays in as a pure false-alarm check.

**Q10. How are timestamps, gaps and duplicates handled (TODO Week 1)?**

A: Sort by time, collapse duplicate timestamps by their mean, and snap to a fixed grid (5 min for NAB, 1 min for SMD). Forward-fill gaps of up to 3 grid steps. Longer gaps stay NaN with a `missing` flag, and missing points never raise or clear alerts. Every repair is counted and logged in a data-quality table that goes into the report.
Evidence: **Checked** on NAB: `machine_temperature_system_failure` has 12 duplicate timestamps and one backwards clock step of 55 min (diff `-1 days +23:05`). `ec2_request_latency_system_failure` has 11 zero-diff duplicates and one 1 h 04 m gap. `ec2_cpu_utilization_825cc2` has two 10-minute gaps. So the TODO item is a real problem in this data, not boilerplate.

**Q11. SMD has no timestamps at all. How are clocks built?**

A: Synthesize them. Each machine's train half starts at `2026-01-05 00:00` (a Monday) at 1-minute steps, and its test half follows directly after. Hour-of-day and day-of-week then have a consistent phase *within* a machine, though not a true wall-clock phase. Stated as a limitation in the report.
Evidence: **Checked**: the SMD test files are bare CSV rows of 38 floats with no time column. The README says each subset is split "into two parts of equal length", the former half train and the latter half test, so the halves are contiguous. The seasonal baseline (Q14) needs only consistent phase, not true time.

**Q12. Who owns the "5 alerts per day" budget: one machine, a group of machines, or the whole fleet?**

A: An on-call *team*, defined as one SMD machine group: `machine-1-*` (8 machines), `machine-2-*` (9) and `machine-3-*` (11). Each team gets 5 pages/day. The report also shows the precision-vs-budget curve for budgets of 1, 2, 3, 5, 8 and 10, and the per-machine and whole-fleet variants for comparison.
Evidence: **Checked**: SMD test labels have 327 incident segments over 492 machine-days, or 0.66 incidents per machine-day. A per-machine budget of 5 pages/day would cap precision near 0.66/5 ≈ 0.13 whenever the budget is used, which makes the 0.70 target meaningless. Per group, the incident rates sum to about 6.7/day (group 1), 6.8/day (group 2) and 5.8/day (group 3). That is slightly *more* incidents than the budget of 5, which is exactly the setting where "spend 5 pages on the most anomalous things" is a real trade-off. The TODO line "Group correlated alerts by time window and **service**" also implies several services feed one on-call queue.

**Q13. What exactly is an "alert"? (Metric points, incidents, pages?)**

A: Three levels. (1) An *alert point* is one (machine, minute) whose combined score is at or above the threshold. (2) An *incident* is a run of alert points on the same machine whose gaps are ≤ G minutes. (3) A *page* is the first minute of an incident, and pages are what the budget counts. Precision is measured on pages.
Evidence: **TODO** "Group correlated alerts by time window and service" plus "hard daily alert budget". On-call budgets count interruptions, not raw points. This structure lets the report credit grouping separately (Q17).

---

## Round 3: opened by R2 (data shape, clocks, team budget, page semantics)

**Q14. What is the seasonal baseline exactly (TODO Week 1)?**

A: For each machine and metric, take the median of the train half by (day-of-week, hour-of-day) bin, falling back to the hour-of-day median when a bin has fewer than 30 points. The residual is r = x − baseline. The robust z is z = r / s, where s = 1.4826·MAD of train residuals, floored at max(0.05·train std, 1e-6), and |z| is clipped at 50.
Evidence: **TODO** "Build a seasonal baseline (hour of day, day of week)" and "Combine metric scores with robust z-scores". **Checked**: the SMD train half is about 16.5 to 20 days, so each hour-of-week bin holds 2 to 3 hours × 60 min = 120 to 180 points, and the 30-point fallback rarely fires. The sample rows show several SMD metrics stuck at exactly 0.000000, so MAD can be 0 and the floor plus clip prevent infinite z.

**Q15. Residual model: isolation forest or small autoencoder?**

A: IsolationForest (sklearn, 200 trees, `random_state=0`). It is fitted per machine on the train-half matrix of robust-z residuals (38 columns), and its raw score is converted to a robust z against its own train-half scores.
Evidence: **TODO** offers either one. Torch is absent (Q3). IF needs no GPU, fits about 25k × 38 in seconds, and is deterministic with a seed. Fitting on residuals (not raw values) is what makes it a *residual* model, as the TODO says.

**Q16. How are the metric scores and the residual model combined?**

A: Per machine and minute, S = w·z_IF + (1−w)·top3(|z|), where top3 is the mean of the 3 largest |z| across metrics, and w is chosen from {0, 0.25, 0.5, 0.75, 1} on the tuning period only (Q18). There is no centered smoothing. All features are causal, meaning the score at t uses data ≤ t plus parameters fitted on the train half.
Evidence: **TODO** "Combine metric scores with robust z-scores". Top-3 instead of max damps one flapping metric, and the SMD interpretation labels show real incidents usually move several dimensions (e.g. machine-1-1 rows list 4 to 31 dims each, **Checked**). Causal features keep the batch computation identical to a streaming replay.

**Q17. Which three systems does the report compare?**

A:
- **A. Baseline**: S with w=0 (seasonal + robust z only), naive paging (G=0, every excursion is a page), budget threshold, no daily cap.
- **B. Residual model**: S with w=1 (IF on residuals only), same naive paging and budget threshold.
- **C. Full system**: tuned w, grouping with tuned G, budget threshold, and a hard daily cap.

Plus one ablation: **C without grouping**, so the report separates what the score combination contributes from what grouping contributes.
Evidence: **TODO** DoD "Evaluation report comparing baseline, residual model, and full system". Week 2 "Compare baseline alone against baseline plus residual model". **README** rule 5 "Write down every decision and every failure".

**Q18. What is the tuning/scoring split?**

A: Time-based per machine. The train half is used to *fit* (baseline, MAD, IF) and is unlabeled. The first 40% of the test half is used to *tune* (w, G, threshold). The last 60% of the test half is used to *score*, and headline numbers come only from it. For spread, three expanding-window folds over the test half (tune [0,30%) → score [30,53%), tune [0,53%) → score [53,77%), tune [0,77%) → score [77,100%)) are reported as per-fold and per-team mean ± min/max.
Evidence: **TODO** Notes "Tune on earlier data and score on later data. Never use random splits." Risk "Thresholds overfit one replay → use several windows and report the spread". README rule 3. **Checked**: 40% of a 16.5 to 20 day test half is 6.6 to 8 labeled days, which holds about 40 tuning incidents per team at ~6/day.

**Q19. What does "full 30-day replay" mean when SMD labels cover only ~16.5 to 20 days per machine?**

A: Each machine's whole timeline (train + test = 33 to 40 days) is streamed in time order through the causal pipeline, with all 28 machines advancing on the shared synthetic clock and pages counted per team. Only the labeled score period is evaluated. The report states the labeled span honestly.
Evidence: **Checked**: test lengths are 23,687 to 28,743 minutes (16.4 to 20.0 days), and train is the same length, so the full timeline is 33 to 40 days, which is ≥ 30. A labeled-only 30-day replay is not possible on SMD, and the report says so instead of padding.

---

## Round 4: opened by R3 (scores, systems, split)

**Q20. How is the threshold "chosen from the alert budget, not a fixed score"?**

A: On the tuning period, for each team, binary-search the lowest threshold whose page rate is ≤ B pages per team-day (pages after Q21 grouping, for the system under test). That threshold is frozen for scoring. At runtime, System C also enforces a hard cap: after B pages in a calendar day per team, further incidents are logged as `suppressed` and not paged. Suppressed incidents count as missed for recall and are listed so the user can see what the budget cost.
Evidence: **TODO** Week 3 "Choose the threshold from the alert budget, not a fixed score". Goal "hard daily alert budget", where *hard* means the cap is enforced and not just aimed for.

**Q21. Grouping: by what and with which window?**

A: Group within a machine (service = machine). Alert points ≤ G minutes apart merge into one incident, with G tuned from {5, 15, 30} on the tuning period. There is **no** cross-machine grouping.
Evidence: **TODO** "Group correlated alerts by time window and service". SMD machines have no real shared clock (Q11), so any cross-machine co-occurrence would be an artifact of the synthetic alignment, and grouping on it would be invented signal. **Checked**: the median SMD incident segment is 11 minutes, the p90 is 239 and the max is 3,161, so G in the 5 to 30 range merges flapping without usually bridging separate incidents.

**Q22. When is a page a true positive (precision)?**

A: A page is a TP if its time falls in [segment start, segment end + 5 min] of a labeled segment that has not already been paged. A second page into an already-paged segment counts as a false positive, because it spends budget. **Point-adjust is not used.**
Evidence: Budget framing: every page costs. Point-adjust (marking a whole segment detected if any point hits) is widely known to inflate SMD scores, and the README's "measure before you claim" argues for the strict, event-level definition. The 5-min grace equals the delay target, so a page that lands just as a short segment ends still counts.

**Q23. How is detection delay measured?**

A: delay = first TP page time − segment start, in minutes, over segments in the score period. The report gives the median and p75 over *detected* segments **next to** the detection rate (recall), so a low median cannot hide low recall.
Evidence: **TODO** "Implement the detection-delay metric" and "Median detection delay ≤ 5 minutes". **Checked**: SMD segments are mostly short (median 11 min), so delay over detected-only segments is biased low, and reporting recall beside it states that bias openly.

**Q24. How is "incident grouping quality ≥ 0.80" measured?**

A: V-measure (sklearn `v_measure_score`, the harmonic mean of homogeneity and completeness) between the predicted incident id and the true segment id, computed over alert points that fall inside labeled segments. Homogeneity and completeness are also reported separately. Homogeneity is low when two incidents merge, and completeness is low when one incident splits into several pages.
Evidence: **TODO** gives the 0.80 target with no definition, so a standard, bounded [0, 1] clustering score is the defensible choice. Recorded in NOTES.md as a judgment call.

**Q25. How are metrics ranked for on-call ("how early and how far they moved"), and how is that checked?**

A: For each paged incident, rank its machine's 38 metrics by (a) the earliest minute |z| ≥ 3 within [incident start − 30, page + 30] (earlier is better), with ties broken by (b) peak |z| in that window (larger is better). Metrics that never cross rank last, by peak |z|. The ranking is evaluated against SMD `interpretation_label` with HitRate@100% and HitRate@150%.
Evidence: **TODO** Week 3 item. **Checked**: the HitRate@P% definition is Hit@⌊P%×|GT|⌋/|GT| with P ∈ {100, 150} (OmniAnomaly-derived; used in MIXAD and the mlnext library). **Checked**: interpretation dims range 1 to 38 across all 28 machines, so they are 1-indexed and converted to 0-index. **Checked**: interpretation rows do NOT match label segments one-to-one on 3 machines (machine-1-3 has 11 vs 12, machine-3-2 has 9 vs 10, machine-3-3 has 28 vs 26), so the two are matched by range overlap, not by order.

---

## Round 5: opened by R4 (metrics defined)

**Q26. How is NAB scored, given its labels are wide windows around a point?**

A: Each NAB series is its own service with a budget of 1 page/day. Baseline and MAD are fitted on the first 40% of each series. The threshold comes from the budget on that same fit period, which is unsupervised calibration, because NAB has no separate labeled tuning set. Pages are scored on the last 60% (windows that start in the fit part are excluded). A page is a TP if it lands inside a window. Delay is reported two ways: from window start, and from the NAB label point (which can be negative, meaning detected before the labeled point). No IsolationForest on NAB: with one series there is nothing multivariate for it to add, so only Systems A and C-univariate (A plus grouping and cap) are run.
Evidence: **Checked**: NAB windows are centered on the label point (machine_temperature: 23 h 35 m before and after each label, and ec2_request_latency: 5 h 35 m each side), so "delay from window start" alone would reward detecting nearly a day early. The window width follows NAB's rule of 10% of series length / number of anomalies (otsad `GetWindowLength` docs). Series have 1 to 4 windows over 2 to 11 weeks, so 5/day is meaningless there and 1/day is the closer analogue. NAB is a sanity check (Q4) and does not feed the headline.

**Q27. What does the evaluation report contain and how is it produced?**

A: `anomaly-detector report` writes `reports/REPORT.md` with:
1. Data-quality table (Q10).
2. Headline table: A / B / C / C-no-grouping × {precision, recall, pages/day, median and p75 delay, V-measure} at B=5 per team.
3. Spread table (3 folds × 3 teams).
4. Precision-vs-budget plot and table (B ∈ {1, 2, 3, 5, 8, 10}).
5. Per-machine and fleet budget variants.
6. HitRate@100/150 for metric ranking.
7. NAB section.
8. Tuned parameters (w, G, thresholds).
9. Limitations.
10. The resume bullet filled with measured numbers.

Every number comes from `results/*.json` written by the eval run, and none are typed in by hand. Plots go to `reports/figures/`.
Evidence: **TODO** Week 4 "Write the evaluation report and results table". "Resume bullet (fill in after measuring)". **README** rule 1 "Every number on a resume must come from an eval script in the project repo."

**Q28. What is the demo?**

A: `anomaly-detector demo [--machine machine-1-1]` takes the machine's score period, injects a synthetic outage (a ramp over 3 minutes to +8 robust-σ on 4 related metrics, held for 30 minutes, at a quiet hour with no labeled incident), and replays it through System C with the thresholds frozen from tuning. It prints a timeline: the page minute, the delay since injection, whether the budget allowed the page, and the top-5 ranked metrics, which should be the injected ones. It writes `reports/demo.txt` and `reports/figures/demo.png`. The command exits non-zero if the outage is not caught, so it doubles as a check.
Evidence: **TODO** "Record a demo of an injected outage being caught". "CLI and demo". The video recording itself needs the user (Q2).

**Q29. What tests?**

A: pytest, fully offline, on small synthetic fixtures:
- gap/dup/backward-clock repair
- baseline and robust z (including MAD=0)
- the budget threshold never exceeds B on tuning data
- the hard cap holds
- grouping merges at ≤G and splits at >G
- precision with duplicate-page-as-FP
- delay median/p75
- V-measure wiring
- HitRate@P against the mlnext docstring example (`[6,2]` vs `[6,5,1,4,3,2]`, p=100 → 0.5)
- interpretation-to-segment overlap matching
- an end-to-end run on a synthetic 3-machine dataset with injected incidents

Tests that need downloaded data are marked `@pytest.mark.data` and skip when `data/raw` is absent.
Evidence: README rule 1 needs trustworthy eval code. The HitRate example is a published reference value (**Checked**, mlnext docs).

**Q30. "Mislabeled benchmark windows → hand-check the windows you use". How, unattended?**

A: `anomaly-detector check-labels` renders PNGs of a stratified sample (2 segments per SMD machine plus every NAB window used) into `reports/label_checks/`. The build run looks at a sample of them itself (it can read images) and writes what it sees to NOTES.md. It does not drop or relabel anything, because the user decides that. Anything that looks wrong is listed for the user to confirm.
Evidence: **TODO** Risks. Changing labels unattended would be tuning the benchmark, so the run only flags.

**Q31. Determinism and runtime?**

A: Every random step is seeded (`random_state=0`). The full replay plus report should finish in under ~10 minutes on this M3, and the build verifies it. If it is slower, IF trees drop to 100 and the change goes in NOTES.md.
Evidence: 28 machines × ~50k rows × 38 dims. IF fit on ~25k rows is seconds per machine. The tuning grids are tiny (5 w × 3 G × binary search).

**Q32. Git?**

A: Commit locally on a `build` branch with normal messages. Never push. `.gitignore` covers `data/`, `.venv/`, `results/` caches and `__pycache__`. Generated `reports/REPORT.md` and its figures ARE committed, because they are deliverables.
Evidence: run rules ban push, PRs and publishing, and say nothing against local commits. The session's git guidance says to branch first when on the default branch. The repo has no commits yet (**Checked**).

**Q33. What is the exact CLI surface?**

A: The `anomaly-detector` subcommands:
- `download`
- `prepare` (clean, synthesize clocks, cache parquet/npz)
- `replay [--budget 5] [--scope team|machine|fleet] [--system A|B|C|C-nogroup]`
- `evaluate` (all systems, folds, budgets → `results/`)
- `report`
- `demo`
- `check-labels`
- `all` (download → prepare → evaluate → report → demo)

Evidence: TODO DoD "CLI and demo". One-command reproduction serves README rule 1.

---

## Round 6: closing check: anything still silently assumed?

**Q34. Train halves are "unlabeled": does the plan assume they are anomaly-free?**

A: It assumes they are *mostly* normal. Median/MAD and IF are robust to a small fraction of anomalies, so no cleaning is attempted. Stated in Limitations.
Evidence: OmniAnomaly README: labels are provided for the test set only. Robust statistics were chosen in Q14 partly for this reason.

**Q35. Do pages from different machines in a team collide with the daily cap in a way that depends on the fake alignment?**

A: Yes, a little. Which incidents hit the cap depends on the synthetic co-timing. The per-machine and fleet variants (Q12) bound this effect, and it is stated in Limitations.
Evidence: follows from Q11 and Q12.

**Q36. Is the SMD 0-to-1 scaling a problem for the robust-z floor?**

A: No. The floor is relative (0.05·train std) with an absolute 1e-6 backstop, so it works for both SMD (pre-scaled to [0, 1], **Checked** sample rows) and NAB (raw units).

**Q37. Anything outside the folder touched during the grill?**

A: Read-only access to `Downloads/tara projects/` (TODO.md, README.md, add_tara_reminders.py). Early peeks wrote small temp files to `/tmp/nab_tree.json`, `/tmp/smd_tree.json` and `/tmp/grill_peek/` before the switch to an in-folder scratch dir (since removed). They were left in place (the rules forbid deleting outside the folder). Recorded in NOTES.md.

**Q38. Is every branch visited?**

A: Yes, every branch of the tree is answered:
- Data: Q8–Q11, Q34
- Budget owner: Q12, Q35
- Alert semantics: Q13, Q20–Q22
- Models: Q14–Q16
- Comparison: Q17
- Split: Q18–Q19
- Metrics: Q22–Q25
- NAB: Q26
- Outputs: Q27–Q28, Q33
- Quality: Q29–Q31
- Repo: Q1, Q7, Q32
- Safety: Q6, Q37

Decisions that rest on judgment rather than evidence (Q1, Q12, Q24, Q26 budget, Q37) are listed in NOTES.md.

---

Sources used for checked facts:
- [OmniAnomaly repo / SMD README](https://github.com/NetManAIOps/OmniAnomaly)
- [NAB repo](https://github.com/numenta/NAB) (data, `labels/combined_windows.json`, `labels/combined_labels.json`)
- [otsad GetWindowLength (NAB window rule)](https://rdrr.io/github/alaineiturria/otsad/man/GetWindowLength.html)
- [mlnext hit_rate_at_p](https://mlnext-framework.readthedocs.io/en/dev/_autosummary/mlnext.anomaly.hit_rate_at_p.html)
- [MIXAD (HitRate@P% definition)](https://arxiv.org/pdf/2410.22735)
- [Generative Anomaly Detection for Time Series Datasets (SMD 1-minute sampling)](https://arxiv.org/pdf/2206.14597)
