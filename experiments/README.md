# Design experiments (tune period only)

Both scripts score variants by System C detections on the **tune** range [0, 40%) of each
SMD test half at 5 pages/team/day. The score range was never looked at to pick a variant.
Run from the project root: `.venv/bin/python experiments/floor_exp.py`.

| script | question | result (tune detected segments) | decision |
|---|---|---|---|
| floor_exp.py | robust-z scale floor = max(k·std, abs) | k=0.05: 27, k=0.25: 45, **k=0.5: 49**, k=1.0: 46; abs 0.05 worse | k=0.5, abs=0.01 |
| drift_exp.py | causal EWMA level correction of residuals | none: 49, hl 6h: 55, 1d: 53, 3d: 50, 1d level+scale: 53 | not adopted: small gain, adds a mechanism that can absorb long incidents |
