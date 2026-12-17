---
title: Anomaly Detector Page Budget
emoji: 📟
colorFrom: indigo
colorTo: gray
sdk: static
pinned: false
license: mit
short_description: Replay SMD alerts through a LightGBM page re-ranker (ONNX)
---

Static demo for [anomaly-detector](https://github.com/sanjana-singamsetty/anomaly-detector).
It loads `ranker.onnx` with ONNX Runtime Web, scores every team-1 candidate incident from the
Server Machine Dataset replay, pages the ones above the threshold under a hard 5 pages/day cap,
and counts precision and recall on the held-out score range. All numbers are computed in the page
from `data.json`; the Python result for the same team is shown next to it as a parity check.
