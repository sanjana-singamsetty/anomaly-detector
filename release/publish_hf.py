"""Publish the model, dataset and static Space to the Hugging Face Hub.

Runs on Kaggle (or any machine with internet) after `anomaly-detector all`. Needs HF_TOKEN in the
environment (on Kaggle: Add-ons -> Secrets -> HF_TOKEN). `--dry-run` only lists what would be uploaded.

    python release/publish_hf.py --dry-run
    HF_TOKEN=... python release/publish_hf.py [--user <hf username>]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_REPO = "anomaly-detector-page-ranker"
DATASET_REPO = "smd-page-candidates"
SPACE_REPO = "anomaly-detector-demo"
GITHUB = "https://github.com/sanjana-singamsetty/anomaly-detector"


def model_card(models: dict, export: dict, meta: dict) -> str:
    h = models["headline"]
    rows = "\n".join(
        f"| {k} | {v['pooled']['pages']} | {v['pooled']['precision']:.2f} | {v['pooled']['recall']:.2f} | "
        f"{v['pooled']['delay']['median']} |" for k, v in h.items() if k != "split")
    fs = models["fold_spread"]
    folds = "\n".join(f"| {k} | {fs[k]['precision']['mean']:.2f} [{fs[k]['precision']['min']:.2f}, {fs[k]['precision']['max']:.2f}] | "
                      f"{fs[k]['recall']['mean']:.2f} |" for k in fs)
    return f"""---
license: mit
library_name: onnx
tags: [anomaly-detection, time-series, lightgbm, onnx, aiops, alerting]
datasets: [smd-page-candidates]
---

# Anomaly detector page re-ranker (LightGBM, ONNX)

Decides which candidate incidents from a multivariate anomaly detector deserve a page, under a hard
budget of {models['budget']} pages per on-call team per day. Trained on the Server Machine Dataset (SMD).
Code, data pipeline and the full report: {GITHUB}

Files: `ranker.onnx` (System E, input float32 [N, {len(meta['features'])}] in the order of `model_meta.json`
`features`, output probability), `autoencoder-{meta['autoencoder']['machine']}.onnx` (System D for one machine),
`model_meta.json` (thresholds, split, versions).

## Results (score range = last 60% of each SMD test half, never used for fitting or tuning)

| System | pages | precision | recall | median delay (min) |
|---|---|---|---|---|
{rows}

Across 3 expanding time folds × 3 teams:

| System | precision mean [min, max] | recall mean |
|---|---|---|
{folds}

The 0.70 precision target is **not** met. The re-ranker beats the IsolationForest system on the headline
split but not on average across folds. ONNX parity vs Python: max abs diff {export['ranker_onnx_max_abs_diff']:.1e}.

## Limits
SMD has no timestamps (synthetic clock), labels cover the test half only, and the ranker was fitted on
{h['E_reranker']['config']['n_train']} candidates ({h['E_reranker']['config']['n_pos']} positive), so it is small and noisy.
"""


def dataset_card() -> str:
    return f"""---
license: mit
task_categories: [tabular-classification]
tags: [anomaly-detection, aiops, smd]
---

# SMD page candidates

Candidate incidents produced by the anomaly detector in {GITHUB} on the Server Machine Dataset
(28 machines × 38 metrics; original data: https://github.com/NetManAIOps/OmniAnomaly, MIT).
One row per candidate: machine, team, decision minute, split (fit / calib / score), the causal
features the re-ranker sees, and the label (decision minute inside a labeled segment + 5 min).
"""


def build_dataset_csv(path: Path) -> None:
    data = json.loads((ROOT / "results" / "candidates.json").read_text())
    import csv

    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["machine", "team", "t_decision", "split", *data["features"], "label"])
        for r in data["rows"]:
            w.writerow([r["m"], r["team"], r["t"], r["split"], *r["x"], r["y"]])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--user", default=os.environ.get("HF_USER"))
    a = ap.parse_args(argv)
    models = json.loads((ROOT / "results" / "models.json").read_text())
    export = json.loads((ROOT / "results" / "export.json").read_text())
    meta = json.loads((ROOT / "artifacts" / "model_meta.json").read_text())
    if not export["parity_ok"]:
        print("ONNX parity check failed; not publishing", file=sys.stderr)
        return 3
    staging = ROOT / "release" / "_staging"
    (staging / "model").mkdir(parents=True, exist_ok=True)
    (staging / "dataset").mkdir(parents=True, exist_ok=True)
    for p in (ROOT / "artifacts").iterdir():
        (staging / "model" / p.name).write_bytes(p.read_bytes())
    (staging / "model" / "README.md").write_text(model_card(models, export, meta))
    (staging / "dataset" / "README.md").write_text(dataset_card())
    build_dataset_csv(staging / "dataset" / "candidates.csv")
    plan = {"model": sorted(p.name for p in (staging / "model").iterdir()),
            "dataset": sorted(p.name for p in (staging / "dataset").iterdir()),
            "space": sorted(p.name for p in (ROOT / "space").iterdir())}
    print(json.dumps(plan, indent=1))
    if a.dry_run:
        return 0
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ["HF_TOKEN"])
    user = a.user or api.whoami()["name"]
    for kind, name, folder, extra in [("model", MODEL_REPO, staging / "model", {}),
                                      ("dataset", DATASET_REPO, staging / "dataset", {}),
                                      ("space", SPACE_REPO, ROOT / "space", {"space_sdk": "static"})]:
        rid = f"{user}/{name}"
        api.create_repo(rid, repo_type=kind, exist_ok=True, **extra)
        api.upload_folder(repo_id=rid, repo_type=kind, folder_path=str(folder),
                          commit_message="Release from anomaly-detector")
        print(f"published https://huggingface.co/{'' if kind == 'model' else kind + 's/'}{rid}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
