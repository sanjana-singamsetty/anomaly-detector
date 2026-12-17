"""Export the shipped lightweight models to ONNX and build the static demo data.

Writes
  artifacts/ranker.onnx          System E LightGBM page model (headline split), float32 in, prob out
  artifacts/autoencoder-<m>.onnx System D autoencoder for one machine (scaled z in, reconstruction out)
  artifacts/model_meta.json      features, thresholds, budget, split, versions
  space/ranker.onnx + space/data.json   what the static Hugging Face Space replays in the browser
  results/export.json            parity checks: ONNX Runtime vs the Python models
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from .metrics import GRACE
from .rerank import FEATURES
from .replay import rng


def _lgbm_to_onnx(model, path: Path):
    from onnxmltools import convert_lightgbm
    from onnxmltools.convert.common.data_types import FloatTensorType

    onx = convert_lightgbm(model, initial_types=[("X", FloatTensorType([None, len(FEATURES)]))],
                           zipmap=False, target_opset=15)
    path.write_bytes(onx.SerializeToString())


def _ae_to_onnx(mlp, n_in: int, path: Path):
    from skl2onnx import to_onnx
    from skl2onnx.common.data_types import FloatTensorType

    onx = to_onnx(mlp, initial_types=[("X", FloatTensorType([None, n_in]))], target_opset=15)
    path.write_bytes(onx.SerializeToString())


def _ort_run(path: Path, X: np.ndarray):
    import onnxruntime as ort

    s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return s.run(None, {s.get_inputs()[0].name: X.astype(np.float32)})


def run(root: Path, feats, e_head: dict, models_json: dict, raw: Path, demo_team: str = "team-1",
        ae_machine: str = "machine-1-1", log=print) -> dict:
    import lightgbm
    import onnxruntime
    import sklearn

    from .autoencoder import ae_input, ae_scores_for_machine

    art = root / "artifacts"
    space = root / "space"
    art.mkdir(exist_ok=True)
    space.mkdir(exist_ok=True)

    model, cands, probs = e_head["model"], e_head["cands"], e_head["probs"]
    cfg = e_head["result"]["config"]

    # --- ranker
    rp = art / "ranker.onnx"
    _lgbm_to_onnx(model, rp)
    allX = np.concatenate([c.X for c in cands.values() if len(c.X)])
    p_py = model.predict_proba(allX)[:, 1]
    p_onnx = _ort_run(rp, allX)[1][:, 1]
    ranker_diff = float(np.max(np.abs(p_py - p_onnx)))

    # --- autoencoder for one machine
    zae, ae = ae_scores_for_machine(raw, ae_machine)
    ap = art / f"autoencoder-{ae_machine}.onnx"
    _ae_to_onnx(ae.mlp, ae.mlp.n_features_in_, ap)
    f_ae = next(f for f in feats if f.name == ae_machine)
    x = ae_input(f_ae.z[:5000].astype(np.float64))
    rec_onnx = np.asarray(_ort_run(ap, x)[0]).reshape(x.shape)
    ae_diff = float(np.max(np.abs(ae.mlp.predict(x) - rec_onnx)))

    meta = {
        "features": FEATURES, "budget_pages_per_team_day": models_json["budget"],
        "hold_min": cfg["hold"], "cand_mult": cfg["cand_mult"], "w": cfg["w"], "gap_min": cfg["gap"],
        "fit_range": cfg["fit_range"], "calib_range": cfg["calib_range"], "score_range": cfg["score_range"],
        "prob_thresholds": cfg["prob_thresholds"], "cand_thresholds": cfg["cand_thresholds"],
        "autoencoder": {"machine": ae_machine, "hidden": list(ae.mlp.hidden_layer_sizes),
                        "center": ae.center, "scale": ae.scale, "input": "clip(z, -10, 10) / 10"},
        "versions": {"lightgbm": lightgbm.__version__, "scikit-learn": sklearn.__version__,
                     "onnxruntime": onnxruntime.__version__},
    }
    (art / "model_meta.json").write_text(json.dumps(meta, indent=1, default=float))

    # --- demo data: every candidate of one team over the whole replay (earlier pages spend the cap),
    #     only the score range is evaluated in the page.
    lo, hi = cfg["score_range"]
    tf = [f for f in feats if f.team == demo_team]
    rows, segs = [], []
    for f in tf:
        c = cands[f.name]
        a, b = rng(f, lo, hi)
        keep = c.t_d < b
        for t, xrow, lab in zip(c.t_d[keep], c.X[keep], c.label[keep]):
            rows.append({"m": f.name, "t": int(f.offset + t), "s": bool(a <= t < b), "y": int(lab),
                         "x": [round(float(v), 5) for v in xrow]})
        for s0, e0 in f.segs:
            if a <= s0 < b:
                segs.append({"m": f.name, "a": int(f.offset + s0), "b": int(f.offset + e0 + GRACE)})
    py_team = e_head["result"]["owners"][demo_team]
    demo = {
        "team": demo_team, "machines": [f.name for f in tf], "budget": models_json["budget"],
        "threshold": cfg["prob_thresholds"][demo_team], "features": FEATURES, "hold_min": cfg["hold"],
        "score_start": {f.name: int(f.offset + rng(f, lo, hi)[0]) for f in tf},
        "candidates": rows, "segments": segs,
        "python_result": {k: py_team[k] for k in ("pages", "tp", "precision", "recall", "segments", "detected")},
        "headline": {k: models_json["headline"][k]["pooled"] for k in ("C_full", "D_autoencoder", "E_reranker")},
    }
    (space / "data.json").write_text(json.dumps(demo, separators=(",", ":"), default=float))
    shutil.copy(rp, space / "ranker.onnx")

    # --- every candidate of the headline split, for the published dataset
    fit_hi, cal_hi = cfg["fit_range"][1], cfg["calib_range"][1]
    crow = []
    for f in feats:
        c = cands[f.name]
        _, b_fit = rng(f, 0.0, fit_hi)
        _, b_cal = rng(f, 0.0, cal_hi)
        for t, xrow, lab in zip(c.t_d, c.X, c.label):
            split = "fit" if t < b_fit else ("calib" if t < b_cal else "score")
            crow.append({"m": f.name, "team": f.team, "t": int(f.offset + t), "split": split, "y": int(lab),
                         "x": [round(float(v), 6) for v in xrow]})
    (root / "results" / "candidates.json").write_text(json.dumps({"features": FEATURES, "rows": crow}))

    out = {"ranker_onnx_max_abs_diff": ranker_diff, "autoencoder_onnx_max_abs_diff": ae_diff,
           "ranker_bytes": rp.stat().st_size, "autoencoder_bytes": ap.stat().st_size,
           "demo_candidates": len(rows), "demo_segments": len(segs),
           "parity_ok": ranker_diff < 1e-4 and ae_diff < 1e-4}
    (root / "results" / "export.json").write_text(json.dumps(out, indent=1))
    log(f"export: ranker diff {ranker_diff:.2e}, autoencoder diff {ae_diff:.2e}, demo {len(rows)} candidates")
    return out
