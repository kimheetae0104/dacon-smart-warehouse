#!/usr/bin/env python3
"""
Optimize ensemble weights using only submitted_scripts internal artifacts.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize


ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "submission_output_internal_optimized"
OUT_DIR.mkdir(exist_ok=True)

CANDIDATES = {
    "v5_log": (
        ROOT / "submission_output_v5_log_tree" / "oof_for_validation.csv",
        ROOT / "submission_output_v5_log_tree" / "submission.csv",
    ),
    "v5_raw": (
        ROOT / "submission_output_v5_raw_tree" / "oof_blend_for_validation.csv",
        ROOT / "submission_output_v5_raw_tree" / "submission.csv",
    ),
    "v6_log": (
        ROOT / "submission_output_v6_log_tree" / "oof_for_validation.csv",
        ROOT / "submission_output_v6_log_tree" / "submission.csv",
    ),
}


def mae(y, p):
    return float(np.mean(np.abs(y - np.clip(p, 0, None))))


def main():
    names, preds, subs = [], [], []
    ref = None
    y = None
    ref_oof = None
    for name, (oof_path, sub_path) in CANDIDATES.items():
        oof = pd.read_csv(oof_path)
        key = oof[["scenario_id", "scenario_step"]].astype(str).agg("|".join, axis=1).to_numpy()
        if ref is None:
            ref = key
            ref_oof = oof
            y = oof["y_true_raw"].to_numpy(float)
        elif not np.array_equal(ref, key):
            raise ValueError(f"OOF key mismatch: {name}")
        sub = pd.read_csv(sub_path)["avg_delay_minutes_next_30m"].to_numpy(float)
        names.append(name)
        preds.append(oof["pred_raw"].to_numpy(float))
        subs.append(sub)

    P = np.vstack(preds)
    S = np.vstack(subs)

    stress_ids = set(pd.read_csv(ROOT / "internal_stress_scenario_ids.csv")["scenario_id"].unique())
    stress_mask = ref_oof["scenario_id"].isin(stress_ids).to_numpy()

    layout = pd.read_csv(ROOT / "train_layout_map.csv")
    test_layouts = set(pd.read_csv(ROOT / "test_layout_ids.csv")["layout_id"].unique())
    merged = ref_oof[["scenario_id", "scenario_step"]].merge(
        layout, on=["scenario_id", "scenario_step"], how="left"
    )
    if merged["layout_id"].isna().any():
        raise ValueError("layout merge failed")
    seen_mask = merged["layout_id"].isin(test_layouts).to_numpy()
    unseen_mask = ~seen_mask

    def metrics(pred):
        seen = mae(y[seen_mask], pred[seen_mask])
        unseen = mae(y[unseen_mask], pred[unseen_mask])
        return {
            "overall_mae": mae(y, pred),
            "stress_mae": mae(y[stress_mask], pred[stress_mask]),
            "seen_mae": seen,
            "unseen_mae": unseen,
            "hybrid_mae": 0.6 * seen + 0.4 * unseen,
            "pred_mean": float(np.clip(pred, 0, None).mean()),
            "pred_max": float(np.clip(pred, 0, None).max()),
        }

    singles = {name: metrics(P[i]) for i, name in enumerate(names)}

    def objective(w):
        m = metrics(w @ P)
        return m["stress_mae"] + 0.05 * m["hybrid_mae"] + 0.03 * m["overall_mae"]

    n = len(names)
    starts = [np.ones(n) / n] + [np.eye(n)[i] for i in range(n)]
    bounds = [(0.0, 1.0)] * n
    cons = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
    best = None
    for x0 in starts:
        res = minimize(objective, x0, method="SLSQP", bounds=bounds, constraints=cons)
        if res.success:
            val = objective(res.x)
            if best is None or val < best[0]:
                best = (val, res.x)
    if best is None:
        raise RuntimeError("optimization failed")

    weights = best[1]
    oof_pred = weights @ P
    sub_pred = weights @ S
    final_metrics = metrics(oof_pred)

    out_oof = ref_oof[["scenario_id", "scenario_step", "y_true_raw"]].copy()
    out_oof["pred_raw"] = np.clip(oof_pred, 0, None)
    out_oof.to_csv(OUT_DIR / "oof_for_validation.csv", index=False)

    sample = pd.read_csv(ROOT / "open (1)" / "sample_submission.csv")
    sample["avg_delay_minutes_next_30m"] = np.clip(sub_pred, 0, None)
    sample.to_csv(OUT_DIR / "submission.csv", index=False)

    summary = {
        "version": "internal_only_optimized",
        "weights": {name: float(w) for name, w in zip(names, weights)},
        "single_metrics": singles,
        "metrics": final_metrics,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    (OUT_DIR / "metric_result.json").write_text(json.dumps(final_metrics, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
