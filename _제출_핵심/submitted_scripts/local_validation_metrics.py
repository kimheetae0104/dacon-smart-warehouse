#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Shared local validation metrics.

Input prediction CSV must contain:
  scenario_id, scenario_step, y_true_raw, pred_raw

Optional files:
  stress_scenarios CSV: scenario_id
  train layout CSV: scenario_id, scenario_step, layout_id
  test layout CSV: layout_id
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error


GROUP_COL = "scenario_id"
STEP_COL = "scenario_step"
LAYOUT_COL = "layout_id"
Y_COL = "y_true_raw"
PRED_COL = "pred_raw"
SEEN_W = 0.6
UNSEEN_W = 0.4


def mae(y, p) -> float:
    return float(mean_absolute_error(np.asarray(y), np.clip(np.asarray(p), 0, None)))


def read_csv(path: str | None) -> pd.DataFrame | None:
    return pd.read_csv(path) if path else None


def validate_predictions(df: pd.DataFrame) -> None:
    required = {GROUP_COL, STEP_COL, Y_COL, PRED_COL}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"prediction CSV missing columns: {sorted(missing)}")
    if df[[GROUP_COL, STEP_COL]].duplicated().any():
        raise ValueError("prediction CSV has duplicated (scenario_id, scenario_step)")
    if df[[Y_COL, PRED_COL]].isna().any().any():
        raise ValueError("prediction CSV has NaN in y_true_raw or pred_raw")


def stress_metrics(pred: pd.DataFrame, stress_df: pd.DataFrame | None) -> dict:
    if stress_df is None:
        return {}
    if GROUP_COL not in stress_df.columns:
        raise ValueError("stress scenario CSV must contain scenario_id")
    stress_set = set(stress_df[GROUP_COL].unique())
    mask = pred[GROUP_COL].isin(stress_set)
    return {
        "stress_scenarios": int(len(stress_set)),
        "stress_rows": int(mask.sum()),
        "stress_mae": mae(pred.loc[mask, Y_COL], pred.loc[mask, PRED_COL]),
    }


def hybrid_metrics(
    pred: pd.DataFrame,
    train_layout: pd.DataFrame | None,
    test_layout: pd.DataFrame | None,
) -> dict:
    if train_layout is None or test_layout is None:
        return {}
    required_train = {GROUP_COL, STEP_COL, LAYOUT_COL}
    if not required_train.issubset(train_layout.columns):
        raise ValueError("train layout CSV must contain scenario_id, scenario_step, layout_id")
    if LAYOUT_COL not in test_layout.columns:
        raise ValueError("test layout CSV must contain layout_id")

    layout_map = train_layout[[GROUP_COL, STEP_COL, LAYOUT_COL]].drop_duplicates()
    merged = pred.merge(layout_map, on=[GROUP_COL, STEP_COL], how="left", validate="1:1")
    missing_layout = int(merged[LAYOUT_COL].isna().sum())
    if missing_layout:
        # try step offset +1 (layout 0-indexed, OOF 1-indexed)
        layout_map2 = layout_map.copy()
        layout_map2[STEP_COL] = layout_map2[STEP_COL] + 1
        merged2 = pred.merge(layout_map2, on=[GROUP_COL, STEP_COL], how="left", validate="1:1")
        missing2 = int(merged2[LAYOUT_COL].isna().sum())
        if missing2 < missing_layout:
            merged = merged2
            missing_layout = missing2
    if missing_layout:
        raise ValueError(f"layout_id missing after merge: {missing_layout} rows")

    test_layouts = set(test_layout[LAYOUT_COL].dropna().unique())
    seen_mask = merged[LAYOUT_COL].isin(test_layouts)
    unseen_mask = ~seen_mask
    seen_mae = mae(merged.loc[seen_mask, Y_COL], merged.loc[seen_mask, PRED_COL])
    unseen_mae = mae(merged.loc[unseen_mask, Y_COL], merged.loc[unseen_mask, PRED_COL])
    return {
        "seen_rows": int(seen_mask.sum()),
        "unseen_rows": int(unseen_mask.sum()),
        "seen_mae": seen_mae,
        "unseen_mae": unseen_mae,
        "hybrid_mae": SEEN_W * seen_mae + UNSEEN_W * unseen_mae,
    }


def tail_metrics(pred: pd.DataFrame) -> dict:
    y = pred[Y_COL].to_numpy()
    p = np.clip(pred[PRED_COL].to_numpy(), 0, None)
    out: dict[str, float | int] = {}
    for q in (0.90, 0.95, 0.99):
        thr = float(np.nanquantile(y, q))
        mask = y >= thr
        label = f"q{int(q * 100)}"
        err = np.abs(y[mask] - p[mask])
        out[f"{label}_threshold"] = thr
        out[f"{label}_rows"] = int(mask.sum())
        out[f"{label}_mae"] = float(err.mean()) if mask.sum() else float("nan")
        out[f"{label}_bias"] = float((p[mask] - y[mask]).mean()) if mask.sum() else float("nan")
        out[f"{label}_error_contribution"] = float(err.sum() / np.abs(y - p).sum()) if err.size else 0.0
    return out


def prediction_distribution(pred: pd.DataFrame) -> dict:
    p = np.clip(pred[PRED_COL].to_numpy(), 0, None)
    return {
        "pred_min": float(np.min(p)),
        "pred_mean": float(np.mean(p)),
        "pred_p95": float(np.quantile(p, 0.95)),
        "pred_p99": float(np.quantile(p, 0.99)),
        "pred_max": float(np.max(p)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute shared local validation metrics.")
    parser.add_argument("--preds", required=True, help="Prediction CSV with scenario_id, scenario_step, y_true_raw, pred_raw")
    parser.add_argument("--stress-scenarios", help="CSV with scenario_id for stress holdout")
    parser.add_argument("--train-layout", help="CSV with scenario_id, scenario_step, layout_id")
    parser.add_argument("--test-layout", help="CSV with layout_id")
    parser.add_argument("--out-json", help="Optional output JSON path")
    args = parser.parse_args()

    pred = pd.read_csv(args.preds)
    validate_predictions(pred)

    result = {
        "rows": int(len(pred)),
        "scenarios": int(pred[GROUP_COL].nunique()),
        "overall_mae": mae(pred[Y_COL], pred[PRED_COL]),
        **stress_metrics(pred, read_csv(args.stress_scenarios)),
        **hybrid_metrics(pred, read_csv(args.train_layout), read_csv(args.test_layout)),
        **tail_metrics(pred),
        **prediction_distribution(pred),
    }

    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.out_json:
        out = Path(args.out_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
