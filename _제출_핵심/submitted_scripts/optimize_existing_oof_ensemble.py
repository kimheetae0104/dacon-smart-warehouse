#!/usr/bin/env python3
"""
Optimize a non-negative ensemble from existing OOF files and matching submissions.

This is a fast, verifiable path: no model retraining, only OOF-based weight search.
Primary target is stress MAE. The output includes metrics and a submission CSV.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize


ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
OOF_DIR = BASE / ".val_tmp"
OUT_DIR = ROOT / "submission_output_oof_optimized"
OUT_DIR.mkdir(exist_ok=True)

STRESS_PATH = BASE / "stress_scenario_ids.csv"
TRAIN_LAYOUT = OOF_DIR / "train_layout.csv"
TEST_LAYOUT = OOF_DIR / "test_layout.csv"
SAMPLE = BASE / "open (1)" / "sample_submission.csv"


CANDIDATES = {
    "TV1": (OOF_DIR / "oof_TV1.csv", BASE / "submission_output" / "submission.csv"),
    "LSTM": (OOF_DIR / "oof_LSTM.csv", BASE / "submission_output_lstm" / "submission.csv"),
    "V1_LSTM": (OOF_DIR / "oof_ensemble.csv", BASE / "submission_output_ensemble" / "submission.csv"),
    "TV4": (OOF_DIR / "oof_TV4.csv", BASE / "submission_output_v4_tree" / "submission.csv"),
    "V7": (OOF_DIR / "oof_V7.csv", BASE / "submission_output_v7_tree" / "submission_v7.csv"),
    "V9": (OOF_DIR / "oof_V9.csv", BASE / "submission_output_v9_tree" / "submission_v8.csv"),
    "V10": (OOF_DIR / "oof_V10.csv", BASE / "submission_output_v10_tree" / "submission_v10.csv"),
    "V12": (OOF_DIR / "oof_V12.csv", BASE / "submission_output_v12_mse" / "submission_v12.csv"),
    "V13": (OOF_DIR / "oof_V13.csv", BASE / "submission_output_v13_tree" / "submission_v13.csv"),
    "V14": (OOF_DIR / "oof_V14.csv", BASE / "submission_output_v14_meta" / "submission_v14_cv8.5648.csv"),
    "V22": (OOF_DIR / "oof_V22.csv", BASE / "submission_output_v22_v14plus" / "submission_v22_CORRECTED.csv"),
    "V23": (OOF_DIR / "oof_V23.csv", BASE / "submission_output_v23_clean" / "submission_v23_cv8.5798_stress10.0478.csv"),
}


def mae(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean(np.abs(y - np.clip(p, 0, None))))


def load_candidates():
    names, oofs, subs = [], [], []
    ref_ids = None
    ref_y = None
    for name, (oof_path, sub_path) in CANDIDATES.items():
        if not oof_path.exists() or not sub_path.exists():
            print(f"skip {name}: missing {oof_path.exists()=} {sub_path.exists()=}")
            continue

        oof = pd.read_csv(oof_path)
        required = {"scenario_id", "scenario_step", "y_true_raw", "pred_raw"}
        if not required.issubset(oof.columns):
            print(f"skip {name}: invalid OOF columns")
            continue
        ids = oof[["scenario_id", "scenario_step"]].astype(str).agg("|".join, axis=1).to_numpy()
        y = oof["y_true_raw"].to_numpy(float)
        if ref_ids is None:
            ref_ids = ids
            ref_y = y
        elif len(ids) != len(ref_ids) or not np.array_equal(ids, ref_ids):
            print(f"skip {name}: OOF row order/key mismatch")
            continue
        elif not np.allclose(y, ref_y):
            print(f"skip {name}: y_true mismatch")
            continue

        sub = pd.read_csv(sub_path)
        if "avg_delay_minutes_next_30m" not in sub.columns:
            print(f"skip {name}: invalid submission columns")
            continue

        names.append(name)
        oofs.append(oof["pred_raw"].to_numpy(float))
        subs.append(sub["avg_delay_minutes_next_30m"].to_numpy(float))

    if not names:
        raise RuntimeError("No valid candidates found")
    return names, ref_y, np.vstack(oofs), np.vstack(subs), pd.read_csv(SAMPLE)


def build_masks(ref_keys: np.ndarray):
    key_df = pd.Series(ref_keys).str.split("|", expand=True)
    key_df.columns = ["scenario_id", "scenario_step"]
    key_df["scenario_step"] = key_df["scenario_step"].astype(int)

    stress_ids = set(pd.read_csv(STRESS_PATH)["scenario_id"].unique())
    stress_mask = key_df["scenario_id"].isin(stress_ids).to_numpy()

    layout = pd.read_csv(TRAIN_LAYOUT)
    test_layout = set(pd.read_csv(TEST_LAYOUT)["layout_id"].unique())
    merged = key_df.merge(layout, on=["scenario_id", "scenario_step"], how="left")
    if merged["layout_id"].isna().any():
        raise ValueError("layout merge failed for existing OOF files")
    seen_mask = merged["layout_id"].isin(test_layout).to_numpy()
    unseen_mask = ~seen_mask
    return stress_mask, seen_mask, unseen_mask


def metric_pack(y, pred, masks):
    stress_mask, seen_mask, unseen_mask = masks
    seen = mae(y[seen_mask], pred[seen_mask])
    unseen = mae(y[unseen_mask], pred[unseen_mask])
    return {
        "overall_mae": mae(y, pred),
        "stress_mae": mae(y[stress_mask], pred[stress_mask]),
        "seen_mae": seen,
        "unseen_mae": unseen,
        "hybrid_mae": 0.6 * seen + 0.4 * unseen,
        "pred_mean": float(np.mean(np.clip(pred, 0, None))),
        "pred_max": float(np.max(np.clip(pred, 0, None))),
    }


def main():
    names, y, oofs, subs, sample = load_candidates()
    ref_oof = pd.read_csv(CANDIDATES[names[0]][0])
    keys = ref_oof[["scenario_id", "scenario_step"]].astype(str).agg("|".join, axis=1).to_numpy()
    masks = build_masks(keys)
    n = len(names)

    print("Candidates:")
    single_metrics = {}
    for i, name in enumerate(names):
        m = metric_pack(y, oofs[i], masks)
        single_metrics[name] = m
        print(f"  {name:8s} stress={m['stress_mae']:.6f} overall={m['overall_mae']:.6f} hybrid={m['hybrid_mae']:.6f}")

    def blend(w):
        return w @ oofs

    def objective(w):
        pred = blend(w)
        m = metric_pack(y, pred, masks)
        # Stress first. Overall/hybrid terms discourage extreme stress-only overfit.
        return m["stress_mae"] + 0.10 * m["hybrid_mae"] + 0.05 * m["overall_mae"]

    best = None
    rng = np.random.default_rng(42)
    starts = [np.ones(n) / n]
    starts.extend(rng.dirichlet(np.ones(n) * 0.5, size=80))
    bounds = [(0.0, 1.0)] * n
    cons = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
    for x0 in starts:
        res = minimize(objective, x0, method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 500, "ftol": 1e-10})
        if res.success:
            val = objective(res.x)
            if best is None or val < best[0]:
                best = (val, res.x)
    if best is None:
        raise RuntimeError("Weight optimization failed")

    weights = best[1]
    oof_pred = weights @ oofs
    test_pred = weights @ subs
    metrics = metric_pack(y, oof_pred, masks)

    out_oof = ref_oof[["scenario_id", "scenario_step", "y_true_raw"]].copy()
    out_oof["pred_raw"] = np.clip(oof_pred, 0, None)
    out_oof.to_csv(OUT_DIR / "oof_for_validation.csv", index=False)

    sub = sample.copy()
    sub["avg_delay_minutes_next_30m"] = np.clip(test_pred, 0, None)
    sub.to_csv(OUT_DIR / "submission.csv", index=False)

    summary = {
        "version": "oof_optimized_existing_models",
        "objective": "stress + 0.10*hybrid + 0.05*overall",
        "candidates": names,
        "weights": {name: float(w) for name, w in zip(names, weights) if w > 1e-4},
        "single_metrics": single_metrics,
        "metrics": metrics,
        "baseline_v5_raw": {
            "stress_mae": 10.168815217961992,
            "hybrid_mae": 9.06966714797755,
            "overall_mae": 8.727559831783976,
        },
    }
    with open(OUT_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    with open(OUT_DIR / "metric_result.json", "w") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print("\nOptimized weights:")
    for name, w in zip(names, weights):
        if w > 1e-4:
            print(f"  {name:8s} {w:.6f}")
    print("\nMetrics:")
    print(json.dumps(metrics, indent=2))
    print(f"\nSaved: {OUT_DIR}")


if __name__ == "__main__":
    main()
