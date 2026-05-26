"""
V9 internal-only LGBM stress sweep.

Uses only files under submitted_scripts:
- open (1) data
- internal_stress_scenario_ids.csv
- existing internal OOF/submission artifacts

The goal is not to trust legacy LB/stress numbers, but to create new OOF
tracks and select by the same internal validation metric.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold

from train_v8_stress_weight import make_features


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "open (1)"
OUT_DIR = ROOT / "submission_output_v9_lgb_stress_sweep"
STRESS_PATH = ROOT / "internal_stress_scenario_ids.csv"
OUT_DIR.mkdir(exist_ok=True)

BASELINE = {
    "stress_mae": 12.258472101290236,
    "hybrid_mae": 9.062095712312988,
    "overall_mae": 8.719863326028621,
}

EXISTING = {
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
    "v7_log": (
        ROOT / "submission_output_v7_log_tree" / "oof_for_validation.csv",
        ROOT / "submission_output_v7_log_tree" / "submission.csv",
    ),
}


def run_validation(oof_csv: Path, out_json: Path):
    r = subprocess.run(
        [
            sys.executable,
            str(ROOT / "local_validation_metrics.py"),
            "--preds",
            str(oof_csv),
            "--stress-scenarios",
            str(STRESS_PATH),
            "--train-layout",
            str(ROOT / "train_layout_map.csv"),
            "--test-layout",
            str(ROOT / "test_layout_ids.csv"),
            "--out-json",
            str(out_json),
        ],
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        raise RuntimeError(r.stderr or r.stdout)
    return json.loads(r.stdout)


def metric_from_arrays(scenario_ids, y_true, pred, stress_ids):
    pred = np.clip(pred, 0, None)
    mask = np.array([sid in stress_ids for sid in scenario_ids])
    return {
        "overall_mae": float(np.mean(np.abs(y_true - pred))),
        "stress_mae": float(np.mean(np.abs(y_true[mask] - pred[mask]))),
    }


def align_submission(sample, te_df, pred):
    te_reset = te_df.reset_index(drop=True)
    id_map = {row["ID"]: idx for idx, row in te_reset.iterrows()}
    ordered = np.array([pred[id_map[rid]] for rid in sample["ID"]])
    sub = sample.copy()
    sub["avg_delay_minutes_next_30m"] = ordered.clip(0)
    assert len(sub) == len(sample)
    assert sub["avg_delay_minutes_next_30m"].isna().sum() == 0
    return sub


def load_oof(path: Path):
    df = pd.read_csv(path)
    return df, df["pred_raw"].values.astype(np.float64)


def main():
    t0 = time.time()
    print("=" * 72)
    print("V9 internal-only LGBM stress sweep")
    print("=" * 72)

    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    layout_df = pd.read_csv(DATA_DIR / "layout_info.csv")
    sample = pd.read_csv(DATA_DIR / "sample_submission.csv")
    stress_ids = set(pd.read_csv(STRESS_PATH)["scenario_id"].unique())

    print("[1] Feature engineering")
    tr_df = make_features(train_df, layout_df)
    te_df = make_features(test_df, layout_df)

    excl = {"ID", "scenario_id", "layout_id", "avg_delay_minutes_next_30m", "layout_type", "__n__"}
    feat_cols = [
        c for c in tr_df.columns
        if c not in excl and not pd.api.types.is_object_dtype(tr_df[c])
    ]
    for col in feat_cols:
        if col not in te_df.columns:
            te_df[col] = 0.0
        med = tr_df[col].median()
        tr_df[col] = tr_df[col].fillna(med)
        te_df[col] = te_df[col].fillna(med)

    X = tr_df[feat_cols].values.astype(np.float32)
    X_te = te_df[feat_cols].values.astype(np.float32)
    y = tr_df["avg_delay_minutes_next_30m"].values.astype(np.float32)
    y_log = np.log1p(y)
    groups = tr_df["scenario_id"].values
    stress_mask = np.array([sid in stress_ids for sid in groups])

    print(f"  rows={len(X)} features={len(feat_cols)} stress_rows={stress_mask.sum()}")

    configs = [
        {"name": "l1_w3", "objective": "regression_l1", "target": "raw", "weight": 3.0},
        {"name": "l1_w7", "objective": "regression_l1", "target": "raw", "weight": 7.0},
        {"name": "log_l1_w5", "objective": "regression_l1", "target": "log", "weight": 5.0},
        {"name": "q65_w5", "objective": "quantile", "alpha": 0.65, "target": "raw", "weight": 5.0},
        {"name": "q75_w5", "objective": "quantile", "alpha": 0.75, "target": "raw", "weight": 5.0},
        {"name": "q85_w5", "objective": "quantile", "alpha": 0.85, "target": "raw", "weight": 5.0},
    ]

    new_tracks = {}
    gkf = GroupKFold(n_splits=5)

    for cfg in configs:
        print(f"\n[2] Train {cfg['name']}")
        oof = np.zeros(len(X), dtype=np.float64)
        test_pred = np.zeros(len(X_te), dtype=np.float64)
        sample_w = np.ones(len(X), dtype=np.float32)
        sample_w[stress_mask] = cfg["weight"]

        for fold, (tr_idx, va_idx) in enumerate(gkf.split(X, y, groups), start=1):
            y_train = y_log[tr_idx] if cfg["target"] == "log" else y[tr_idx]
            y_valid = y_log[va_idx] if cfg["target"] == "log" else y[va_idx]
            params = {
                "objective": cfg["objective"],
                "metric": "mae" if cfg["objective"] != "quantile" else "quantile",
                "learning_rate": 0.045,
                "num_leaves": 191,
                "min_child_samples": 20,
                "feature_fraction": 0.85,
                "bagging_fraction": 0.85,
                "bagging_freq": 1,
                "lambda_l1": 0.1,
                "lambda_l2": 0.2,
                "verbose": -1,
                "n_jobs": 4,
                "seed": 2026 + fold,
            }
            if cfg["objective"] == "quantile":
                params["alpha"] = cfg["alpha"]

            dtr = lgb.Dataset(X[tr_idx], y_train, weight=sample_w[tr_idx], feature_name=feat_cols)
            dva = lgb.Dataset(X[va_idx], y_valid, reference=dtr, feature_name=feat_cols)
            model = lgb.train(
                params,
                dtr,
                num_boost_round=1800,
                valid_sets=[dva],
                callbacks=[lgb.early_stopping(80, verbose=False), lgb.log_evaluation(0)],
            )
            va_pred = model.predict(X[va_idx])
            te_pred = model.predict(X_te)
            if cfg["target"] == "log":
                va_pred = np.expm1(va_pred)
                te_pred = np.expm1(te_pred)
            oof[va_idx] = np.clip(va_pred, 0, None)
            test_pred += np.clip(te_pred, 0, None) / 5
            fold_mae = float(np.mean(np.abs(y[va_idx] - oof[va_idx])))
            print(f"  fold {fold}: mae={fold_mae:.4f}")

        m = metric_from_arrays(groups, y, oof, stress_ids)
        print(f"  {cfg['name']}: stress={m['stress_mae']:.4f} overall={m['overall_mae']:.4f}")
        oof_df = pd.DataFrame({
            "scenario_id": groups,
            "scenario_step": tr_df["time_idx"].values,
            "y_true_raw": y,
            "pred_raw": oof,
        })
        oof_path = OUT_DIR / f"oof_{cfg['name']}.csv"
        sub_path = OUT_DIR / f"submission_{cfg['name']}.csv"
        oof_df.to_csv(oof_path, index=False)
        align_submission(sample, te_df, test_pred).to_csv(sub_path, index=False)
        new_tracks[cfg["name"]] = (oof_df, oof, sub_path, m)

    print("\n[3] Optimize ensemble")
    tracks = {}
    for name, (oof_path, sub_path) in EXISTING.items():
        if oof_path.exists() and sub_path.exists():
            oof_df, pred = load_oof(oof_path)
            tracks[name] = (oof_df, pred, sub_path)
    for name, (oof_df, pred, sub_path, _) in new_tracks.items():
        tracks[name] = (oof_df, pred, sub_path)

    names = list(tracks)
    base_df = tracks[names[0]][0]
    preds = np.vstack([tracks[n][1] for n in names])
    y_true = base_df["y_true_raw"].values.astype(np.float64)
    sc_ids = base_df["scenario_id"].values
    mask = np.array([sid in stress_ids for sid in sc_ids])

    def objective(w):
        p = np.dot(w, preds)
        stress = np.mean(np.abs(y_true[mask] - p[mask]))
        overall = np.mean(np.abs(y_true - p))
        return stress + 0.03 * overall

    x0 = np.ones(len(names)) / len(names)
    cons = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
    bounds = [(0.0, 1.0)] * len(names)
    res = minimize(objective, x0, method="SLSQP", bounds=bounds, constraints=[cons], options={"maxiter": 1000})
    weights = res.x if res.success else x0
    weights = np.clip(weights, 0, None)
    weights = weights / weights.sum()

    final_oof_pred = np.dot(weights, preds)
    final_oof = base_df.copy()
    final_oof["pred_raw"] = final_oof_pred.clip(0)
    final_oof_path = OUT_DIR / "oof_for_validation.csv"
    final_oof.to_csv(final_oof_path, index=False)
    metrics = run_validation(final_oof_path, OUT_DIR / "metric_result.json")

    sub_preds = []
    for name in names:
        sub_preds.append(pd.read_csv(tracks[name][2])["avg_delay_minutes_next_30m"].values.astype(np.float64))
    final_sub = sample.copy()
    final_sub["avg_delay_minutes_next_30m"] = np.dot(weights, np.vstack(sub_preds)).clip(0)
    final_sub.to_csv(OUT_DIR / "submission.csv", index=False)

    summary = {
        "version": "v9_lgb_stress_sweep_internal_only",
        "baseline": BASELINE,
        "weights": {name: float(w) for name, w in zip(names, weights)},
        "new_track_metrics": {name: m for name, (_, _, _, m) in new_tracks.items()},
        "metrics": metrics,
        "n_features": len(feat_cols),
        "elapsed_min": (time.time() - t0) / 60,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
