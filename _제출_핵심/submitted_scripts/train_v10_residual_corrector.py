"""
V10 residual corrector on verified all-folder OOF ensemble.

This uses the current best verifiable OOF blend as a base prediction, then
learns an out-of-fold residual correction with GroupKFold. It is designed to
test whether the remaining error is learnable from features, not to rely on
filename/LB guesses.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from train_v8_stress_weight import make_features


ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
DATA_DIR = BASE / "open (1)"
OUT_DIR = ROOT / "submission_output_v10_residual_corrector"
OUT_DIR.mkdir(exist_ok=True)

STRESS_PATH = BASE / "stress_scenario_ids.csv"
TRAIN_LAYOUT = BASE / ".val_tmp" / "train_layout.csv"
TEST_LAYOUT = BASE / ".val_tmp" / "test_layout.csv"

BASE_WEIGHTS = {
    "TV1": 0.250290,
    "TV4": 0.274439,
    "V12": 0.166484,
    "AG_125": 0.308787,
}

CANDIDATES = {
    "TV1": (BASE / ".val_tmp/oof_TV1.csv", BASE / "submission_output/submission.csv"),
    "TV4": (BASE / ".val_tmp/oof_TV4.csv", BASE / "submission_output_v4_tree/submission.csv"),
    "V12": (BASE / ".val_tmp/oof_V12.csv", BASE / "submission_output_v12_mse/submission_v12.csv"),
    "AG_125": (
        BASE / "Antigravity스마트창고/eval_oof_1.25x.csv",
        BASE / "Antigravity스마트창고/sub_LB_Aggressive_1.25x.csv",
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
            str(TRAIN_LAYOUT),
            "--test-layout",
            str(TEST_LAYOUT),
            "--out-json",
            str(out_json),
        ],
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        raise RuntimeError(r.stderr or r.stdout)
    return json.loads(r.stdout)


def align_test_features(te_df: pd.DataFrame, sample: pd.DataFrame, cols):
    id_map = {row["ID"]: i for i, row in te_df.reset_index(drop=True).iterrows()}
    idx = [id_map[rid] for rid in sample["ID"]]
    return te_df.iloc[idx][cols].reset_index(drop=True)


def main():
    t0 = time.time()
    print("=" * 72)
    print("V10 residual corrector")
    print("=" * 72)

    sample = pd.read_csv(DATA_DIR / "sample_submission.csv")
    oof_ref = None
    pred_cols = {}
    test_cols = {}
    for name, (oof_path, sub_path) in CANDIDATES.items():
        oof = pd.read_csv(oof_path)
        if oof_ref is None:
            oof_ref = oof[["scenario_id", "scenario_step", "y_true_raw"]].copy()
        else:
            keys = ["scenario_id", "scenario_step", "y_true_raw"]
            if not oof_ref[keys].equals(oof[keys]):
                raise ValueError(f"OOF key mismatch: {name}")
        pred_cols[name] = oof["pred_raw"].values.astype(np.float32)
        test_cols[name] = pd.read_csv(sub_path)["avg_delay_minutes_next_30m"].values.astype(np.float32)

    wsum = sum(BASE_WEIGHTS.values())
    weights = {k: v / wsum for k, v in BASE_WEIGHTS.items()}
    base_oof = sum(weights[k] * pred_cols[k] for k in weights)
    base_test = sum(weights[k] * test_cols[k] for k in weights)
    y = oof_ref["y_true_raw"].values.astype(np.float32)
    residual = y - np.clip(base_oof, 0, None)

    print("[1] Feature engineering")
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    layout_df = pd.read_csv(DATA_DIR / "layout_info.csv")
    tr_df = make_features(train_df, layout_df)
    te_df = make_features(test_df, layout_df)

    tr_df["scenario_step"] = tr_df["time_idx"] + 1
    feat_keyed = oof_ref[["scenario_id", "scenario_step"]].merge(
        tr_df,
        on=["scenario_id", "scenario_step"],
        how="left",
        validate="one_to_one",
    )
    if feat_keyed["ID"].isna().any():
        raise RuntimeError("failed to align train features to OOF rows")

    excl = {"ID", "scenario_id", "layout_id", "avg_delay_minutes_next_30m", "layout_type", "__n__"}
    feat_cols = [
        c for c in tr_df.columns
        if c not in excl and not pd.api.types.is_object_dtype(tr_df[c])
    ]
    for col in feat_cols:
        if col not in te_df.columns:
            te_df[col] = 0.0
        med = feat_keyed[col].median()
        feat_keyed[col] = feat_keyed[col].fillna(med)
        te_df[col] = te_df[col].fillna(med)

    X = feat_keyed[feat_cols].astype(np.float32).reset_index(drop=True)
    X_te = align_test_features(te_df, sample, feat_cols).astype(np.float32)
    for name in weights:
        X[f"pred_{name}"] = pred_cols[name]
        X_te[f"pred_{name}"] = test_cols[name]
    pred_stack = np.vstack([pred_cols[n] for n in weights]).T
    test_stack = np.vstack([test_cols[n] for n in weights]).T
    X["pred_base"] = base_oof
    X["pred_std"] = pred_stack.std(axis=1)
    X["pred_max"] = pred_stack.max(axis=1)
    X_te["pred_base"] = base_test
    X_te["pred_std"] = test_stack.std(axis=1)
    X_te["pred_max"] = test_stack.max(axis=1)

    X_np = X.values.astype(np.float32)
    X_te_np = X_te.values.astype(np.float32)
    groups = oof_ref["scenario_id"].values

    print(f"  rows={len(X_np)} features={X_np.shape[1]}")
    corr_oof = np.zeros(len(X_np), dtype=np.float32)
    corr_test = np.zeros(len(X_te_np), dtype=np.float32)
    gkf = GroupKFold(n_splits=5)
    params = {
        "objective": "regression_l1",
        "metric": "mae",
        "learning_rate": 0.035,
        "num_leaves": 127,
        "min_child_samples": 30,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l1": 0.5,
        "lambda_l2": 1.0,
        "verbose": -1,
        "n_jobs": 4,
        "seed": 20260422,
    }

    print("[2] Residual OOF training")
    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X_np, residual, groups), start=1):
        dtr = lgb.Dataset(X_np[tr_idx], residual[tr_idx], feature_name=list(X.columns))
        dva = lgb.Dataset(X_np[va_idx], residual[va_idx], reference=dtr, feature_name=list(X.columns))
        model = lgb.train(
            params,
            dtr,
            num_boost_round=1200,
            valid_sets=[dva],
            callbacks=[lgb.early_stopping(80, verbose=False), lgb.log_evaluation(0)],
        )
        corr_oof[va_idx] = model.predict(X_np[va_idx]).astype(np.float32)
        corr_test += model.predict(X_te_np).astype(np.float32) / 5
        pred_fold = np.clip(base_oof[va_idx] + corr_oof[va_idx], 0, None)
        print(f"  fold {fold}: corrected_mae={np.mean(np.abs(y[va_idx] - pred_fold)):.4f}")

    print("[3] Gamma search")
    stress_ids = set(pd.read_csv(STRESS_PATH)["scenario_id"].unique())
    stress_mask = oof_ref["scenario_id"].isin(stress_ids).values
    best = None
    rows = []
    for gamma in np.arange(0.0, 2.05, 0.05):
        pred = np.clip(base_oof + gamma * corr_oof, 0, None)
        overall = float(np.mean(np.abs(y - pred)))
        stress = float(np.mean(np.abs(y[stress_mask] - pred[stress_mask])))
        rows.append({"gamma": float(gamma), "overall_mae": overall, "stress_mae": stress})
        score = stress + 0.03 * overall
        if best is None or score < best[0]:
            best = (score, gamma, pred)
    gamma = float(best[1])
    print(f"  best_gamma={gamma:.2f}")

    out_oof = oof_ref.copy()
    out_oof["pred_raw"] = best[2]
    out_oof.to_csv(OUT_DIR / "oof_for_validation.csv", index=False)
    metrics = run_validation(OUT_DIR / "oof_for_validation.csv", OUT_DIR / "metric_result.json")

    sub = sample.copy()
    sub["avg_delay_minutes_next_30m"] = np.clip(base_test + gamma * corr_test, 0, None)
    sub.to_csv(OUT_DIR / "submission.csv", index=False)

    summary = {
        "version": "v10_residual_corrector",
        "base_weights": weights,
        "best_gamma": gamma,
        "gamma_search": rows,
        "metrics": metrics,
        "elapsed_min": (time.time() - t0) / 60,
        "n_features": int(X_np.shape[1]),
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
