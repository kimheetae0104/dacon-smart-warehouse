"""
V11 tail uplift corrector.

Base: v10 residual-corrected OOF/submission.
Goal: reduce leaderboard proxy by correcting systematic high-tail
underprediction only when an OOF-trained classifier marks a row as high risk.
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
OUT_DIR = ROOT / "submission_output_v11_tail_uplift"
OUT_DIR.mkdir(exist_ok=True)

BASE_OOF = ROOT / "submission_output_v10_residual_corrector" / "oof_for_validation.csv"
BASE_SUB = ROOT / "submission_output_v10_residual_corrector" / "submission.csv"
STRESS_PATH = BASE / "stress_scenario_ids.csv"
TRAIN_LAYOUT = BASE / ".val_tmp" / "train_layout.csv"
TEST_LAYOUT = BASE / ".val_tmp" / "test_layout.csv"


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


def align_test(te_df, sample, cols):
    id_map = {row["ID"]: i for i, row in te_df.reset_index(drop=True).iterrows()}
    return te_df.iloc[[id_map[rid] for rid in sample["ID"]]][cols].reset_index(drop=True)


def add_risk_features(df):
    df = df.copy()
    if {"order_inflow_15m", "pack_station_count"}.issubset(df.columns):
        df["risk_order_station"] = df["order_inflow_15m"] / df["pack_station_count"].clip(lower=1)
    if {"robot_idle", "robot_total"}.issubset(df.columns):
        df["risk_idle_inverse"] = 1.0 - df["robot_idle"] / df["robot_total"].clip(lower=1)
    if {"low_battery_ratio", "charge_queue_length"}.issubset(df.columns):
        df["risk_battery_queue"] = df["low_battery_ratio"] * np.log1p(df["charge_queue_length"])
    if {"congestion_score", "max_zone_density"}.issubset(df.columns):
        df["risk_congestion_density"] = df["congestion_score"] * df["max_zone_density"]
    if {"blocked_path_15m", "near_collision_15m", "fault_count_15m"}.issubset(df.columns):
        df["risk_event_sum"] = df["blocked_path_15m"] + df["near_collision_15m"] + df["fault_count_15m"]
    return df


def main():
    t0 = time.time()
    print("=" * 72)
    print("V11 tail uplift corrector")
    print("=" * 72)

    base_oof = pd.read_csv(BASE_OOF)
    sample = pd.read_csv(DATA_DIR / "sample_submission.csv")
    base_sub = pd.read_csv(BASE_SUB)
    y = base_oof["y_true_raw"].values.astype(np.float32)
    base_pred = base_oof["pred_raw"].values.astype(np.float32)
    base_test = base_sub["avg_delay_minutes_next_30m"].values.astype(np.float32)
    groups = base_oof["scenario_id"].values
    stress_ids = set(pd.read_csv(STRESS_PATH)["scenario_id"].unique())
    stress_mask = base_oof["scenario_id"].isin(stress_ids).values

    print("[1] Feature engineering")
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    layout_df = pd.read_csv(DATA_DIR / "layout_info.csv")
    tr_df = add_risk_features(make_features(train_df, layout_df))
    te_df = add_risk_features(make_features(test_df, layout_df))
    tr_df["scenario_step"] = tr_df["time_idx"] + 1

    keyed = base_oof[["scenario_id", "scenario_step"]].merge(
        tr_df,
        on=["scenario_id", "scenario_step"],
        how="left",
        validate="one_to_one",
    )
    if keyed["ID"].isna().any():
        raise RuntimeError("failed to align features")

    excl = {"ID", "scenario_id", "layout_id", "avg_delay_minutes_next_30m", "layout_type", "__n__"}
    feat_cols = [
        c for c in tr_df.columns
        if c not in excl and not pd.api.types.is_object_dtype(tr_df[c])
    ]
    for col in feat_cols:
        if col not in te_df.columns:
            te_df[col] = 0.0
        med = keyed[col].median()
        keyed[col] = keyed[col].fillna(med)
        te_df[col] = te_df[col].fillna(med)

    X = keyed[feat_cols].astype(np.float32).reset_index(drop=True)
    X_te = align_test(te_df, sample, feat_cols).astype(np.float32)
    residual_pos = np.clip(y - base_pred, 0, None)
    abs_err = np.abs(y - base_pred)
    q90 = float(np.quantile(y, 0.90))
    q95 = float(np.quantile(y, 0.95))
    q99 = float(np.quantile(y, 0.99))

    X["pred_base"] = base_pred
    X["pred_under_gap"] = np.clip(q95 - base_pred, 0, None)
    X["pred_tail_gap"] = np.clip(q99 - base_pred, 0, None)
    X_te["pred_base"] = base_test
    X_te["pred_under_gap"] = np.clip(q95 - base_test, 0, None)
    X_te["pred_tail_gap"] = np.clip(q99 - base_test, 0, None)

    X_np = X.values.astype(np.float32)
    X_te_np = X_te.values.astype(np.float32)
    print(f"  rows={len(X_np)} features={X_np.shape[1]} q90={q90:.2f} q95={q95:.2f} q99={q99:.2f}")

    cls_oof = np.zeros(len(X_np), dtype=np.float32)
    uplift_oof = np.zeros(len(X_np), dtype=np.float32)
    cls_test = np.zeros(len(X_te_np), dtype=np.float32)
    uplift_test = np.zeros(len(X_te_np), dtype=np.float32)

    cls_params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "learning_rate": 0.035,
        "num_leaves": 127,
        "min_child_samples": 25,
        "feature_fraction": 0.85,
        "bagging_fraction": 0.85,
        "bagging_freq": 1,
        "lambda_l1": 0.1,
        "lambda_l2": 0.5,
        "verbose": -1,
        "n_jobs": 4,
        "seed": 20260423,
    }
    reg_params = {
        "objective": "quantile",
        "alpha": 0.80,
        "metric": "quantile",
        "learning_rate": 0.035,
        "num_leaves": 127,
        "min_child_samples": 25,
        "feature_fraction": 0.85,
        "bagging_fraction": 0.85,
        "bagging_freq": 1,
        "lambda_l1": 0.2,
        "lambda_l2": 0.8,
        "verbose": -1,
        "n_jobs": 4,
        "seed": 20260424,
    }

    print("[2] OOF high-tail classifier + positive residual regressor")
    target_cls = (y >= q95).astype(np.int8)
    gkf = GroupKFold(n_splits=5)
    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X_np, y, groups), start=1):
        cls_w = np.ones(len(tr_idx), dtype=np.float32)
        cls_w[target_cls[tr_idx] == 1] = 6.0
        dtr_cls = lgb.Dataset(X_np[tr_idx], target_cls[tr_idx], weight=cls_w, feature_name=list(X.columns))
        dva_cls = lgb.Dataset(X_np[va_idx], target_cls[va_idx], feature_name=list(X.columns))
        cls = lgb.train(
            cls_params,
            dtr_cls,
            num_boost_round=1000,
            valid_sets=[dva_cls],
            callbacks=[lgb.early_stopping(80, verbose=False), lgb.log_evaluation(0)],
        )
        cls_oof[va_idx] = cls.predict(X_np[va_idx]).astype(np.float32)
        cls_test += cls.predict(X_te_np).astype(np.float32) / 5

        reg_w = np.ones(len(tr_idx), dtype=np.float32)
        reg_w[y[tr_idx] >= q90] = 4.0
        reg_w[y[tr_idx] >= q95] = 10.0
        reg_w[stress_mask[tr_idx]] *= 1.5
        dtr_reg = lgb.Dataset(X_np[tr_idx], residual_pos[tr_idx], weight=reg_w, feature_name=list(X.columns))
        dva_reg = lgb.Dataset(X_np[va_idx], residual_pos[va_idx], feature_name=list(X.columns))
        reg = lgb.train(
            reg_params,
            dtr_reg,
            num_boost_round=1200,
            valid_sets=[dva_reg],
            callbacks=[lgb.early_stopping(80, verbose=False), lgb.log_evaluation(0)],
        )
        uplift_oof[va_idx] = np.clip(reg.predict(X_np[va_idx]), 0, None).astype(np.float32)
        uplift_test += np.clip(reg.predict(X_te_np), 0, None).astype(np.float32) / 5
        print(
            f"  fold {fold}: cls_mean={cls_oof[va_idx].mean():.4f} "
            f"uplift_mean={uplift_oof[va_idx].mean():.4f}"
        )

    print("[3] Gate/gamma search")
    rows = []
    best = None
    for gate_q in np.arange(0.50, 0.96, 0.05):
        thr = float(np.quantile(cls_oof, gate_q))
        gate = (cls_oof >= thr).astype(np.float32)
        for gamma in np.arange(0.0, 1.55, 0.05):
            pred = np.clip(base_pred + gamma * gate * cls_oof * uplift_oof, 0, None)
            overall = float(np.mean(np.abs(y - pred)))
            stress = float(np.mean(np.abs(y[stress_mask] - pred[stress_mask])))
            q99_mae = float(np.mean(np.abs(y[y >= q99] - pred[y >= q99])))
            score = stress + 0.03 * overall
            row = {
                "gate_q": float(gate_q),
                "threshold": thr,
                "gamma": float(gamma),
                "overall_mae": overall,
                "stress_mae": stress,
                "q99_mae": q99_mae,
                "uplift_rows": int(gate.sum()),
            }
            rows.append(row)
            if best is None or score < best[0]:
                best = (score, row, pred)

    best_row = best[1]
    print(f"  best={best_row}")
    final_oof = base_oof.copy()
    final_oof["pred_raw"] = best[2]
    final_oof.to_csv(OUT_DIR / "oof_for_validation.csv", index=False)
    metrics = run_validation(OUT_DIR / "oof_for_validation.csv", OUT_DIR / "metric_result.json")

    test_gate_thr = best_row["threshold"]
    test_gate = (cls_test >= test_gate_thr).astype(np.float32)
    test_pred = np.clip(base_test + best_row["gamma"] * test_gate * cls_test * uplift_test, 0, None)
    sub = sample.copy()
    sub["avg_delay_minutes_next_30m"] = test_pred
    sub.to_csv(OUT_DIR / "submission.csv", index=False)

    pd.DataFrame({
        "scenario_id": base_oof["scenario_id"],
        "scenario_step": base_oof["scenario_step"],
        "y_true_raw": y,
        "base_pred": base_pred,
        "cls_tail_p95": cls_oof,
        "uplift": uplift_oof,
        "final_pred": best[2],
    }).to_csv(OUT_DIR / "diagnostics.csv", index=False)

    summary = {
        "version": "v11_tail_uplift",
        "base_oof": str(BASE_OOF),
        "best": best_row,
        "metrics": metrics,
        "baseline_v10": {
            "overall_mae": 8.423128345882422,
            "stress_mae": 9.74962647778964,
        },
        "elapsed_min": (time.time() - t0) / 60,
        "n_features": int(X_np.shape[1]),
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / "gate_gamma_search.csv").write_text(pd.DataFrame(rows).to_csv(index=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
