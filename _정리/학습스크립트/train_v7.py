"""
Smart Warehouse V7 - V1 피처 + 리드 피처 + 시나리오 집계 + XGBoost
목표: LB < 10.0 (V1 대비 확실한 개선)

핵심:
1. 올바른 SEQ_COLS + fillna(0) (V1 수준)
2. 시나리오 집계 피처 (mean/max/std/min) - 시나리오 간 변동 포착
3. 리드 피처 (lead1/lead2) - 테스트셋에서 미래 타임스텝 피처 사용 가능
4. XGBoost 추가 (V1 대비 모델 다양성 향상)
5. V6 실패 원인 제거: onset/expanding-mean 피처 없음, onset 없음
6. 4모델 × 4시드 = 16 앙상블
"""
from __future__ import annotations

import copy, json, logging, random, warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from catboost import CatBoostRegressor

DATA_DIR   = Path("./open (1)")
OUTPUT_DIR = Path("./submission_output_v7")
OUTPUT_DIR.mkdir(exist_ok=True)

SEED        = 42
FINAL_SEEDS = [42, 123, 456, 789]
N_ITERS_LGB = 600
N_ITERS_XGB = 600
N_ITERS_CAT = 700

SEQ_COLS = [
    "order_inflow_15m", "unique_sku_15m", "robot_active", "robot_idle",
    "robot_charging", "battery_mean", "battery_std", "low_battery_ratio",
    "charge_queue_length", "avg_charge_wait", "congestion_score",
    "max_zone_density", "blocked_path_15m", "near_collision_15m",
    "fault_count_15m", "avg_recovery_time", "task_reassign_15m",
    "replenishment_overlap", "pack_utilization", "loading_dock_util",
    "staging_area_util", "label_print_queue",
]

_feature_cols = None


def safe_div(a, b):
    return np.where(np.asarray(b) == 0, 0.0, np.asarray(a) / np.asarray(b))


def build_features(df, layout_df):
    df = df.copy()
    df["__n__"] = df["ID"].str.extract(r"(\d+)", expand=False).fillna("0").astype(int)
    df = df.sort_values(["scenario_id", "__n__"]).reset_index(drop=True)
    df = df.merge(layout_df, on="layout_id", how="left")

    # 시간 피처
    df["time_idx"]       = df.groupby("scenario_id").cumcount().astype(np.int16)
    df["time_frac"]      = (df["time_idx"] / 24.0).astype(np.float32)
    df["time_remaining"] = (24 - df["time_idx"]).astype(np.int16)
    df["is_early"]       = (df["time_idx"] <= 5).astype(np.int8)
    df["is_mid"]         = ((df["time_idx"] >= 6) & (df["time_idx"] <= 15)).astype(np.int8)
    df["is_late"]        = (df["time_idx"] >= 16).astype(np.int8)

    # 결측 처리 (median)
    num_cols = [c for c in df.columns
                if pd.api.types.is_numeric_dtype(df[c])
                and c not in {"avg_delay_minutes_next_30m", "__n__"}]
    for c in num_cols:
        if df[c].isna().any():
            df[c] = df[c].fillna(df[c].median())

    # 기본 비율 피처 (V1 수준)
    if {"robot_active", "robot_idle", "robot_charging"}.issubset(df.columns):
        robs = (df["robot_active"] + df["robot_idle"] + df["robot_charging"]).clip(lower=1)
        df["robot_active_share"]   = safe_div(df["robot_active"],   robs)
        df["robot_idle_share"]     = safe_div(df["robot_idle"],     robs)
        df["robot_charging_share"] = safe_div(df["robot_charging"], robs)

    if {"robot_charging", "charge_queue_length", "charger_count"}.issubset(df.columns):
        df["charge_pressure"] = safe_div(
            df["robot_charging"] + df["charge_queue_length"],
            df["charger_count"].clip(lower=1))

    if {"congestion_score", "low_battery_ratio"}.issubset(df.columns):
        df["congestion_x_lowbat"] = df["congestion_score"] * df["low_battery_ratio"]

    if "battery_mean" in df.columns:
        df["battery_below_44"] = np.clip(44.0 - df["battery_mean"], 0, None)

    if "pack_utilization" in df.columns:
        df["pack_util_sq"] = df["pack_utilization"] ** 2

    if {"order_inflow_15m", "robot_active"}.issubset(df.columns):
        df["inflow_per_robot"] = safe_div(df["order_inflow_15m"],
                                          df["robot_active"].clip(lower=1))

    if {"charge_queue_length", "avg_charge_wait"}.issubset(df.columns):
        df["queue_wait_pressure"] = df["charge_queue_length"] * df["avg_charge_wait"]

    # Layout type dummies
    if "layout_type" in df.columns:
        cats = sorted(layout_df["layout_type"].dropna().astype(str).unique().tolist())
        dummies = pd.get_dummies(
            pd.Categorical(df["layout_type"].astype(str), categories=cats),
            prefix="lt", dummy_na=False).astype(np.int8)
        df = pd.concat([df, dummies], axis=1)

    # Lag / Rolling 피처 (lag1/2, diff1, rollmean3, rollmax3, dev_roll3)
    grp     = df.groupby("scenario_id", sort=False)
    grp_key = df["scenario_id"]
    for col in SEQ_COLS:
        if col not in df.columns:
            continue
        g    = grp[col]
        lag1 = g.shift(1)
        lag2 = g.shift(2)
        df[f"{col}__lag1"]  = lag1
        df[f"{col}__lag2"]  = lag2
        df[f"{col}__diff1"] = df[col] - lag1
        rm3   = lag1.groupby(grp_key).rolling(3, min_periods=1).mean().reset_index(level=0, drop=True)
        rmax3 = lag1.groupby(grp_key).rolling(3, min_periods=1).max().reset_index(level=0, drop=True)
        df[f"{col}__rollmean3"] = rm3
        df[f"{col}__rollmax3"]  = rmax3
        df[f"{col}__dev_roll3"] = df[col] - rm3
        # Lead 피처 (미래 타임스텝 피처 — 테스트 전체 제공)
        df[f"{col}__lead1"] = g.shift(-1)
        df[f"{col}__lead2"] = g.shift(-2)

    # 시나리오 집계 피처 (핵심 혁신)
    for col in SEQ_COLS:
        if col not in df.columns:
            continue
        stats = df.groupby("scenario_id")[col].agg(["mean", "max", "std", "min"])
        stats.columns = [f"{col}__s_mean", f"{col}__s_max", f"{col}__s_std", f"{col}__s_min"]
        df = df.merge(stats, on="scenario_id", how="left")

    exclude = {"ID", "scenario_id", "layout_id", "avg_delay_minutes_next_30m",
               "layout_type", "__n__"}
    feat_cols = [c for c in df.columns
                 if c not in exclude and not pd.api.types.is_object_dtype(df[c])]
    return df[feat_cols].astype(np.float32), feat_cols


def get_features(df, layout_df, is_fit=False):
    global _feature_cols
    feat, cols = build_features(df, layout_df)
    if is_fit:
        _feature_cols = cols
    elif _feature_cols:
        feat = feat.reindex(columns=_feature_cols, fill_value=0.0)
    return feat.fillna(0.0)


def get_logger():
    logger = logging.getLogger("v7")
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("[%(asctime)s] %(levelname)s %(message)s")
    sh  = logging.StreamHandler()
    sh.setFormatter(fmt)
    fh  = logging.FileHandler(OUTPUT_DIR / "log.txt", mode="w")
    fh.setFormatter(fmt)
    logger.addHandler(sh)
    logger.addHandler(fh)
    return logger


MODELS = [
    {
        "name": "lgbm_raw", "family": "lgbm", "transform": "none",
        "params": {
            "objective": "mae", "n_estimators": N_ITERS_LGB, "learning_rate": 0.03,
            "num_leaves": 96, "min_child_samples": 80, "subsample": 0.9,
            "colsample_bytree": 0.85, "reg_alpha": 0.1, "reg_lambda": 1.5,
            "verbosity": -1, "n_jobs": -1,
        },
    },
    {
        "name": "lgbm_log", "family": "lgbm", "transform": "log1p",
        "params": {
            "objective": "huber", "alpha": 0.9, "n_estimators": N_ITERS_LGB, "learning_rate": 0.03,
            "num_leaves": 128, "min_child_samples": 60, "subsample": 0.9,
            "colsample_bytree": 0.85, "reg_alpha": 0.05, "reg_lambda": 1.0,
            "verbosity": -1, "n_jobs": -1,
        },
    },
    {
        "name": "xgb_raw", "family": "xgb", "transform": "none",
        "params": {
            "objective": "reg:absoluteerror", "n_estimators": N_ITERS_XGB, "learning_rate": 0.03,
            "max_depth": 8, "min_child_weight": 6, "subsample": 0.9,
            "colsample_bytree": 0.85, "reg_alpha": 0.05, "reg_lambda": 1.5,
            "tree_method": "hist", "verbosity": 0, "n_jobs": -1,
        },
    },
    {
        "name": "catboost_log", "family": "catboost", "transform": "log1p",
        "params": {
            "loss_function": "MAE", "iterations": N_ITERS_CAT, "learning_rate": 0.03,
            "depth": 8, "l2_leaf_reg": 5.0, "bootstrap_type": "Bernoulli",
            "subsample": 0.9, "verbose": False, "allow_writing_files": False,
        },
    },
]


def fwd(y, t):
    return np.log1p(np.clip(y, 0, None)) if t == "log1p" else np.asarray(y, dtype=float)


def bwd(y, t):
    return np.expm1(y) if t == "log1p" else np.asarray(y, dtype=float)


def make_weights(y):
    w = np.ones(len(y), dtype=np.float32)
    q90, q95, q99 = np.quantile(y, [0.90, 0.95, 0.99])
    w += 0.15 * (y >= q90) + 0.30 * (y >= q95) + 0.60 * (y >= q99)
    return w


def main():
    logger = get_logger()
    logger.info("=" * 72)
    logger.info("Smart Warehouse V7 - V1 + Lead 피처 + 시나리오 집계 + XGBoost")
    logger.info("=" * 72)

    logger.info("Loading data...")
    train_df  = pd.read_csv(DATA_DIR / "train.csv")
    test_df   = pd.read_csv(DATA_DIR / "test.csv")
    layout_df = pd.read_csv(DATA_DIR / "layout_info.csv")
    sample    = pd.read_csv(DATA_DIR / "sample_submission.csv")

    logger.info("Building features...")
    X_train = get_features(train_df, layout_df, is_fit=True)
    X_test  = get_features(test_df,  layout_df, is_fit=False)
    logger.info(f"Features: {X_train.shape[1]} cols")
    logger.info(f"Train: {X_train.shape[0]} rows | Test: {X_test.shape[0]} rows")

    y_train = train_df["avg_delay_minutes_next_30m"].values.astype(np.float32)
    sw      = make_weights(y_train)
    X_np    = X_train.values
    Xt_np   = X_test.values

    logger.info(f"Training {len(MODELS)} models × {len(FINAL_SEEDS)} seeds = {len(MODELS)*len(FINAL_SEEDS)} total")

    all_preds = []
    for seed in FINAL_SEEDS:
        seed_preds = []
        for spec in MODELS:
            params    = copy.deepcopy(spec["params"])
            transform = spec["transform"]
            if spec["family"] == "lgbm":
                params["random_state"] = seed
                model = LGBMRegressor(**params)
                model.fit(X_np, fwd(y_train, transform), sample_weight=sw)
            elif spec["family"] == "xgb":
                params["random_state"] = seed
                model = XGBRegressor(**params)
                model.fit(X_np, fwd(y_train, transform), sample_weight=sw)
            else:
                params["random_seed"] = seed
                model = CatBoostRegressor(**params)
                model.fit(X_np, fwd(y_train, transform),
                          sample_weight=sw.astype(float), verbose=False)
            pred = np.clip(bwd(model.predict(Xt_np), transform), 0, None)
            seed_preds.append(pred)

        seed_ens = np.mean(seed_preds, axis=0)
        logger.info(
            f"  seed={seed}: mean={seed_ens.mean():.2f} "
            f"std={seed_ens.std():.2f} max={seed_ens.max():.2f}"
        )
        all_preds.append(seed_ens)

    final_pred = np.mean(all_preds, axis=0)
    logger.info(
        f"\nEnsemble: min={final_pred.min():.2f} max={final_pred.max():.2f} "
        f"mean={final_pred.mean():.2f} std={final_pred.std():.2f}"
    )

    sub = sample.copy()
    sub["avg_delay_minutes_next_30m"] = final_pred
    sub.to_csv(OUTPUT_DIR / "submission.csv", index=False)

    with open(OUTPUT_DIR / "summary.json", "w") as f:
        json.dump({
            "features": int(X_train.shape[1]),
            "seeds": FINAL_SEEDS,
            "models": [m["name"] for m in MODELS],
            "pred_min":  float(final_pred.min()),
            "pred_max":  float(final_pred.max()),
            "pred_mean": float(final_pred.mean()),
            "pred_std":  float(final_pred.std()),
        }, f, indent=2)

    logger.info(f"Saved → {OUTPUT_DIR}/submission.csv")
    logger.info("DONE!")


if __name__ == "__main__":
    random.seed(SEED)
    np.random.seed(SEED)
    main()
