"""
Smart Warehouse V6 - 목표: LB 6.0 이하

핵심 전략:
1. 올바른 SEQ_COLS (V1 22개, 실제 데이터 컬럼)
2. lag1/2만 사용 (lag3/4/EWMA 제거 - 상관 피처 누적이 예측 분산 붕괴시킴)
3. 시나리오 집계 피처 (mean/max/std/min) - 핵심 혁신
   - 테스트에서 타겟 없이 피처만으로 집계 → leakage 없음
   - 시나리오 평균 예측 시 MAE=5.15 → 이걸 피처로 포착
4. 4 모델 × 4 시드 앙상블
5. 고정 700 iterations
"""
from __future__ import annotations

import copy, json, logging, random, warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor

DATA_DIR   = Path("./open (1)")
OUTPUT_DIR = Path("./submission_output_v6")
OUTPUT_DIR.mkdir(exist_ok=True)

SEED        = 42
FINAL_SEEDS = [42, 123, 456, 789]
N_ITERS_LGB = 700
N_ITERS_CAT = 900

# 검증된 SEQ_COLS (V1과 동일, 실제 데이터에 존재하는 컬럼만)
SEQ_COLS = [
    "order_inflow_15m", "unique_sku_15m", "robot_active", "robot_idle",
    "robot_charging", "battery_mean", "battery_std", "low_battery_ratio",
    "charge_queue_length", "avg_charge_wait", "congestion_score",
    "max_zone_density", "blocked_path_15m", "near_collision_15m",
    "fault_count_15m", "avg_recovery_time", "task_reassign_15m",
    "replenishment_overlap", "pack_utilization", "loading_dock_util",
    "staging_area_util", "label_print_queue",
]
BASELINE_COLS = [
    "order_inflow_15m", "unique_sku_15m", "avg_items_per_order",
    "urgent_order_ratio", "heavy_item_ratio", "cold_chain_ratio",
    "sku_concentration", "bulk_order_ratio", "avg_trip_distance",
    "network_latency_ms", "air_quality_idx", "barcode_read_success_rate",
    "hvac_power_kw", "ambient_noise_db",
]

_layout_type_cats = None
_feature_cols     = None


def safe_div(a, b):
    return np.where(np.asarray(b) == 0, 0.0, np.asarray(a) / np.asarray(b))


def build_features(df, layout_df, is_fit=False):
    global _layout_type_cats
    df = df.copy()
    df["__n__"] = df["ID"].str.extract(r"(\d+)", expand=False).fillna("0").astype(int)
    df = df.sort_values(["scenario_id", "__n__"]).reset_index(drop=True)
    df = df.merge(layout_df, on="layout_id", how="left")

    grp_key = df["scenario_id"]
    grp     = df.groupby("scenario_id", sort=False)

    # ── 시간 피처 ────────────────────────────────────
    df["time_idx"]       = grp.cumcount().astype(np.int16)
    df["time_frac"]      = (df["time_idx"] / 24.0).astype(np.float32)
    df["time_remaining"] = (24 - df["time_idx"]).astype(np.int16)
    df["is_early"]       = (df["time_idx"] <= 5).astype(np.int8)
    df["is_mid"]         = ((df["time_idx"] >= 6) & (df["time_idx"] <= 15)).astype(np.int8)
    df["is_late"]        = (df["time_idx"] >= 16).astype(np.int8)

    # ── 결측 처리 ────────────────────────────────────
    num_cols = [c for c in df.columns
                if pd.api.types.is_numeric_dtype(df[c])
                and c not in {"avg_delay_minutes_next_30m", "__n__"}]
    for c in num_cols:
        if df[c].isna().any():
            df[c] = df[c].fillna(df[c].median())

    # ── 레이아웃 밀도 / 비율 피처 ────────────────────
    def add_ratio(name, a, b):
        if a in df.columns and b in df.columns:
            df[name] = safe_div(df[a], df[b].clip(lower=1e-6))

    if {"floor_area_sqm", "ceiling_height_m"}.issubset(df.columns):
        df["warehouse_volume"] = df["floor_area_sqm"] * df["ceiling_height_m"]
    if {"intersection_count", "floor_area_sqm"}.issubset(df.columns):
        df["intersection_density"] = safe_div(df["intersection_count"], df["floor_area_sqm"])
    if {"pack_station_count", "floor_area_sqm"}.issubset(df.columns):
        df["pack_station_density"] = safe_div(df["pack_station_count"], df["floor_area_sqm"])

    if {"robot_active", "robot_idle", "robot_charging"}.issubset(df.columns):
        robs = (df["robot_active"] + df["robot_idle"] + df["robot_charging"]).clip(lower=1)
        df["robot_active_share"]   = safe_div(df["robot_active"],   robs)
        df["robot_idle_share"]     = safe_div(df["robot_idle"],     robs)
        df["robot_charging_share"] = safe_div(df["robot_charging"], robs)
        df["charging_to_active"]   = safe_div(df["robot_charging"], df["robot_active"].clip(lower=1))
        df["idle_to_active"]       = safe_div(df["robot_idle"],     df["robot_active"].clip(lower=1))

    add_ratio("inflow_per_robot",         "order_inflow_15m",   "robot_total")
    add_ratio("inflow_per_pack",          "order_inflow_15m",   "pack_station_count")
    add_ratio("charge_queue_per_charger", "charge_queue_length","charger_count")
    add_ratio("charging_per_charger",     "robot_charging",     "charger_count")
    add_ratio("congestion_per_width",     "congestion_score",   "aisle_width_avg")
    add_ratio("fault_per_active",         "fault_count_15m",    "robot_active")
    add_ratio("blocked_per_active",       "blocked_path_15m",   "robot_active")
    add_ratio("congestion_per_active",    "congestion_score",   "robot_active")
    add_ratio("label_per_pack",           "label_print_queue",  "pack_station_count")

    if {"robot_charging", "charge_queue_length", "charger_count"}.issubset(df.columns):
        df["charge_pressure"] = safe_div(
            df["robot_charging"] + df["charge_queue_length"],
            df["charger_count"].clip(lower=1))
    if {"congestion_score", "low_battery_ratio"}.issubset(df.columns):
        df["congestion_x_lowbat"] = df["congestion_score"] * df["low_battery_ratio"]
    if {"charge_queue_length", "avg_charge_wait"}.issubset(df.columns):
        df["queue_wait_pressure"] = df["charge_queue_length"] * df["avg_charge_wait"]
    if {"near_collision_15m", "blocked_path_15m"}.issubset(df.columns):
        df["collision_x_blocked"] = df["near_collision_15m"] * df["blocked_path_15m"]
    if {"avg_recovery_time", "fault_count_15m"}.issubset(df.columns):
        df["recovery_x_fault"] = df["avg_recovery_time"] * df["fault_count_15m"]
    if "battery_mean" in df.columns:
        df["battery_below_44"] = np.clip(44.0 - df["battery_mean"], 0, None)
    if "pack_utilization" in df.columns:
        df["pack_util_sq"] = df["pack_utilization"] ** 2
    if "loading_dock_util" in df.columns:
        df["dock_util_sq"] = df["loading_dock_util"] ** 2

    # ── 시작 감지 피처 ────────────────────────────────
    def add_onset(col, prefix):
        if col not in df.columns:
            return
        pos = df[col].fillna(0).gt(0)
        t = df["time_idx"].where(pos).astype(float)
        first = t.groupby(grp_key).transform(lambda s: s.ffill().cummin())
        prev_pos = pos.groupby(grp_key).shift(1, fill_value=False)
        df[f"{prefix}_ever"]         = first.notna().astype(np.int8)
        df[f"{prefix}_start_idx"]    = first.fillna(-1).astype(np.float32)
        df[f"{prefix}_started_now"]  = (pos & ~prev_pos).astype(np.int8)
        df[f"{prefix}_started_early"]= (first <= 5).fillna(False).astype(np.int8)
        df[f"{prefix}_steps_since"]  = np.where(
            first.notna(), (df["time_idx"] - first).astype(float), -1.0
        ).astype(np.float32)

    add_onset("robot_charging",      "charging")
    add_onset("charge_queue_length", "queue")

    # ── Lag/Rolling 피처 (lag1/2만 - lag3/4 제거) ────
    for col in SEQ_COLS:
        if col not in df.columns:
            continue
        g    = grp[col]
        lag1 = g.shift(1)
        lag2 = g.shift(2)
        df[f"{col}__lag1"]  = lag1
        df[f"{col}__lag2"]  = lag2
        df[f"{col}__diff1"] = df[col] - lag1
        lg    = lag1.groupby(grp_key)
        rm3   = lg.rolling(3, min_periods=1).mean().reset_index(level=0, drop=True)
        rmax3 = lg.rolling(3, min_periods=1).max().reset_index(level=0, drop=True)
        df[f"{col}__rollmean3"] = rm3
        df[f"{col}__rollmax3"]  = rmax3
        df[f"{col}__dev_roll3"] = df[col] - rm3

    # ── Expanding mean ────────────────────────────────
    for col in BASELINE_COLS:
        if col not in df.columns:
            continue
        prev     = grp[col].shift(1)
        exp_mean = prev.groupby(grp_key).expanding(1).mean().reset_index(level=0, drop=True)
        df[f"{col}__expmean"]   = exp_mean
        df[f"{col}__delta_exp"] = df[col] - exp_mean

    # ── 시나리오 집계 피처 (핵심 혁신) ─────────────────
    # 시나리오 전체 25개 타임스텝의 피처 집계
    # 테스트에서도 타겟 없이 피처만으로 가능 → leakage 없음
    scen_agg_cols = SEQ_COLS + [
        "order_inflow_15m", "robot_utilization", "avg_trip_distance",
        "manual_override_ratio", "wms_response_time_ms", "scanner_error_rate",
    ]
    for col in scen_agg_cols:
        if col not in df.columns:
            continue
        stats = df.groupby("scenario_id")[col].agg(["mean", "max", "std", "min"])
        stats.columns = [f"{col}__s_mean", f"{col}__s_max",
                         f"{col}__s_std",  f"{col}__s_min"]
        df = df.merge(stats, on="scenario_id", how="left")

    # 시나리오 집계에서 파생된 압력 지표
    if "order_inflow_15m__s_mean" in df.columns and "robot_active__s_mean" in df.columns:
        df["s_inflow_per_robot"] = safe_div(
            df["order_inflow_15m__s_mean"],
            df["robot_active__s_mean"].clip(lower=1))
    if "congestion_score__s_mean" in df.columns and "low_battery_ratio__s_mean" in df.columns:
        df["s_congestion_x_lowbat"] = (
            df["congestion_score__s_mean"] * df["low_battery_ratio__s_mean"])
    if "charge_queue_length__s_mean" in df.columns and "robot_charging__s_mean" in df.columns:
        df["s_charge_pressure"] = (
            df["charge_queue_length__s_mean"] + df["robot_charging__s_mean"])

    # ── 레이아웃 타입 One-Hot ──────────────────────────
    if "layout_type" in df.columns:
        if is_fit:
            _layout_type_cats = sorted(
                layout_df["layout_type"].dropna().astype(str).unique().tolist())
        cats = _layout_type_cats or sorted(
            df["layout_type"].dropna().astype(str).unique().tolist())
        dummies = pd.get_dummies(
            pd.Categorical(df["layout_type"].astype(str), categories=cats),
            prefix="lt", dummy_na=False).astype(np.int8)
        df = pd.concat([df, dummies], axis=1)

    exclude = {"ID", "scenario_id", "layout_id", "avg_delay_minutes_next_30m",
               "layout_type", "__n__"}
    feat_cols = [c for c in df.columns
                 if c not in exclude and not pd.api.types.is_object_dtype(df[c])]
    return df[feat_cols].astype(np.float32), feat_cols


def get_features(df, layout_df, is_fit=False):
    global _feature_cols
    feat, cols = build_features(df, layout_df, is_fit=is_fit)
    if is_fit:
        _feature_cols = cols
    elif _feature_cols:
        feat = feat.reindex(columns=_feature_cols, fill_value=0.0)
    return feat.fillna(0.0)  # V1과 동일: NaN→0 (분산 붕괴 방지)


def get_logger():
    logger = logging.getLogger("v6")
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
        "name": "lgbm_raw", "family": "lgbm", "transform": "none", "weight": 0.25,
        "params": {
            "objective": "mae", "n_estimators": N_ITERS_LGB, "learning_rate": 0.03,
            "num_leaves": 96, "min_child_samples": 80, "subsample": 0.9,
            "colsample_bytree": 0.85, "reg_alpha": 0.1, "reg_lambda": 1.5,
            "verbosity": -1, "n_jobs": -1,
        },
    },
    {
        "name": "lgbm_log", "family": "lgbm", "transform": "log1p", "weight": 0.25,
        "params": {
            "objective": "huber", "alpha": 0.9, "n_estimators": N_ITERS_LGB, "learning_rate": 0.03,
            "num_leaves": 128, "min_child_samples": 60, "subsample": 0.9,
            "colsample_bytree": 0.85, "reg_alpha": 0.05, "reg_lambda": 1.0,
            "verbosity": -1, "n_jobs": -1,
        },
    },
    {
        "name": "lgbm_huber_raw", "family": "lgbm", "transform": "none", "weight": 0.25,
        "params": {
            "objective": "huber", "alpha": 0.9, "n_estimators": N_ITERS_LGB, "learning_rate": 0.03,
            "num_leaves": 80, "min_child_samples": 100, "subsample": 0.85,
            "colsample_bytree": 0.80, "reg_alpha": 0.2, "reg_lambda": 2.0,
            "verbosity": -1, "n_jobs": -1,
        },
    },
    {
        "name": "catboost_log", "family": "catboost", "transform": "log1p", "weight": 0.25,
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
    logger.info("Smart Warehouse V6 - V1 피처 + 시나리오 집계 (목표 LB < 6.0)")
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
            "n_iters_lgb": N_ITERS_LGB,
            "n_iters_cat": N_ITERS_CAT,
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
