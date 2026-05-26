"""
Smart Warehouse - V5 (올바른 피처 + 고정 iteration, V1 방식)

V4 발견: early stopping이 항상 iter=1-100에서 조기 종료 (skewed target + distribution shift)
V1 방식: early stopping 없이 고정 iteration으로 학습 → LB=10.40

V5 전략:
1. train_v4.py의 537개 올바른 피처 (V1 SEQ_COLS 22개 + lag3/4/EWMA/cummax)
2. 고정 iteration 700 (early stopping 없음, V1과 동일)
3. 4 seeds 앙상블 (42, 123, 456, 789)
4. XGBoost 제거
5. 샘플 가중치 (V1과 동일)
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
OUTPUT_DIR = Path("./submission_output_v5")
OUTPUT_DIR.mkdir(exist_ok=True)

SEED        = 42
FINAL_SEEDS = [42, 123, 456, 789]
N_ITERS     = 700   # fixed, no early stopping

SEQ_COLS = [
    "order_inflow_15m", "unique_sku_15m", "robot_active", "robot_idle",
    "robot_charging", "battery_mean", "battery_std", "low_battery_ratio",
    "charge_queue_length", "avg_charge_wait", "congestion_score",
    "max_zone_density", "blocked_path_15m", "near_collision_15m",
    "fault_count_15m", "avg_recovery_time", "task_reassign_15m",
    "replenishment_overlap", "pack_utilization", "loading_dock_util",
    "staging_area_util", "label_print_queue",
]
EWMA_COLS = [
    "order_inflow_15m", "robot_active", "robot_idle", "robot_charging",
    "charge_queue_length", "congestion_score", "battery_mean", "avg_charge_wait",
]
CUMMAX_COLS = [
    "order_inflow_15m", "charge_queue_length", "congestion_score",
    "max_zone_density", "robot_active", "fault_count_15m",
]
BASELINE_COLS = [
    "order_inflow_15m", "unique_sku_15m", "avg_items_per_order", "urgent_order_ratio",
    "heavy_item_ratio", "cold_chain_ratio", "sku_concentration", "bulk_order_ratio",
    "avg_trip_distance", "network_latency_ms", "air_quality_idx",
    "barcode_read_success_rate", "hvac_power_kw", "ambient_noise_db",
    "inventory_turnover_rate", "safety_score_monthly", "scanner_error_rate",
    "wms_response_time_ms", "backorder_ratio",
]

_layout_type_cats = None
_feature_cols     = None


def safe_div(a, b, fill=0.0):
    return np.where(np.asarray(b) == 0, fill, np.asarray(a) / np.asarray(b))


def build_features(df, layout_df, is_fit=False):
    global _layout_type_cats
    df = df.copy()
    df["__id_num__"] = df["ID"].str.extract(r"(\d+)", expand=False).fillna("0").astype(int)
    df = df.sort_values(["scenario_id", "__id_num__"]).reset_index(drop=True)
    df = df.merge(layout_df, on="layout_id", how="left")

    grp_key = df["scenario_id"]
    grp     = df.groupby("scenario_id", sort=False)

    df["time_idx"]       = grp.cumcount().astype(np.int16)
    df["time_frac"]      = (df["time_idx"] / 24.0).astype(np.float32)
    df["time_remaining"] = (24 - df["time_idx"]).astype(np.int16)
    df["time_idx_sq"]    = (df["time_frac"] ** 2).astype(np.float32)
    df["is_early"]       = (df["time_idx"] <= 5).astype(np.int8)
    df["is_mid"]         = ((df["time_idx"] >= 6) & (df["time_idx"] <= 15)).astype(np.int8)
    df["is_late"]        = (df["time_idx"] >= 16).astype(np.int8)

    orig_num = [c for c in df.columns
                if pd.api.types.is_numeric_dtype(df[c])
                and c not in {"avg_delay_minutes_next_30m", "__id_num__"}]
    for col in orig_num:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    if {"floor_area_sqm", "ceiling_height_m"}.issubset(df.columns):
        df["warehouse_volume"] = df["floor_area_sqm"] * df["ceiling_height_m"]
    if {"intersection_count", "floor_area_sqm"}.issubset(df.columns):
        df["intersection_density"] = safe_div(df["intersection_count"], df["floor_area_sqm"])
    if {"pack_station_count", "floor_area_sqm"}.issubset(df.columns):
        df["pack_station_density"] = safe_div(df["pack_station_count"], df["floor_area_sqm"])
    if {"charger_count", "floor_area_sqm"}.issubset(df.columns):
        df["charger_density"] = safe_div(df["charger_count"], df["floor_area_sqm"])
    if {"robot_total", "floor_area_sqm"}.issubset(df.columns):
        df["robot_density"] = safe_div(df["robot_total"], df["floor_area_sqm"])
    if {"intersection_count", "aisle_width_avg"}.issubset(df.columns):
        df["movement_friction"] = safe_div(df["intersection_count"], df["aisle_width_avg"])

    if {"robot_active", "robot_idle", "robot_charging"}.issubset(df.columns):
        robot_obs = (df["robot_active"] + df["robot_idle"] + df["robot_charging"]).clip(lower=1)
        df["robot_active_share"]   = safe_div(df["robot_active"],   robot_obs)
        df["robot_idle_share"]     = safe_div(df["robot_idle"],     robot_obs)
        df["robot_charging_share"] = safe_div(df["robot_charging"], robot_obs)
        df["charging_to_active"]   = safe_div(df["robot_charging"], df["robot_active"].clip(lower=1))
        df["idle_to_active"]       = safe_div(df["robot_idle"],     df["robot_active"].clip(lower=1))

    def add_ratio(name, a, b):
        if a in df.columns and b in df.columns:
            df[name] = safe_div(df[a], df[b].clip(lower=1e-6))

    add_ratio("inflow_per_robot",         "order_inflow_15m",   "robot_total")
    add_ratio("inflow_per_pack",          "order_inflow_15m",   "pack_station_count")
    add_ratio("charge_queue_per_charger", "charge_queue_length","charger_count")
    add_ratio("charging_per_charger",     "robot_charging",     "charger_count")
    add_ratio("congestion_per_width",     "congestion_score",   "aisle_width_avg")
    add_ratio("density_per_width",        "max_zone_density",   "aisle_width_avg")
    add_ratio("fault_per_active",         "fault_count_15m",    "robot_active")
    add_ratio("collision_per_active",     "near_collision_15m", "robot_active")
    add_ratio("blocked_per_active",       "blocked_path_15m",   "robot_active")
    add_ratio("congestion_per_active",    "congestion_score",   "robot_active")
    add_ratio("label_per_pack",           "label_print_queue",  "pack_station_count")
    add_ratio("active_per_intersection",  "robot_active",       "intersection_count")

    if {"robot_charging", "charge_queue_length", "charger_count"}.issubset(df.columns):
        df["charge_pressure"] = safe_div(
            df["robot_charging"] + df["charge_queue_length"],
            df["charger_count"].clip(lower=1)
        )
    if {"order_inflow_15m", "avg_trip_distance"}.issubset(df.columns):
        df["trip_load"] = df["order_inflow_15m"] * df["avg_trip_distance"]
        if "robot_total" in df.columns:
            df["trip_load_per_robot"] = safe_div(df["trip_load"], df["robot_total"].clip(lower=1))
    if {"congestion_score", "low_battery_ratio"}.issubset(df.columns):
        df["congestion_x_lowbat"] = df["congestion_score"] * df["low_battery_ratio"]
    if {"charge_queue_length", "avg_charge_wait"}.issubset(df.columns):
        df["queue_wait_pressure"] = df["charge_queue_length"] * df["avg_charge_wait"]
    if {"loading_dock_util", "pack_utilization"}.issubset(df.columns):
        df["dock_pack_pressure"] = df["loading_dock_util"] * df["pack_utilization"]
    if {"near_collision_15m", "blocked_path_15m"}.issubset(df.columns):
        df["collision_x_blocked"] = df["near_collision_15m"] * df["blocked_path_15m"]
    if {"avg_recovery_time", "fault_count_15m"}.issubset(df.columns):
        df["recovery_x_fault"] = df["avg_recovery_time"] * df["fault_count_15m"]
    if "charge_pressure" in df.columns and "congestion_score" in df.columns:
        df["charge_x_congestion"] = df["charge_pressure"] * df["congestion_score"]
    if "battery_mean" in df.columns:
        df["battery_below_44"] = np.clip(44.0 - df["battery_mean"], 0, None)
    if "pack_utilization" in df.columns:
        df["pack_util_sq"] = df["pack_utilization"] ** 2
    if "loading_dock_util" in df.columns:
        df["dock_util_sq"] = df["loading_dock_util"] ** 2

    def add_onset(col, prefix):
        if col not in df.columns:
            return
        pos = df[col].fillna(0).gt(0)
        t = df["time_idx"].where(pos).astype(float)
        first = t.groupby(grp_key).transform(lambda s: s.ffill().cummin())
        prev_pos = pos.groupby(grp_key).shift(1, fill_value=False)
        df[f"{prefix}_ever"]          = first.notna().astype(np.int8)
        df[f"{prefix}_start_idx"]     = first.fillna(-1).astype(np.float32)
        df[f"{prefix}_started_now"]   = (pos & ~prev_pos).astype(np.int8)
        df[f"{prefix}_started_early"] = (first <= 5).fillna(False).astype(np.int8)
        df[f"{prefix}_steps_since"]   = np.where(
            first.notna(), (df["time_idx"] - first).astype(float), -1.0
        ).astype(np.float32)

    add_onset("robot_charging",      "charging")
    add_onset("charge_queue_length", "queue")
    add_onset("congestion_score",    "congestion")
    add_onset("fault_count_15m",     "fault")

    for col in SEQ_COLS:
        if col not in df.columns:
            continue
        g    = grp[col]
        lag1 = g.shift(1)
        lag2 = g.shift(2)
        lag3 = g.shift(3)
        lag4 = g.shift(4)
        df[f"{col}__lag1"]  = lag1
        df[f"{col}__lag2"]  = lag2
        df[f"{col}__lag3"]  = lag3
        df[f"{col}__lag4"]  = lag4
        df[f"{col}__diff1"] = df[col] - lag1
        df[f"{col}__diff2"] = lag1 - lag2

        lg    = lag1.groupby(grp_key)
        rm3   = lg.rolling(3, min_periods=1).mean().reset_index(level=0, drop=True)
        rmax3 = lg.rolling(3, min_periods=1).max().reset_index(level=0, drop=True)
        rstd3 = lg.rolling(3, min_periods=1).std().reset_index(level=0, drop=True)
        rm5   = lg.rolling(5, min_periods=1).mean().reset_index(level=0, drop=True)
        rmax5 = lg.rolling(5, min_periods=1).max().reset_index(level=0, drop=True)

        df[f"{col}__rollmean3"] = rm3
        df[f"{col}__rollmax3"]  = rmax3
        df[f"{col}__rollstd3"]  = rstd3
        df[f"{col}__rollmean5"] = rm5
        df[f"{col}__rollmax5"]  = rmax5
        df[f"{col}__dev_roll3"] = df[col] - rm3
        df[f"{col}__dev_roll5"] = df[col] - rm5

    for col in EWMA_COLS:
        if col not in df.columns:
            continue
        prev = grp[col].shift(1)
        for span in [3, 7]:
            ew = prev.groupby(grp_key).transform(
                lambda s: s.ewm(span=span, min_periods=1).mean()
            )
            df[f"{col}__ewma{span}"]     = ew
            df[f"{col}__dev_ewma{span}"] = df[col] - ew

    for col in CUMMAX_COLS:
        if col not in df.columns:
            continue
        prev = grp[col].shift(1)
        cm = prev.groupby(grp_key).transform(lambda s: s.expanding(1).max())
        df[f"{col}__cummax"] = cm
        df[f"{col}__above_cummax"] = (df[col] > cm).astype(np.int8)

    for col in BASELINE_COLS:
        if col not in df.columns:
            continue
        prev     = grp[col].shift(1)
        exp_mean = prev.groupby(grp_key).expanding(1).mean().reset_index(level=0, drop=True)
        df[f"{col}__expmean"]   = exp_mean
        df[f"{col}__delta_exp"] = df[col] - exp_mean

    if "layout_type" in df.columns:
        if is_fit:
            _layout_type_cats = sorted(
                layout_df["layout_type"].dropna().astype(str).unique().tolist()
            )
        cats = _layout_type_cats or sorted(
            df["layout_type"].dropna().astype(str).unique().tolist()
        )
        dummies = pd.get_dummies(
            pd.Categorical(df["layout_type"].astype(str), categories=cats),
            prefix="lt", dummy_na=False,
        ).astype(np.int8)
        df = pd.concat([df, dummies], axis=1)

    exclude = {"ID", "scenario_id", "layout_id", "avg_delay_minutes_next_30m",
               "layout_type", "__id_num__"}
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
    return feat


def get_logger():
    logger = logging.getLogger("v5")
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
            "objective": "mae", "n_estimators": N_ITERS, "learning_rate": 0.03,
            "num_leaves": 96, "min_child_samples": 80, "subsample": 0.9,
            "subsample_freq": 1, "colsample_bytree": 0.85,
            "reg_alpha": 0.1, "reg_lambda": 1.5,
            "verbosity": -1, "n_jobs": -1,
        },
    },
    {
        "name": "lgbm_log", "family": "lgbm", "transform": "log1p", "weight": 0.25,
        "params": {
            "objective": "huber", "alpha": 0.9, "n_estimators": N_ITERS, "learning_rate": 0.03,
            "num_leaves": 128, "min_child_samples": 60, "subsample": 0.9,
            "subsample_freq": 1, "colsample_bytree": 0.85,
            "reg_alpha": 0.05, "reg_lambda": 1.0,
            "verbosity": -1, "n_jobs": -1,
        },
    },
    {
        "name": "lgbm_huber_raw", "family": "lgbm", "transform": "none", "weight": 0.25,
        "params": {
            "objective": "huber", "alpha": 0.9, "n_estimators": N_ITERS, "learning_rate": 0.03,
            "num_leaves": 80, "min_child_samples": 100, "subsample": 0.85,
            "subsample_freq": 1, "colsample_bytree": 0.80,
            "reg_alpha": 0.2, "reg_lambda": 2.0,
            "verbosity": -1, "n_jobs": -1,
        },
    },
    {
        "name": "catboost_log", "family": "catboost", "transform": "log1p", "weight": 0.25,
        "params": {
            "loss_function": "MAE", "iterations": N_ITERS, "learning_rate": 0.03,
            "depth": 8, "l2_leaf_reg": 5.0, "bootstrap_type": "Bernoulli",
            "subsample": 0.9, "verbose": False, "allow_writing_files": False,
        },
    },
]


def fwd(y, transform):
    if transform == "log1p":
        return np.log1p(np.clip(y, 0, None))
    return np.asarray(y, dtype=float)


def bwd(y, transform):
    if transform == "log1p":
        return np.expm1(y)
    return np.asarray(y, dtype=float)


def make_weights(y):
    w = np.ones(len(y), dtype=np.float32)
    q90, q95, q99 = np.quantile(y, [0.90, 0.95, 0.99])
    w += 0.15 * (y >= q90)
    w += 0.30 * (y >= q95)
    w += 0.60 * (y >= q99)
    return w


def main():
    logger = get_logger()
    logger.info("=" * 72)
    logger.info(f"Smart Warehouse V5 - 올바른 피처 + 고정 {N_ITERS} iterations")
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

    y_train = train_df["avg_delay_minutes_next_30m"].values.astype(np.float32)
    sw_full = make_weights(y_train)

    X_np = X_train.values
    Xt_np = X_test.values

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
                model.fit(X_np, fwd(y_train, transform), sample_weight=sw_full)
            else:
                params["random_seed"] = seed
                model = CatBoostRegressor(**params)
                model.fit(X_np, fwd(y_train, transform),
                          sample_weight=sw_full.astype(float), verbose=False)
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

    summary = {
        "features": int(X_train.shape[1]),
        "n_iters":  N_ITERS,
        "seeds":    FINAL_SEEDS,
        "pred_min":  float(final_pred.min()),
        "pred_max":  float(final_pred.max()),
        "pred_mean": float(final_pred.mean()),
        "pred_std":  float(final_pred.std()),
    }
    with open(OUTPUT_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    logger.info(f"Saved → {OUTPUT_DIR}/submission.csv")
    logger.info("DONE!")


if __name__ == "__main__":
    random.seed(SEED)
    np.random.seed(SEED)
    main()
