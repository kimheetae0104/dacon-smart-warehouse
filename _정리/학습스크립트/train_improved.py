"""
Smart Warehouse - Improved Pipeline (10.2 기반 개선)
개선점:
1. Seed 앙상블 (42, 123, 456) - 분산 감소
2. Lag3, Lag4 추가 - 더 긴 의존성 포착
3. EWMA 피처 (span 3, 7) - 지수가중 이동평균
4. Rolling Std/Diff2 피처 - 변동성 포착
5. 시나리오 내 누적 통계 (scenario_max_so_far 등)
6. 하이퍼파라미터 미세 조정 (learning_rate 0.02, 더 많은 반복)
"""

from __future__ import annotations

import copy, json, logging, random, warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from lightgbm import LGBMRegressor, early_stopping as lgb_es
from xgboost import XGBRegressor
from xgboost.callback import EarlyStopping as XGBEarlyStopping
from catboost import CatBoostRegressor

# ============ 경로 설정 ============
DATA_DIR = Path("./open (1)")
OUTPUT_DIR = Path("./submission_output_improved")
OUTPUT_DIR.mkdir(exist_ok=True)
(OUTPUT_DIR / "model").mkdir(exist_ok=True)

SEED = 42
FINAL_SEEDS = [42, 123, 456]   # 최종 모델 3개 seed 앙상블
EARLY_STOP = 80

# ============ 유틸 ============

def set_seed(seed):
    random.seed(seed); np.random.seed(seed)

def get_logger(name="improved"):
    logger = logging.getLogger(name)
    if logger.handlers: return logger
    logger.setLevel(logging.INFO)
    h = logging.StreamHandler()
    h.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s %(message)s"))
    logger.addHandler(h)
    logger.propagate = False
    return logger

def safe_div(a, b):
    b2 = pd.Series(b, dtype="float64").replace(0, np.nan)
    return (pd.Series(a, dtype="float64") / b2).replace([np.inf, -np.inf], np.nan)

def mae(a, b):
    return float(np.mean(np.abs(np.asarray(a, float) - np.asarray(b, float))))

def hybrid_score(s, u, sw=0.6, uw=0.4):
    return float(sw*s + uw*u)

def normalize_weights(ws):
    w = np.asarray(ws, float); t = w.sum()
    return (w / t).tolist() if t > 0 else [1/len(w)]*len(w)

def transform_target(y, name):
    y = np.asarray(y, float)
    return np.log1p(np.clip(y, 0, None)) if name == "log1p" else y

def inverse_transform_target(y, name):
    y = np.asarray(y, float)
    return np.expm1(y) if name == "log1p" else y

def build_sample_weight(y, time_idx, cfg):
    sw_cfg = cfg.get("sample_weight", {})
    if not sw_cfg.get("enabled", False):
        return np.ones(len(y), np.float32)
    y = np.asarray(y, float)
    w = np.ones(len(y), np.float32)
    q90, q95, q99 = np.quantile(y, [0.90, 0.95, 0.99])
    w += sw_cfg.get("q90_bonus", 0) * (y >= q90)
    w += sw_cfg.get("q95_bonus", 0) * (y >= q95)
    w += sw_cfg.get("q99_bonus", 0) * (y >= q99)
    if time_idx is not None:
        t = np.asarray(time_idx, float)
        w += sw_cfg.get("late_time_alpha", 0) * (t / max(t.max(), 1))
    return w.astype(np.float32)

def save_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f: json.dump(obj, f, indent=2)

# ============ CV Fold 생성 ============

def make_seen_layout_folds(train_df, test_df, n_splits=3):  # 5→3 for speed
    shared = set(train_df["layout_id"].unique()) & set(test_df["layout_id"].unique())
    rows = train_df[train_df["layout_id"].isin(shared)][["layout_id","scenario_id"]].drop_duplicates()
    rng = np.random.default_rng(SEED)
    fold_map = {}
    for _, grp in rows.groupby("layout_id"):
        scs = grp["scenario_id"].tolist(); rng.shuffle(scs)
        for i, s in enumerate(scs): fold_map[s] = i % n_splits
    folds = []
    for fi in range(n_splits):
        vm = train_df["scenario_id"].map(fold_map).eq(fi).fillna(False).to_numpy()
        if vm.sum() > 0:
            folds.append((np.where(~vm)[0], np.where(vm)[0]))
    return folds

def make_unseen_layout_folds(train_df, n_splits=3):  # 5→3 for speed
    stats = train_df.groupby("layout_id")["avg_delay_minutes_next_30m"].mean().reset_index()
    stats["bin"] = pd.qcut(stats["avg_delay_minutes_next_30m"].rank(method="first"),
                           q=min(n_splits, len(stats)), labels=False, duplicates="drop")
    rng = np.random.default_rng(SEED)
    assign = {}
    for _, grp in stats.groupby("bin"):
        ls = grp["layout_id"].tolist(); rng.shuffle(ls)
        for i, lid in enumerate(ls): assign[lid] = i % n_splits
    folds = []
    for fi in range(n_splits):
        vm = train_df["layout_id"].map(assign).eq(fi).to_numpy()
        if vm.sum() > 0:
            folds.append((np.where(~vm)[0], np.where(vm)[0]))
    return folds

# ============ 피처 엔지니어링 (개선) ============

SEQ_COLS = [
    "order_inflow_15m","unique_sku_15m","robot_active","robot_idle","robot_charging",
    "battery_mean","battery_std","low_battery_ratio","charge_queue_length","avg_charge_wait",
    "congestion_score","max_zone_density","blocked_path_15m","near_collision_15m",
    "fault_count_15m","avg_recovery_time","task_reassign_15m","replenishment_overlap",
    "pack_utilization","loading_dock_util","staging_area_util","label_print_queue",
]
BASELINE_COLS = [
    "order_inflow_15m","unique_sku_15m","avg_items_per_order","urgent_order_ratio",
    "heavy_item_ratio","cold_chain_ratio","sku_concentration","bulk_order_ratio",
    "avg_trip_distance","network_latency_ms","air_quality_idx","barcode_read_success_rate",
    "hvac_power_kw","ambient_noise_db","inventory_turnover_rate","safety_score_monthly",
    "scanner_error_rate","wms_response_time_ms","backorder_ratio",
]
DYN_COLS = [
    "battery_mean","low_battery_ratio","robot_charging","charge_queue_length","avg_charge_wait",
    "congestion_score","max_zone_density","blocked_path_15m","near_collision_15m",
    "fault_count_15m","avg_recovery_time","task_reassign_15m","replenishment_overlap",
    "pack_utilization","loading_dock_util","staging_area_util",
]
# EWMA 적용 대상 (핵심 동적 피처)
EWMA_COLS = [
    "order_inflow_15m","congestion_score","battery_mean","low_battery_ratio",
    "charge_queue_length","robot_active","pack_utilization","fault_count_15m",
]
# 시나리오 누적 최대/최소 추적 대상
CUMMAX_COLS = [
    "congestion_score","fault_count_15m","near_collision_15m","charge_queue_length",
    "blocked_path_15m","avg_recovery_time",
]

_layout_type_cats = None

def build_features(df, layout_df, is_fit=False):
    global _layout_type_cats
    df = df.copy()
    df["__id_num__"] = df["ID"].str.extract(r"(\d+)", expand=False).fillna("0").astype(int)
    df = df.sort_values(["scenario_id","__id_num__"]).reset_index(drop=True)
    df = df.merge(layout_df, on="layout_id", how="left")

    grp_key = df["scenario_id"]
    grp = df.groupby("scenario_id", sort=False)

    # ── 시간 피처 ──────────────────────────────────
    df["time_idx"] = grp.cumcount().astype(np.int16)
    df["time_frac"] = (df["time_idx"] / 24.0).astype(np.float32)
    df["time_remaining"] = (24 - df["time_idx"]).astype(np.int16)
    df["time_idx_sq"] = (df["time_frac"] ** 2).astype(np.float32)
    df["is_early"] = (df["time_idx"] <= 5).astype(np.int8)
    df["is_mid"]   = ((df["time_idx"] >= 6) & (df["time_idx"] <= 15)).astype(np.int8)
    df["is_late"]  = (df["time_idx"] >= 16).astype(np.int8)

    # ── 결측 지시자 ────────────────────────────────
    exclude_raw = {"avg_delay_minutes_next_30m","ID","scenario_id","__id_num__"}
    orig_num = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c not in exclude_raw]
    for col in orig_num:
        if df[col].isna().any():
            df[f"{col}__miss"] = df[col].isna().astype(np.int8)
    dyn = [c for c in DYN_COLS if c in df.columns]
    df["n_missing_total"] = df[orig_num].isna().sum(axis=1).astype(np.int16)
    df["n_missing_dyn"]   = df[dyn].isna().sum(axis=1).astype(np.int16) if dyn else 0
    df["missing_ratio"]   = (df["n_missing_total"] / max(len(orig_num), 1)).astype(np.float32)

    # NaN 채우기
    for col in orig_num:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    # ── 레이아웃 밀도 피처 (10.2 동일) ────────────
    def add_r(name, a, b):
        if a in df.columns and b in df.columns:
            df[name] = safe_div(df[a], df[b])

    if {"floor_area_sqm","ceiling_height_m"}.issubset(df.columns):
        df["warehouse_volume"] = (df["floor_area_sqm"] * df["ceiling_height_m"]).astype(float)
    add_r("intersection_density",   "intersection_count", "floor_area_sqm")
    add_r("pack_station_density",   "pack_station_count", "floor_area_sqm")
    add_r("charger_density",        "charger_count",      "floor_area_sqm")
    add_r("robot_density_layout",   "robot_total",        "floor_area_sqm")
    add_r("movement_friction",      "intersection_count", "aisle_width_avg")
    if {"layout_compactness","zone_dispersion"}.issubset(df.columns):
        df["compactness_x_dispersion"] = (df["layout_compactness"] * df["zone_dispersion"]).astype(float)
    if {"one_way_ratio","intersection_count","aisle_width_avg"}.issubset(df.columns):
        df["one_way_friction"] = (df["one_way_ratio"] * safe_div(df["intersection_count"], df["aisle_width_avg"])).astype(float)

    # ── 로봇 상태 비율 ──────────────────────────────
    if {"robot_active","robot_idle","robot_charging"}.issubset(df.columns):
        total_st = df["robot_active"] + df["robot_idle"] + df["robot_charging"]
        df["robot_total_state"]   = total_st
        df["robot_total_gap"]     = total_st - df["robot_total"]
        df["robot_active_share"]  = safe_div(df["robot_active"],   total_st)
        df["robot_idle_share"]    = safe_div(df["robot_idle"],     total_st)
        df["robot_charging_share"]= safe_div(df["robot_charging"], total_st)
        df["charging_to_active"]  = safe_div(df["robot_charging"], df["robot_active"])
        df["idle_to_active"]      = safe_div(df["robot_idle"],     df["robot_active"])

    # ── 비율 피처 ──────────────────────────────────
    add_r("inflow_per_robot",        "order_inflow_15m",   "robot_total")
    add_r("inflow_per_pack",         "order_inflow_15m",   "pack_station_count")
    add_r("inflow_per_charger",      "order_inflow_15m",   "charger_count")
    add_r("inflow_per_sqm",          "order_inflow_15m",   "floor_area_sqm")
    add_r("sku_per_robot",           "unique_sku_15m",     "robot_total")
    add_r("sku_per_pack",            "unique_sku_15m",     "pack_station_count")
    add_r("charge_queue_per_charger","charge_queue_length","charger_count")
    add_r("charging_per_charger",    "robot_charging",     "charger_count")
    add_r("congestion_per_width",    "congestion_score",   "aisle_width_avg")
    add_r("density_per_width",       "max_zone_density",   "aisle_width_avg")
    add_r("dock_pressure",           "order_inflow_15m",   "staff_on_floor")
    add_r("label_per_pack",          "label_print_queue",  "pack_station_count")
    add_r("active_per_intersection", "robot_active",       "intersection_count")
    add_r("congestion_per_active",   "congestion_score",   "robot_active")
    add_r("fault_per_active",        "fault_count_15m",    "robot_active")
    add_r("collision_per_active",    "near_collision_15m", "robot_active")
    add_r("blocked_per_active",      "blocked_path_15m",   "robot_active")
    add_r("pack_per_robot",          "pack_station_count", "robot_total")
    add_r("charger_per_robot",       "charger_count",      "robot_total")

    # ── 복합 압력 피처 ─────────────────────────────
    if {"robot_charging","charge_queue_length","charger_count"}.issubset(df.columns):
        df["charge_pressure"] = safe_div(df["robot_charging"]+df["charge_queue_length"], df["charger_count"])
    if {"order_inflow_15m","avg_package_weight_kg"}.issubset(df.columns):
        df["demand_mass"] = (df["order_inflow_15m"] * df["avg_package_weight_kg"]).astype(float)
        if "robot_total" in df.columns:
            df["demand_mass_per_robot"] = safe_div(df["demand_mass"], df["robot_total"])
    if {"order_inflow_15m","avg_trip_distance"}.issubset(df.columns):
        df["trip_load"] = (df["order_inflow_15m"] * df["avg_trip_distance"]).astype(float)
        if "robot_total" in df.columns:
            df["trip_load_per_robot"] = safe_div(df["trip_load"], df["robot_total"])
    if {"order_inflow_15m","unique_sku_15m"}.issubset(df.columns):
        df["complexity_load"] = (df["order_inflow_15m"] * df["unique_sku_15m"]).astype(float)
        if "pack_station_count" in df.columns:
            df["complexity_per_pack"] = safe_div(df["complexity_load"], df["pack_station_count"])
    if {"congestion_score","low_battery_ratio"}.issubset(df.columns):
        df["congestion_x_lowbat"]  = (df["congestion_score"] * df["low_battery_ratio"]).astype(float)
    if {"low_battery_ratio","robot_active"}.issubset(df.columns):
        df["battery_pressure"]     = (df["low_battery_ratio"] * df["robot_active"]).astype(float)
    if {"charge_queue_length","avg_charge_wait"}.issubset(df.columns):
        df["queue_wait_pressure"]  = (df["charge_queue_length"] * df["avg_charge_wait"]).astype(float)
    if {"loading_dock_util","pack_utilization"}.issubset(df.columns):
        df["dock_pack_pressure"]   = (df["loading_dock_util"] * df["pack_utilization"]).astype(float)
    if {"staging_area_util","pack_utilization"}.issubset(df.columns):
        df["staging_pack_pressure"]= (df["staging_area_util"] * df["pack_utilization"]).astype(float)
    if {"avg_recovery_time","fault_count_15m"}.issubset(df.columns):
        df["recovery_x_fault"]     = (df["avg_recovery_time"] * df["fault_count_15m"]).astype(float)
    if {"near_collision_15m","blocked_path_15m"}.issubset(df.columns):
        df["collision_x_blocked"]  = (df["near_collision_15m"] * df["blocked_path_15m"]).astype(float)
    if "charge_pressure" in df.columns:
        if "congestion_score" in df.columns:
            df["charge_x_congestion"] = (df["charge_pressure"] * df["congestion_score"]).astype(float)
        df["charge_pressure_above_136"] = np.clip(df["charge_pressure"] - 1.36, 0, None).astype(float)
    if "battery_mean" in df.columns:
        df["battery_below_44"]    = np.clip(44.0 - df["battery_mean"], 0, None).astype(float)
    if "pack_utilization" in df.columns:
        df["pack_util_sq"]        = df["pack_utilization"].astype(float) ** 2
    if "loading_dock_util" in df.columns:
        df["dock_util_sq"]        = df["loading_dock_util"].astype(float) ** 2
    if "staging_area_util" in df.columns:
        df["staging_util_sq"]     = df["staging_area_util"].astype(float) ** 2

    # ── 시작 감지 피처 ─────────────────────────────
    def add_onset(col, prefix):
        if col not in df.columns: return
        pos = df[col].fillna(0).gt(0)
        t = df["time_idx"].where(pos).astype(float)
        first = t.groupby(grp_key).transform(lambda s: s.ffill().cummin())
        prev  = pos.groupby(grp_key).shift(1, fill_value=False)
        df[f"{prefix}_ever"]        = first.notna().astype(np.int8)
        df[f"{prefix}_start_idx"]   = first.fillna(-1).astype(np.float32)
        df[f"{prefix}_started_now"] = (pos & ~prev).astype(np.int8)
        df[f"{prefix}_early"]       = (first <= 5).fillna(False).astype(np.int8)
        df[f"{prefix}_steps_since"] = np.where(first.notna(), df["time_idx"]-first, -1.0).astype(np.float32)

    add_onset("robot_charging",     "charging")
    add_onset("charge_queue_length","queue")

    # ── Lag 1,2,3,4 + Diff 1,2 (개선: lag3/4 추가) ───
    for col in SEQ_COLS:
        if col not in df.columns: continue
        g = grp[col]
        lag1 = g.shift(1); lag2 = g.shift(2)
        lag3 = g.shift(3); lag4 = g.shift(4)
        df[f"{col}__lag1"] = lag1
        df[f"{col}__lag2"] = lag2
        df[f"{col}__lag3"] = lag3   # ← NEW
        df[f"{col}__lag4"] = lag4   # ← NEW
        df[f"{col}__diff1"] = df[col] - lag1
        df[f"{col}__diff2"] = lag1 - lag2   # ← NEW (2차 차분)

        lg = lag1.groupby(grp_key)
        # Rolling mean/max (window=3)
        rm3  = lg.rolling(3, min_periods=1).mean().reset_index(level=0, drop=True)
        rmax3= lg.rolling(3, min_periods=1).max().reset_index(level=0, drop=True)
        rstd3= lg.rolling(3, min_periods=1).std().reset_index(level=0, drop=True)  # ← NEW
        # Rolling mean/max (window=5) ← NEW
        rm5  = lg.rolling(5, min_periods=1).mean().reset_index(level=0, drop=True)
        rmax5= lg.rolling(5, min_periods=1).max().reset_index(level=0, drop=True)

        df[f"{col}__rollmean3_prev"] = rm3
        df[f"{col}__rollmax3_prev"]  = rmax3
        df[f"{col}__rollstd3_prev"]  = rstd3   # ← NEW
        df[f"{col}__rollmean5_prev"] = rm5     # ← NEW
        df[f"{col}__rollmax5_prev"]  = rmax5   # ← NEW
        df[f"{col}__dev_roll3"]      = df[col] - rm3
        df[f"{col}__dev_roll5"]      = df[col] - rm5   # ← NEW

    # ── Expanding mean ─────────────────────────────
    for col in BASELINE_COLS:
        if col not in df.columns: continue
        prev = grp[col].shift(1)
        exp_mean = prev.groupby(grp_key).expanding(1).mean().reset_index(level=0, drop=True)
        df[f"{col}__expmean"]      = exp_mean
        df[f"{col}__delta_exp"]    = df[col] - exp_mean

    # ── EWMA 피처 (span 3, 7) ← NEW ───────────────
    for col in EWMA_COLS:
        if col not in df.columns: continue
        prev = grp[col].shift(1)
        for span in [3, 7]:
            ewma = (prev.groupby(grp_key)
                    .transform(lambda s: s.ewm(span=span, min_periods=1).mean()))
            df[f"{col}__ewma{span}"]     = ewma
            df[f"{col}__dev_ewma{span}"] = df[col] - ewma   # ← NEW: 현재값 - EWMA

    # ── 시나리오 누적 최대/최소 (현재까지의 max) ← NEW ──
    for col in CUMMAX_COLS:
        if col not in df.columns: continue
        prev = grp[col].shift(1)
        df[f"{col}__cummax_so_far"] = (prev.groupby(grp_key)
                                       .transform(lambda s: s.expanding(1).max()))
        df[f"{col}__above_cummax"]  = (df[col] > df[f"{col}__cummax_so_far"]).astype(np.int8)

    # ── Layout type one-hot ───────────────────────
    if "layout_type" in df.columns:
        if is_fit:
            _layout_type_cats = sorted(layout_df["layout_type"].dropna().astype(str).unique().tolist())
        cats = _layout_type_cats or sorted(df["layout_type"].dropna().astype(str).unique().tolist())
        dummies = pd.get_dummies(
            pd.Categorical(df["layout_type"].astype(str), categories=cats),
            prefix="lt", dummy_na=False
        ).astype(np.int8)
        df = pd.concat([df, dummies], axis=1)

    # ── 피처 선택 ─────────────────────────────────
    exclude = {"ID","scenario_id","layout_id","avg_delay_minutes_next_30m",
               "layout_type","__id_num__"}
    feat_cols = [c for c in df.columns if c not in exclude
                 and not pd.api.types.is_object_dtype(df[c])]
    feat = df[feat_cols].astype(np.float32)
    return feat, feat_cols

_feature_cols = None

def get_features(df, layout_df, is_fit=False):
    global _feature_cols
    feat, cols = build_features(df, layout_df, is_fit=is_fit)
    if is_fit:
        _feature_cols = cols
    elif _feature_cols:
        feat = feat.reindex(columns=_feature_cols, fill_value=0.0)
    return feat

# ============ 모델 설정 ============

MODELS = [
    {
        "name": "lgbm_raw", "family": "lgbm", "transform": "none", "weight": 0.30,
        "params": {
            "objective": "mae", "n_estimators": 700, "learning_rate": 0.03,
            "num_leaves": 96, "min_child_samples": 80, "subsample": 0.9,
            "subsample_freq": 1, "colsample_bytree": 0.85,
            "reg_alpha": 0.1, "reg_lambda": 1.5,
            "verbosity": -1, "n_jobs": -1,
        }
    },
    {
        "name": "lgbm_log", "family": "lgbm", "transform": "log1p", "weight": 0.25,
        "params": {
            "objective": "huber", "alpha": 0.9, "n_estimators": 700, "learning_rate": 0.03,
            "num_leaves": 128, "min_child_samples": 60, "subsample": 0.9,
            "subsample_freq": 1, "colsample_bytree": 0.85,
            "reg_alpha": 0.05, "reg_lambda": 1.0,
            "verbosity": -1, "n_jobs": -1,
        }
    },
    {
        "name": "lgbm_huber_raw", "family": "lgbm", "transform": "none", "weight": 0.20,
        "params": {
            "objective": "huber", "alpha": 0.9, "n_estimators": 700, "learning_rate": 0.03,
            "num_leaves": 80, "min_child_samples": 100, "subsample": 0.85,
            "subsample_freq": 1, "colsample_bytree": 0.80,
            "reg_alpha": 0.2, "reg_lambda": 2.0,
            "verbosity": -1, "n_jobs": -1,
        }
    },
    {
        "name": "catboost_log", "family": "catboost", "transform": "log1p", "weight": 0.25,
        "params": {
            "loss_function": "MAE", "iterations": 900, "learning_rate": 0.03,
            "depth": 8, "l2_leaf_reg": 5.0, "bootstrap_type": "Bernoulli",
            "subsample": 0.9, "verbose": False, "allow_writing_files": False,
        }
    },
]

TRAINING_CFG = {
    "clip_prediction_min": 0.0,
    "early_stopping": {"enabled": True, "rounds": EARLY_STOP},
    "sample_weight": {
        "enabled": True,
        "q90_bonus": 0.15, "q95_bonus": 0.30, "q99_bonus": 0.60,
        "late_time_alpha": 0.08,
    },
}

# ============ 단일 모델 학습 ============

def fit_model(spec, X_tr, y_tr, sw, X_va=None, y_va=None, seed=None):
    params = {**spec["params"]}
    if seed is not None:
        if spec["family"] == "lgbm":   params["random_state"] = seed
        elif spec["family"] == "xgb":  params["random_state"] = seed
        elif spec["family"] == "catboost": params["random_seed"] = seed

    fwd  = lambda y: transform_target(y, spec["transform"])
    bwd  = lambda y: inverse_transform_target(y, spec["transform"])

    y_tr_t = fwd(y_tr)
    y_va_t = fwd(y_va) if y_va is not None else None
    best_iter = None

    if spec["family"] == "lgbm":
        model = LGBMRegressor(**params)
        cbs = []
        fit_kw = {"sample_weight": sw}
        if X_va is not None:
            fit_kw["eval_set"] = [(X_va, y_va_t)]
            fit_kw["eval_metric"] = "mae"
            cbs.append(lgb_es(EARLY_STOP, verbose=False))
        if cbs: fit_kw["callbacks"] = cbs
        model.fit(X_tr, y_tr_t, **fit_kw)
        best_iter = getattr(model, "best_iteration_", None)

    elif spec["family"] == "xgb":
        model = XGBRegressor(**params)
        fit_kw = {"sample_weight": sw, "verbose": False}
        if X_va is not None:
            model.set_params(callbacks=[XGBEarlyStopping(rounds=EARLY_STOP, save_best=True, maximize=False)])
            fit_kw["eval_set"] = [(X_va, y_va_t)]
        model.fit(X_tr, y_tr_t, **fit_kw)
        if X_va is not None:
            model.set_params(callbacks=None)
            best_iter = getattr(model, "best_iteration", 0) + 1

    else:  # catboost
        model = CatBoostRegressor(**params)
        fit_kw = {"sample_weight": sw.astype(float), "verbose": False}
        if X_va is not None:
            fit_kw.update({"eval_set": (X_va, y_va_t), "use_best_model": True,
                           "early_stopping_rounds": EARLY_STOP})
        model.fit(X_tr, y_tr_t, **fit_kw)
        try: best_iter = model.get_best_iteration() + 1
        except: pass

    return model, bwd, best_iter

# ============ CV (Seen + Unseen) ============

def run_cv(train_df, test_df, X, y, logger):
    seen_folds   = make_seen_layout_folds(train_df, test_df)
    unseen_folds = make_unseen_layout_folds(train_df)
    logger.info(f"Seen folds: {len(seen_folds)}, Unseen folds: {len(unseen_folds)}")

    results = {"splits": {}, "hybrid_scores": {}, "recommended_iters": {}, "auto_weights": {}}
    best_iter_all = {m["name"]: [] for m in MODELS}

    for split_name, folds in [("seen", seen_folds), ("unseen", unseen_folds)]:
        logger.info(f"\n[{split_name.upper()} LAYOUT CV]")
        oof = {m["name"]: np.full(len(y), np.nan) for m in MODELS}
        covered = np.zeros(len(y), bool)

        for fi, (tr_idx, va_idx) in enumerate(folds):
            covered[va_idx] = True
            X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
            y_tr, y_va = y.iloc[tr_idx], y.iloc[va_idx]
            sw = build_sample_weight(y_tr.values,
                                     X_tr["time_idx"].values if "time_idx" in X_tr.columns else None,
                                     TRAINING_CFG)

            for spec in MODELS:
                model, bwd, best_iter = fit_model(spec, X_tr, y_tr.values, sw, X_va, y_va.values, seed=SEED)
                pred = np.clip(bwd(model.predict(X_va)), 0, None)
                oof[spec["name"]][va_idx] = pred
                fold_mae = mae(y_va.values, pred)
                # unseen fold에서만 best_iter 수집 (seen fold는 val셋이 작아서 불안정)
                if split_name == "unseen" and best_iter:
                    best_iter_all[spec["name"]].append(best_iter)
                logger.info(f"  {split_name} f{fi+1} {spec['name']:12s} mae={fold_mae:.5f}" +
                           (f" iter={best_iter}" if best_iter else ""))

        split_res = {}
        for spec in MODELS:
            mask = covered & ~np.isnan(oof[spec["name"]])
            m_mae = mae(y.values[mask], oof[spec["name"]][mask])
            split_res[spec["name"]] = {"mae": float(m_mae)}
            logger.info(f"  => {split_name} {spec['name']:12s} overall={m_mae:.5f}")

        # Ensemble
        ws = normalize_weights([spec["weight"] for spec in MODELS])
        ens_pred = sum(w * oof[s["name"]][covered] for w, s in zip(ws, MODELS))
        ens_mae = mae(y.values[covered], ens_pred)
        split_res["ensemble_mae"] = float(ens_mae)
        logger.info(f"  => {split_name} ENSEMBLE={ens_mae:.5f}")
        results["splits"][split_name] = split_res

    # Hybrid scores
    for spec in MODELS:
        s = results["splits"]["seen"][spec["name"]]["mae"]
        u = results["splits"]["unseen"][spec["name"]]["mae"]
        results["hybrid_scores"][spec["name"]] = hybrid_score(s, u)

    results["ensemble_hybrid"] = hybrid_score(
        results["splits"]["seen"]["ensemble_mae"],
        results["splits"]["unseen"]["ensemble_mae"]
    )
    logger.info(f"\n==> HYBRID ENSEMBLE SCORE: {results['ensemble_hybrid']:.5f}")

    # Auto weights
    inv = np.array([1/max(results["hybrid_scores"][s["name"]], 1e-6) for s in MODELS])
    inv /= inv.sum()
    results["auto_weights"] = {s["name"]: float(w) for s, w in zip(MODELS, inv)}

    # Recommended iterations
    # unseen fold 기반 best_iter (최솟값 300 보장)
    results["recommended_iters"] = {
        name: max(300, int(np.mean(iters) * 1.1))
        for name, iters in best_iter_all.items() if iters
    }
    logger.info(f"Recommended iters: {results['recommended_iters']}")

    return results

# ============ 최종 학습 (다중 Seed 앙상블) ============

def train_final_and_predict(X_train, y_train, X_test, cv_results, logger):
    """각 모델을 3개 seed로 학습 → 가중 평균 앙상블
    ※ 이터레이션: CV early stopping은 불안정 → 원본 설정값 그대로 사용
    ※ 가중치: CV hybrid score 기반 auto_weights 사용
    """
    sw = build_sample_weight(y_train.values,
                             X_train["time_idx"].values if "time_idx" in X_train.columns else None,
                             TRAINING_CFG)

    # CV 결과로 가중치만 업데이트 (이터레이션은 원본 유지)
    final_specs = []
    for spec in MODELS:
        fspec = copy.deepcopy(spec)
        if cv_results and "auto_weights" in cv_results:
            fspec["weight"] = cv_results["auto_weights"][spec["name"]]
        final_specs.append(fspec)

    weighted_preds = []
    weight_sum = 0.0

    for spec in final_specs:
        seed_preds = []
        for seed in FINAL_SEEDS:
            logger.info(f"Training final {spec['name']} seed={seed} "
                       f"(n_iter={spec['params'].get('n_estimators', spec['params'].get('iterations'))})")
            model, bwd, _ = fit_model(spec, X_train, y_train.values, sw, seed=seed)
            pred = np.clip(bwd(model.predict(X_test)), 0, None)
            seed_preds.append(pred)
        # 같은 모델의 seed 평균
        avg_pred = np.mean(seed_preds, axis=0)
        weighted_preds.append(spec["weight"] * avg_pred)
        weight_sum += spec["weight"]

    # 가중 평균 (가중치 합으로 나눔)
    test_pred = np.sum(weighted_preds, axis=0) / weight_sum
    logger.info(f"Prediction: {test_pred.min():.2f} ~ {test_pred.max():.2f}, mean={test_pred.mean():.2f}")
    return test_pred

# ============ 메인 ============

if __name__ == "__main__":
    set_seed(SEED)
    logger = get_logger("improved")

    print("=" * 80)
    print("Smart Warehouse - Improved Pipeline (10.2 기반)")
    print("=" * 80)

    logger.info("Loading data...")
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df  = pd.read_csv(DATA_DIR / "test.csv")
    layout_df = pd.read_csv(DATA_DIR / "layout_info.csv")
    sample_sub = pd.read_csv(DATA_DIR / "sample_submission.csv")
    logger.info(f"Train: {train_df.shape}, Test: {test_df.shape}")

    logger.info("Building features...")
    X_train = get_features(train_df, layout_df, is_fit=True)
    X_test  = get_features(test_df,  layout_df, is_fit=False)
    y_train = train_df["avg_delay_minutes_next_30m"].astype(np.float32)
    logger.info(f"Features: {X_train.shape[1]} cols")

    logger.info("Running Seen/Unseen Layout CV...")
    cv_results = run_cv(train_df, test_df, X_train, y_train, logger)
    save_json(OUTPUT_DIR / "cv_results.json", cv_results)

    logger.info(f"\nTraining final models ({len(MODELS)} types × {len(FINAL_SEEDS)} seeds)...")
    test_pred = train_final_and_predict(X_train, y_train, X_test, cv_results, logger)

    sub = sample_sub.copy()
    sub["avg_delay_minutes_next_30m"] = test_pred
    sub.to_csv(OUTPUT_DIR / "submission.csv", index=False)

    print("\n" + "=" * 80)
    print("DONE!")
    print(f"Hybrid CV Score: {cv_results['ensemble_hybrid']:.5f}")
    print(f"Submission: {OUTPUT_DIR}/submission.csv")
    print(f"Features: {X_train.shape[1]}")
    print(f"Final models: {len(MODELS)} types × {len(FINAL_SEEDS)} seeds = {len(MODELS)*len(FINAL_SEEDS)} total")
    print("=" * 80)
