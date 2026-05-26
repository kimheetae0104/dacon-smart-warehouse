"""
DACON Smart Warehouse - Ensemble v3
10.2 코드 기반 재구현:
1. Seen/Unseen Layout 분리 CV (핵심 수정)
2. 추가 피처 (레이아웃 밀도, 로봇 상태 비율, 복합 압력, 시작 감지)
3. Early stopping 정상 적용
4. CV 하이브리드 점수로 가중치 자동 조정
"""

import warnings
warnings.filterwarnings('ignore')

import json
import numpy as np
import pandas as pd
from pathlib import Path
from lightgbm import LGBMRegressor, early_stopping as lgb_early_stopping
from xgboost import XGBRegressor
from xgboost.callback import EarlyStopping as XGBEarlyStopping
from catboost import CatBoostRegressor

DATA_DIR = Path("./open (1)")
OUTPUT_DIR = Path("./submission_output_v3")
OUTPUT_DIR.mkdir(exist_ok=True)

SEED = 42
np.random.seed(SEED)
rng = np.random.default_rng(SEED)

# ============================================================================
# 1. LOAD DATA
# ============================================================================

print("Loading data...")
train_df = pd.read_csv(DATA_DIR / "train.csv")
test_df  = pd.read_csv(DATA_DIR / "test.csv")
layout_df = pd.read_csv(DATA_DIR / "layout_info.csv")
sample_sub = pd.read_csv(DATA_DIR / "sample_submission.csv")
print(f"Train: {train_df.shape}, Test: {test_df.shape}")

# ============================================================================
# 2. FEATURE ENGINEERING
# ============================================================================

def safe_div(a, b):
    b = pd.Series(b, dtype="float64").replace(0, np.nan)
    return (pd.Series(a, dtype="float64") / b).replace([np.inf, -np.inf], np.nan)

DYN_COLS = [
    "battery_mean", "low_battery_ratio", "robot_charging", "charge_queue_length",
    "avg_charge_wait", "congestion_score", "max_zone_density", "blocked_path_15m",
    "near_collision_15m", "fault_count_15m", "avg_recovery_time", "task_reassign_15m",
    "replenishment_overlap", "pack_utilization", "loading_dock_util", "staging_area_util",
]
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
    "order_inflow_15m", "unique_sku_15m", "avg_items_per_order", "urgent_order_ratio",
    "heavy_item_ratio", "cold_chain_ratio", "sku_concentration", "bulk_order_ratio",
    "avg_trip_distance", "network_latency_ms", "air_quality_idx",
    "barcode_read_success_rate", "hvac_power_kw", "ambient_noise_db",
    "inventory_turnover_rate", "safety_score_monthly", "scanner_error_rate",
    "wms_response_time_ms", "backorder_ratio",
]

_layout_type_cats = None  # 전역 카테고리 (train fit 후 사용)

def build_features(df, layout_df, is_fit=False):
    global _layout_type_cats
    df = df.copy()

    # 정렬: 시나리오 내 시간순 보장
    df["__id_num__"] = df["ID"].str.extract(r"(\d+)", expand=False).fillna("0").astype(int)
    df = df.sort_values(["scenario_id", "__id_num__"]).reset_index(drop=True)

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
    orig_num = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])
                and c not in {"avg_delay_minutes_next_30m", "__id_num__"}]
    for col in orig_num:
        if df[col].isna().any():
            df[f"{col}__miss"] = df[col].isna().astype(np.int8)
    dyn_present = [c for c in DYN_COLS if c in df.columns]
    df["n_missing_total"] = df[orig_num].isna().sum(axis=1).astype(np.int16)
    df["n_missing_dyn"] = df[dyn_present].isna().sum(axis=1).astype(np.int16)
    df["missing_ratio"] = (df["n_missing_total"] / max(len(orig_num), 1)).astype(np.float32)

    # NaN 채우기
    for col in orig_num:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    # ── 레이아웃 밀도 피처 ─────────────────────────
    if {"floor_area_sqm", "ceiling_height_m"}.issubset(df.columns):
        df["warehouse_volume"] = safe_div(df["floor_area_sqm"] * df["ceiling_height_m"], 1.0)
    if {"intersection_count", "floor_area_sqm"}.issubset(df.columns):
        df["intersection_density"] = safe_div(df["intersection_count"], df["floor_area_sqm"])
    if {"pack_station_count", "floor_area_sqm"}.issubset(df.columns):
        df["pack_station_density"] = safe_div(df["pack_station_count"], df["floor_area_sqm"])
    if {"charger_count", "floor_area_sqm"}.issubset(df.columns):
        df["charger_density"] = safe_div(df["charger_count"], df["floor_area_sqm"])
    if {"robot_total", "floor_area_sqm"}.issubset(df.columns):
        df["robot_density_layout"] = safe_div(df["robot_total"], df["floor_area_sqm"])
    if {"intersection_count", "aisle_width_avg"}.issubset(df.columns):
        df["movement_friction"] = safe_div(df["intersection_count"], df["aisle_width_avg"])
    if {"layout_compactness", "zone_dispersion"}.issubset(df.columns):
        df["compactness_x_dispersion"] = (df["layout_compactness"] * df["zone_dispersion"]).astype(float)
    if {"one_way_ratio", "intersection_count", "aisle_width_avg"}.issubset(df.columns):
        df["one_way_friction"] = (df["one_way_ratio"] * safe_div(df["intersection_count"], df["aisle_width_avg"])).astype(float)

    # ── 로봇 상태 비율 ──────────────────────────────
    if {"robot_active", "robot_idle", "robot_charging"}.issubset(df.columns):
        df["robot_total_state"] = df["robot_active"] + df["robot_idle"] + df["robot_charging"]
        df["robot_total_gap"] = df["robot_total_state"] - df["robot_total"]
        df["robot_active_share"] = safe_div(df["robot_active"], df["robot_total_state"])
        df["robot_idle_share"] = safe_div(df["robot_idle"], df["robot_total_state"])
        df["robot_charging_share"] = safe_div(df["robot_charging"], df["robot_total_state"])
        df["charging_to_active"] = safe_div(df["robot_charging"], df["robot_active"])
        df["idle_to_active"] = safe_div(df["robot_idle"], df["robot_active"])

    # ── 비율 피처 ──────────────────────────────────
    def add_ratio(name, a, b):
        if a in df.columns and b in df.columns:
            df[name] = safe_div(df[a], df[b])

    add_ratio("inflow_per_robot",        "order_inflow_15m",    "robot_total")
    add_ratio("inflow_per_pack",         "order_inflow_15m",    "pack_station_count")
    add_ratio("inflow_per_charger",      "order_inflow_15m",    "charger_count")
    add_ratio("inflow_per_sqm",          "order_inflow_15m",    "floor_area_sqm")
    add_ratio("sku_per_robot",           "unique_sku_15m",      "robot_total")
    add_ratio("sku_per_pack",            "unique_sku_15m",      "pack_station_count")
    add_ratio("charge_queue_per_charger","charge_queue_length",  "charger_count")
    add_ratio("charging_per_charger",    "robot_charging",       "charger_count")
    add_ratio("congestion_per_width",    "congestion_score",     "aisle_width_avg")
    add_ratio("density_per_width",       "max_zone_density",     "aisle_width_avg")
    add_ratio("dock_pressure",           "order_inflow_15m",     "staff_on_floor")
    add_ratio("label_per_pack",          "label_print_queue",    "pack_station_count")
    add_ratio("active_per_intersection", "robot_active",         "intersection_count")
    add_ratio("congestion_per_active",   "congestion_score",     "robot_active")
    add_ratio("density_per_active",      "max_zone_density",     "robot_active")
    add_ratio("fault_per_active",        "fault_count_15m",      "robot_active")
    add_ratio("collision_per_active",    "near_collision_15m",   "robot_active")
    add_ratio("blocked_per_active",      "blocked_path_15m",     "robot_active")
    add_ratio("pack_per_robot",          "pack_station_count",   "robot_total")
    add_ratio("charger_per_robot",       "charger_count",        "robot_total")

    # ── 복합 압력 피처 ─────────────────────────────
    if {"robot_charging", "charge_queue_length", "charger_count"}.issubset(df.columns):
        df["charge_pressure"] = safe_div(df["robot_charging"] + df["charge_queue_length"], df["charger_count"])
    if {"order_inflow_15m", "avg_package_weight_kg"}.issubset(df.columns):
        df["demand_mass"] = (df["order_inflow_15m"] * df["avg_package_weight_kg"]).astype(float)
        if "robot_total" in df.columns:
            df["demand_mass_per_robot"] = safe_div(df["demand_mass"], df["robot_total"])
    if {"order_inflow_15m", "avg_trip_distance"}.issubset(df.columns):
        df["trip_load"] = (df["order_inflow_15m"] * df["avg_trip_distance"]).astype(float)
        if "robot_total" in df.columns:
            df["trip_load_per_robot"] = safe_div(df["trip_load"], df["robot_total"])
    if {"order_inflow_15m", "unique_sku_15m"}.issubset(df.columns):
        df["complexity_load"] = (df["order_inflow_15m"] * df["unique_sku_15m"]).astype(float)
        if "pack_station_count" in df.columns:
            df["complexity_per_pack"] = safe_div(df["complexity_load"], df["pack_station_count"])
    if {"congestion_score", "low_battery_ratio"}.issubset(df.columns):
        df["congestion_x_lowbat"] = (df["congestion_score"] * df["low_battery_ratio"]).astype(float)
    if {"low_battery_ratio", "robot_active"}.issubset(df.columns):
        df["battery_pressure"] = (df["low_battery_ratio"] * df["robot_active"]).astype(float)
    if {"charge_queue_length", "avg_charge_wait"}.issubset(df.columns):
        df["queue_wait_pressure"] = (df["charge_queue_length"] * df["avg_charge_wait"]).astype(float)
    if {"loading_dock_util", "pack_utilization"}.issubset(df.columns):
        df["dock_pack_pressure"] = (df["loading_dock_util"] * df["pack_utilization"]).astype(float)
    if {"staging_area_util", "pack_utilization"}.issubset(df.columns):
        df["staging_pack_pressure"] = (df["staging_area_util"] * df["pack_utilization"]).astype(float)
    if {"avg_recovery_time", "fault_count_15m"}.issubset(df.columns):
        df["recovery_x_fault"] = (df["avg_recovery_time"] * df["fault_count_15m"]).astype(float)
    if {"near_collision_15m", "blocked_path_15m"}.issubset(df.columns):
        df["collision_x_blocked"] = (df["near_collision_15m"] * df["blocked_path_15m"]).astype(float)
    if "charge_pressure" in df.columns:
        if "congestion_score" in df.columns:
            df["charge_x_congestion"] = (df["charge_pressure"] * df["congestion_score"]).astype(float)
        df["charge_pressure_above_136"] = np.clip(df["charge_pressure"] - 1.36, 0, None).astype(float)

    # ── 임계값 피처 ───────────────────────────────
    if "battery_mean" in df.columns:
        df["battery_below_44"] = np.clip(44.0 - df["battery_mean"], 0, None).astype(float)
    if "pack_utilization" in df.columns:
        df["pack_util_sq"] = df["pack_utilization"].astype(float) ** 2
    if "loading_dock_util" in df.columns:
        df["dock_util_sq"] = df["loading_dock_util"].astype(float) ** 2
    if "staging_area_util" in df.columns:
        df["staging_util_sq"] = df["staging_area_util"].astype(float) ** 2

    # ── 시작 감지 피처 (Onset) ─────────────────────
    def add_onset(col, prefix):
        if col not in df.columns:
            return
        positive = df[col].fillna(0).gt(0)
        t = df["time_idx"].where(positive).astype(float)
        first = t.groupby(grp_key).transform(lambda s: s.ffill().cummin())
        prev_pos = positive.groupby(grp_key).shift(1, fill_value=False)
        df[f"{prefix}_ever"] = first.notna().astype(np.int8)
        df[f"{prefix}_start_idx"] = first.fillna(-1).astype(np.float32)
        df[f"{prefix}_started_now"] = (positive & ~prev_pos).astype(np.int8)
        df[f"{prefix}_started_early"] = (first <= 5).fillna(False).astype(np.int8)
        df[f"{prefix}_steps_since"] = np.where(first.notna(), (df["time_idx"] - first).astype(float), -1.0).astype(np.float32)

    add_onset("robot_charging",     "charging")
    add_onset("charge_queue_length","queue")

    # ── 시계열 Lag/Rolling 피처 ────────────────────
    for col in SEQ_COLS:
        if col not in df.columns:
            continue
        g = grp[col]
        lag1 = g.shift(1)
        lag2 = g.shift(2)
        df[f"{col}__lag1"] = lag1
        df[f"{col}__lag2"] = lag2
        df[f"{col}__diff1"] = df[col] - lag1
        lg = lag1.groupby(grp_key)
        roll_mean = lg.rolling(3, min_periods=1).mean().reset_index(level=0, drop=True)
        roll_max  = lg.rolling(3, min_periods=1).max().reset_index(level=0, drop=True)
        df[f"{col}__rollmean3"] = roll_mean
        df[f"{col}__rollmax3"]  = roll_max
        df[f"{col}__dev_roll3"] = df[col] - roll_mean

    # ── Expanding mean 피처 ───────────────────────
    for col in BASELINE_COLS:
        if col not in df.columns:
            continue
        prev = grp[col].shift(1)
        exp_mean = prev.groupby(grp_key).expanding(1).mean().reset_index(level=0, drop=True)
        df[f"{col}__expmean"] = exp_mean
        df[f"{col}__delta_exp"] = df[col] - exp_mean

    # ── 레이아웃 타입 One-Hot ──────────────────────
    if "layout_type" in df.columns:
        if is_fit:
            _layout_type_cats = sorted(layout_df["layout_type"].dropna().astype(str).unique().tolist())
        cats = _layout_type_cats or sorted(df["layout_type"].dropna().astype(str).unique().tolist())
        dummies = pd.get_dummies(
            pd.Categorical(df["layout_type"].astype(str), categories=cats),
            prefix="lt", dummy_na=False
        ).astype(np.int8)
        df = pd.concat([df, dummies], axis=1)

    # ── 피처 컬럼 선택 ─────────────────────────────
    exclude = {"ID", "scenario_id", "layout_id", "avg_delay_minutes_next_30m",
               "layout_type", "__id_num__"}
    feat_cols = [c for c in df.columns if c not in exclude
                 and not pd.api.types.is_object_dtype(df[c])]

    feat = df[feat_cols].astype(np.float32)
    return feat, feat_cols

print("Building features...")
X_train, feat_cols = build_features(train_df, layout_df, is_fit=True)
X_test,  _         = build_features(test_df,  layout_df, is_fit=False)
X_test = X_test.reindex(columns=feat_cols, fill_value=0.0)

y_train = train_df["avg_delay_minutes_next_30m"].astype(np.float32)
print(f"Features: {X_train.shape[1]}")

# ============================================================================
# 3. SAMPLE WEIGHT
# ============================================================================

def make_weights(y, time_idx=None):
    y = np.asarray(y, dtype=float)
    w = np.ones(len(y), dtype=np.float32)
    q90, q95, q99 = np.quantile(y, [0.90, 0.95, 0.99])
    w += 0.15 * (y >= q90)
    w += 0.30 * (y >= q95)
    w += 0.60 * (y >= q99)   # 10.2 코드와 동일
    if time_idx is not None:
        t = np.asarray(time_idx, dtype=float)
        w += 0.08 * (t / max(t.max(), 1.0))
    return w.astype(np.float32)

sample_weight = make_weights(y_train, X_train["time_idx"] if "time_idx" in X_train.columns else None)
print(f"Sample weight: {sample_weight.min():.2f} ~ {sample_weight.max():.2f}")

# ============================================================================
# 4. SEEN / UNSEEN LAYOUT CV (핵심)
# ============================================================================

def make_seen_layout_folds(train_df, test_df, n_splits=5):
    """테스트와 공유된 레이아웃의 시나리오만 대상으로 hold-out"""
    shared = set(train_df["layout_id"].unique()) & set(test_df["layout_id"].unique())
    shared_rows = train_df[train_df["layout_id"].isin(shared)][["layout_id","scenario_id"]].drop_duplicates()
    rng2 = np.random.default_rng(SEED)
    fold_by_scenario = {}
    for _, grp in shared_rows.groupby("layout_id"):
        scenarios = grp["scenario_id"].tolist()
        rng2.shuffle(scenarios)
        for i, s in enumerate(scenarios):
            fold_by_scenario[s] = i % n_splits
    folds = []
    for fold_id in range(n_splits):
        val_mask = train_df["scenario_id"].map(fold_by_scenario).eq(fold_id).fillna(False).to_numpy()
        tr_idx = np.where(~val_mask)[0]
        va_idx = np.where(val_mask)[0]
        if len(va_idx) > 0:
            folds.append((tr_idx, va_idx))
    return folds

def make_unseen_layout_folds(train_df, n_splits=5):
    """훈련 전용 레이아웃을 통째로 hold-out"""
    stats = train_df.groupby("layout_id")["avg_delay_minutes_next_30m"].mean().reset_index()
    stats["bin"] = pd.qcut(stats["avg_delay_minutes_next_30m"].rank(method="first"),
                           q=min(n_splits, len(stats)), labels=False, duplicates="drop")
    rng2 = np.random.default_rng(SEED)
    assign = {}
    for _, grp in stats.groupby("bin"):
        layouts = grp["layout_id"].tolist()
        rng2.shuffle(layouts)
        for i, lid in enumerate(layouts):
            assign[lid] = i % n_splits
    folds = []
    for fold_id in range(n_splits):
        val_mask = train_df["layout_id"].map(assign).eq(fold_id).to_numpy()
        tr_idx = np.where(~val_mask)[0]
        va_idx = np.where(val_mask)[0]
        if len(va_idx) > 0:
            folds.append((tr_idx, va_idx))
    return folds

seen_folds   = make_seen_layout_folds(train_df, test_df, n_splits=5)
unseen_folds = make_unseen_layout_folds(train_df, n_splits=5)
print(f"Seen folds: {len(seen_folds)}, Unseen folds: {len(unseen_folds)}")

# ============================================================================
# 5. HELPERS
# ============================================================================

def t_log1p(y): return np.log1p(np.clip(y, 0, None))
def t_none(y):  return np.asarray(y, dtype=float)
def inv_log1p(y): return np.expm1(y)
def inv_none(y):  return np.asarray(y, dtype=float)

TRANSFORMS = {
    "log1p": (t_log1p, inv_log1p),
    "none":  (t_none,  inv_none),
}

def mae(a, b): return float(np.mean(np.abs(np.asarray(a) - np.asarray(b))))
def hybrid_score(s, u, sw=0.6, uw=0.4): return sw*s + uw*u

MODELS = [
    {
        "name": "lgbm_raw", "family": "lgbm", "transform": "none", "weight": 0.32,
        "params": {"objective": "mae", "num_leaves": 96, "learning_rate": 0.03,
                   "n_estimators": 1000, "min_child_samples": 80, "subsample": 0.9,
                   "colsample_bytree": 0.85, "reg_alpha": 0.1, "reg_lambda": 1.5,
                   "random_state": SEED, "verbosity": -1, "n_jobs": -1}
    },
    {
        "name": "lgbm_log", "family": "lgbm", "transform": "log1p", "weight": 0.24,
        "params": {"objective": "huber", "alpha": 0.9, "num_leaves": 128, "learning_rate": 0.03,
                   "n_estimators": 1000, "min_child_samples": 60, "subsample": 0.9,
                   "colsample_bytree": 0.85, "reg_alpha": 0.05, "reg_lambda": 1.0,
                   "random_state": SEED, "verbosity": -1, "n_jobs": -1}
    },
    {
        "name": "xgb_raw", "family": "xgb", "transform": "none", "weight": 0.22,
        "params": {"objective": "reg:absoluteerror", "max_depth": 8, "learning_rate": 0.03,
                   "n_estimators": 1000, "min_child_weight": 6.0, "subsample": 0.9,
                   "colsample_bytree": 0.85, "reg_lambda": 1.5, "reg_alpha": 0.05,
                   "random_state": SEED, "verbosity": 0, "tree_method": "hist", "n_jobs": -1}
    },
    {
        "name": "catboost_log", "family": "catboost", "transform": "log1p", "weight": 0.22,
        "params": {"loss_function": "MAE", "iterations": 900, "learning_rate": 0.03,
                   "depth": 8, "l2_leaf_reg": 5.0, "bootstrap_type": "Bernoulli",
                   "subsample": 0.9, "random_seed": SEED,
                   "verbose": False, "allow_writing_files": False}
    },
]

EARLY_STOP = 80  # 10.2 코드와 동일

def fit_one(cfg, X_tr, y_tr, sw, X_va, y_va):
    fwd, bwd = TRANSFORMS[cfg["transform"]]
    y_tr_t = fwd(y_tr)
    y_va_t = fwd(y_va)
    family = cfg["family"]

    if family == "lgbm":
        model = LGBMRegressor(**cfg["params"])
        model.fit(X_tr, y_tr_t, sample_weight=sw,
                  eval_set=[(X_va, y_va_t)], eval_metric="mae",
                  callbacks=[lgb_early_stopping(EARLY_STOP, verbose=False)])
        best_iter = model.best_iteration_

    elif family == "xgb":
        model = XGBRegressor(**cfg["params"])
        model.set_params(callbacks=[XGBEarlyStopping(rounds=EARLY_STOP, save_best=True, maximize=False)])
        model.fit(X_tr, y_tr_t, sample_weight=sw,
                  eval_set=[(X_va, y_va_t)], verbose=False)
        model.set_params(callbacks=None)
        best_iter = getattr(model, "best_iteration", 0) + 1

    else:  # catboost
        model = CatBoostRegressor(**cfg["params"])
        model.fit(X_tr, y_tr_t, sample_weight=sw.astype(float),
                  eval_set=(X_va, y_va_t), verbose=False,
                  early_stopping_rounds=EARLY_STOP, use_best_model=True)
        try:
            best_iter = model.get_best_iteration() + 1
        except Exception:
            best_iter = cfg["params"].get("iterations", 900)

    pred = bwd(model.predict(X_va))
    pred = np.clip(pred, 0, None)
    return model, pred, best_iter

# ============================================================================
# 6. CV (SEEN + UNSEEN)
# ============================================================================

print("\n" + "="*80)
print("Cross-Validation (Seen + Unseen Layout)...")
print("="*80)

cv_results = {}
best_iter_records = {cfg["name"]: [] for cfg in MODELS}

for split_name, folds in [("seen", seen_folds), ("unseen", unseen_folds)]:
    print(f"\n[{split_name.upper()} LAYOUT]")
    split_cv = {}
    oof = {cfg["name"]: np.full(len(train_df), np.nan) for cfg in MODELS}
    covered = np.zeros(len(train_df), dtype=bool)

    for fold_id, (tr_idx, va_idx) in enumerate(folds):
        covered[va_idx] = True
        X_tr = X_train.iloc[tr_idx]
        X_va = X_train.iloc[va_idx]
        y_tr = y_train.iloc[tr_idx]
        y_va = y_train.iloc[va_idx]
        sw   = make_weights(y_tr, X_tr["time_idx"] if "time_idx" in X_tr.columns else None)

        for cfg in MODELS:
            model, pred, best_iter = fit_one(cfg, X_tr, y_tr, sw, X_va, y_va)
            oof[cfg["name"]][va_idx] = pred
            fold_mae = mae(y_va, pred)
            split_cv.setdefault(cfg["name"], []).append(fold_mae)
            if split_name == "seen":
                best_iter_records[cfg["name"]].append(best_iter)
            print(f"  {split_name} f{fold_id+1} {cfg['name']:15s} mae={fold_mae:.5f} iter={best_iter}")

    for cfg in MODELS:
        mask = covered & ~np.isnan(oof[cfg["name"]])
        m = mae(y_train.values[mask], oof[cfg["name"]][mask])
        split_cv[cfg["name"]] = {"fold_maes": [float(x) for x in split_cv[cfg["name"]]], "cv_mae": float(m)}
        print(f"  → {split_name} {cfg['name']:15s} overall_mae={m:.5f}")

    cv_results[split_name] = split_cv

# Hybrid score 계산 (0.6 seen + 0.4 unseen)
print("\n" + "="*80)
print("Hybrid CV Scores (0.6 seen + 0.4 unseen):")
print("="*80)

hybrid_scores = {}
for cfg in MODELS:
    s = cv_results["seen"][cfg["name"]]["cv_mae"]
    u = cv_results["unseen"][cfg["name"]]["cv_mae"]
    h = hybrid_score(s, u)
    hybrid_scores[cfg["name"]] = h
    print(f"  {cfg['name']:15s}: seen={s:.5f} unseen={u:.5f} hybrid={h:.5f}")

# Auto-weight from hybrid scores
inv_scores = [1.0 / max(hybrid_scores[cfg["name"]], 1e-6) for cfg in MODELS]
total_inv = sum(inv_scores)
for cfg, inv in zip(MODELS, inv_scores):
    cfg["weight"] = inv / total_inv

print("\nAuto weights:", {cfg["name"]: f"{cfg['weight']:.3f}" for cfg in MODELS})

# 최적 이터레이션 (seen fold 평균 * 1.1 버퍼)
recommended_iters = {name: int(np.mean(iters) * 1.1) for name, iters in best_iter_records.items() if iters}
print("Recommended iters:", recommended_iters)

# ============================================================================
# 7. FINAL TRAINING
# ============================================================================

print("\n" + "="*80)
print("Training final models...")
print("="*80)

final_models = []
sw_full = make_weights(y_train, X_train["time_idx"] if "time_idx" in X_train.columns else None)

for cfg in MODELS:
    name = cfg["name"]
    n_iter = recommended_iters.get(name)
    final_cfg = {**cfg}
    family = cfg["family"]

    if n_iter:
        if family in ("lgbm", "xgb"):
            final_cfg["params"] = {**cfg["params"], "n_estimators": n_iter}
        else:
            final_cfg["params"] = {**cfg["params"], "iterations": n_iter}

    print(f"  {name} (n_iter={n_iter})...", end=" ", flush=True)
    fwd, bwd = TRANSFORMS[cfg["transform"]]

    if family == "lgbm":
        model = LGBMRegressor(**final_cfg["params"])
        model.fit(X_train, fwd(y_train), sample_weight=sw_full)
    elif family == "xgb":
        model = XGBRegressor(**final_cfg["params"])
        model.fit(X_train, fwd(y_train), sample_weight=sw_full)
    else:
        model = CatBoostRegressor(**final_cfg["params"])
        model.fit(X_train, fwd(y_train), sample_weight=sw_full.astype(float), verbose=False)

    final_models.append((cfg, model))
    print("Done!")

# ============================================================================
# 8. PREDICTION
# ============================================================================

print("\nPredicting...")
test_preds = np.zeros(len(X_test))
for cfg, model in final_models:
    _, bwd = TRANSFORMS[cfg["transform"]]
    pred = np.clip(bwd(model.predict(X_test)), 0, None)
    test_preds += cfg["weight"] * pred
    print(f"  {cfg['name']}: weight={cfg['weight']:.3f}")

print(f"\nPred range: {test_preds.min():.2f} ~ {test_preds.max():.2f}, mean={test_preds.mean():.2f}")

# ============================================================================
# 9. SAVE
# ============================================================================

sub = sample_sub.copy()
sub["avg_delay_minutes_next_30m"] = test_preds
sub.to_csv(OUTPUT_DIR / "submission.csv", index=False)

with open(OUTPUT_DIR / "cv_results.json", "w") as f:
    json.dump({
        "cv_results": cv_results,
        "hybrid_scores": {k: float(v) for k, v in hybrid_scores.items()},
        "final_weights": {cfg["name"]: float(cfg["weight"]) for cfg in MODELS},
        "recommended_iters": recommended_iters,
        "ensemble_hybrid": float(np.average([hybrid_scores[c["name"]] for c in MODELS],
                                             weights=[c["weight"] for c in MODELS])),
    }, f, indent=2)

print(f"\n✓ Saved: {OUTPUT_DIR}/submission.csv")
print("="*80)
print("v3 Training complete!")
print("="*80)
