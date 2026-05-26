"""
Smart Warehouse - Fixed Pipeline (접근법 2 수정판)
핵심 수정:
1. 랜덤 20% hold-out으로 early stopping 보정 (올바른 iteration count 찾기)
2. V2 피처 (635개) 유지
3. Seed 앙상블 (42, 123, 456)
4. 올바른 iteration count로 최종 학습

이전 V2 문제: Layout CV에서 early stopping이 iter=1-37에서 조기 종료
→ 최종 학습에 700 iteration 사용했지만 실제로는 너무 많아서 평균으로 수렴
→ 결과: std=2.10, max=23.56 (기대값 std~15, max~100)

수정: 랜덤 20% hold-out으로 올바른 iteration 수 찾은 후 full data로 재학습
"""

from __future__ import annotations

import copy, json, logging, random, warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from lightgbm import LGBMRegressor, early_stopping as lgb_es
from catboost import CatBoostRegressor

DATA_DIR = Path("./open (1)")
OUTPUT_DIR = Path("./submission_output_fixed")
OUTPUT_DIR.mkdir(exist_ok=True)

SEED = 42
FINAL_SEEDS = [42, 123, 456]
HOLDOUT_RATIO = 0.2  # 20% scenarios for early stopping calibration
EARLY_STOP_ROUNDS = 50
MIN_ITERS = 100
MAX_ITERS = 1000

def set_seed(seed):
    random.seed(seed); np.random.seed(seed)

def get_logger(name="fixed"):
    logger = logging.getLogger(name)
    if logger.handlers: return logger
    logger.setLevel(logging.INFO)
    h = logging.StreamHandler()
    h.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s %(message)s"))
    logger.addHandler(h)
    return logger

def save_json(path, obj):
    def convert(x):
        if isinstance(x, (np.integer,)): return int(x)
        if isinstance(x, (np.floating,)): return float(x)
        if isinstance(x, np.ndarray): return x.tolist()
        if isinstance(x, dict): return {k: convert(v) for k, v in x.items()}
        if isinstance(x, list): return [convert(v) for v in x]
        return x
    with open(path, "w") as f:
        json.dump(convert(obj), f, indent=2)


# ─── Feature engineering (V2와 동일) ─────────────────────────────────────────

_feature_cols = None
_layout_type_cats = None

SEQ_COLS = [
    "order_inflow_15m","unique_sku_15m","robot_active","robot_idle","robot_charging",
    "avg_trip_duration","charge_cycle_count","battery_avg","queue_depth",
    "avg_processing_time",
]
EWMA_COLS = [
    "order_inflow_15m","robot_active","robot_idle","robot_charging",
    "queue_depth","avg_trip_duration","battery_avg","avg_processing_time",
]
CUMMAX_COLS = [
    "order_inflow_15m","queue_depth","robot_active",
    "avg_trip_duration","avg_processing_time","unique_sku_15m",
]
BASELINE_COLS = [
    "order_inflow_15m","robot_active","robot_idle","robot_charging",
    "queue_depth","battery_avg",
]
ONSET_COLS = ["robot_charging","queue_depth","order_inflow_15m"]


def build_features(df, layout_df, is_fit=False):
    global _layout_type_cats
    df = df.copy()
    df["__id_num__"] = df["ID"].str.extract(r"(\d+)", expand=False).fillna("0").astype(int)
    df = df.sort_values(["scenario_id","__id_num__"]).reset_index(drop=True)
    df = df.merge(layout_df, on="layout_id", how="left")

    grp_key = df["scenario_id"]
    grp = df.groupby("scenario_id", sort=False)
    df["time_idx"] = grp.cumcount().astype(np.int16)
    df["time_frac"] = (df["time_idx"] / 24.0).astype(np.float32)
    df["time_remaining"] = (24 - df["time_idx"]).astype(np.int16)
    df["time_idx_sq"] = (df["time_frac"] ** 2).astype(np.float32)
    df["is_early"] = (df["time_idx"] <= 5).astype(np.int8)
    df["is_mid"]   = ((df["time_idx"] >= 6) & (df["time_idx"] <= 15)).astype(np.int8)
    df["is_late"]  = (df["time_idx"] >= 16).astype(np.int8)

    for col in df.select_dtypes("number").columns:
        if col in {"__id_num__"}: continue
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    if "warehouse_area" in df.columns:
        area = df["warehouse_area"].clip(lower=1)
        for col in ["n_robots","n_chargers","n_intersections"]:
            if col in df.columns:
                df[f"{col}_per_area"] = df[col] / area

    total_robots = df.get("n_robots", pd.Series(np.ones(len(df), dtype=np.float32), index=df.index))
    for col in ["robot_active","robot_idle","robot_charging"]:
        if col in df.columns:
            df[f"{col}_share"] = df[col] / total_robots.clip(lower=1)

    if "order_inflow_15m" in df.columns and "n_robots" in df.columns:
        df["demand_mass"] = df["order_inflow_15m"] * df.get("avg_trip_duration", pd.Series(np.ones(len(df)), index=df.index))
        df["trip_load"] = df["demand_mass"] / df["n_robots"].clip(lower=1)
        if "battery_avg" in df.columns:
            df["battery_pressure"] = (1.0 - df["battery_avg"].clip(0, 1)) * df.get("robot_charging", 0)

    raw_num_cols = df.select_dtypes("number").columns.tolist()
    n_miss = df[raw_num_cols].isna().sum(axis=1)
    df["n_missing"] = n_miss
    df["missing_ratio"] = n_miss / max(len(raw_num_cols), 1)

    for col in ONSET_COLS:
        if col not in df.columns: continue
        prefix = col.split("_")[0]
        pos = df[col].fillna(0).gt(0)
        first = pos.groupby(grp_key).transform(lambda s: s.idxmax() if s.any() else -1)
        prev = pos.groupby(grp_key).shift(1, fill_value=False)
        df[f"{prefix}_ever_started"] = pos.groupby(grp_key).cummax().astype(np.int8)
        df[f"{prefix}_onset"] = (pos & ~prev).astype(np.int8)
        df[f"{prefix}_start_idx"] = first.fillna(-1).astype(np.float32)
        df[f"{prefix}_early"] = (first <= 5).fillna(False).astype(np.int8)

    for col in SEQ_COLS:
        if col not in df.columns: continue
        g = grp[col]
        lag1 = g.shift(1); lag2 = g.shift(2)
        lag3 = g.shift(3); lag4 = g.shift(4)
        df[f"{col}__lag1"] = lag1
        df[f"{col}__lag2"] = lag2
        df[f"{col}__lag3"] = lag3
        df[f"{col}__lag4"] = lag4
        df[f"{col}__diff1"] = df[col] - lag1
        df[f"{col}__diff2"] = lag1 - lag2

        lg = lag1.groupby(grp_key)
        rm3  = lg.rolling(3, min_periods=1).mean().reset_index(level=0, drop=True)
        rmax3= lg.rolling(3, min_periods=1).max().reset_index(level=0, drop=True)
        rstd3= lg.rolling(3, min_periods=1).std().reset_index(level=0, drop=True)
        rm5  = lg.rolling(5, min_periods=1).mean().reset_index(level=0, drop=True)
        rmax5= lg.rolling(5, min_periods=1).max().reset_index(level=0, drop=True)

        df[f"{col}__rollmean3_prev"] = rm3
        df[f"{col}__rollmax3_prev"]  = rmax3
        df[f"{col}__rollstd3_prev"]  = rstd3
        df[f"{col}__rollmean5_prev"] = rm5
        df[f"{col}__rollmax5_prev"]  = rmax5
        df[f"{col}__dev_roll3"]      = df[col] - rm3
        df[f"{col}__dev_roll5"]      = df[col] - rm5

    for col in BASELINE_COLS:
        if col not in df.columns: continue
        prev = grp[col].shift(1)
        exp_mean = prev.groupby(grp_key).expanding(1).mean().reset_index(level=0, drop=True)
        df[f"{col}__expmean"]  = exp_mean
        df[f"{col}__delta_exp"] = df[col] - exp_mean

    for col in EWMA_COLS:
        if col not in df.columns: continue
        prev = grp[col].shift(1)
        for span in [3, 7]:
            ewma = (prev.groupby(grp_key)
                    .transform(lambda s: s.ewm(span=span, min_periods=1).mean()))
            df[f"{col}__ewma{span}"]     = ewma
            df[f"{col}__dev_ewma{span}"] = df[col] - ewma

    for col in CUMMAX_COLS:
        if col not in df.columns: continue
        prev = grp[col].shift(1)
        df[f"{col}__cummax_so_far"] = (prev.groupby(grp_key)
                                       .transform(lambda s: s.expanding(1).max()))
        df[f"{col}__above_cummax"]  = (df[col] > df[f"{col}__cummax_so_far"]).astype(np.int8)

    if "layout_type" in df.columns:
        if is_fit:
            _layout_type_cats = sorted(layout_df["layout_type"].dropna().astype(str).unique().tolist())
        cats = _layout_type_cats or sorted(df["layout_type"].dropna().astype(str).unique().tolist())
        dummies = pd.get_dummies(
            pd.Categorical(df["layout_type"].astype(str), categories=cats),
            prefix="lt", dummy_na=False
        ).astype(np.int8)
        df = pd.concat([df, dummies], axis=1)

    exclude = {"ID","scenario_id","layout_id","avg_delay_minutes_next_30m",
               "layout_type","__id_num__"}
    feat_cols = [c for c in df.columns if c not in exclude
                 and not pd.api.types.is_object_dtype(df[c])]
    feat = df[feat_cols].astype(np.float32)
    return feat, feat_cols


def get_features(df, layout_df, is_fit=False):
    global _feature_cols
    feat, cols = build_features(df, layout_df, is_fit=is_fit)
    if is_fit:
        _feature_cols = cols
    elif _feature_cols:
        feat = feat.reindex(columns=_feature_cols, fill_value=0.0)
    return feat


def transform_target(y, transform):
    if transform == "log1p": return np.log1p(y)
    return y

def inverse_transform_target(y, transform):
    if transform == "log1p": return np.expm1(y)
    return y


MODELS = [
    {
        "name": "lgbm_raw", "family": "lgbm", "transform": "none", "weight": 0.25,
        "params": {
            "objective": "mae", "n_estimators": MAX_ITERS, "learning_rate": 0.03,
            "num_leaves": 96, "min_child_samples": 80, "subsample": 0.9,
            "subsample_freq": 1, "colsample_bytree": 0.85,
            "reg_alpha": 0.1, "reg_lambda": 1.5,
            "verbosity": -1, "n_jobs": -1,
        }
    },
    {
        "name": "lgbm_log", "family": "lgbm", "transform": "log1p", "weight": 0.25,
        "params": {
            "objective": "huber", "alpha": 0.9, "n_estimators": MAX_ITERS, "learning_rate": 0.03,
            "num_leaves": 128, "min_child_samples": 60, "subsample": 0.9,
            "subsample_freq": 1, "colsample_bytree": 0.85,
            "reg_alpha": 0.05, "reg_lambda": 1.0,
            "verbosity": -1, "n_jobs": -1,
        }
    },
    {
        "name": "lgbm_huber_raw", "family": "lgbm", "transform": "none", "weight": 0.25,
        "params": {
            "objective": "huber", "alpha": 0.9, "n_estimators": MAX_ITERS, "learning_rate": 0.03,
            "num_leaves": 80, "min_child_samples": 100, "subsample": 0.85,
            "subsample_freq": 1, "colsample_bytree": 0.80,
            "reg_alpha": 0.2, "reg_lambda": 2.0,
            "verbosity": -1, "n_jobs": -1,
        }
    },
    {
        "name": "catboost_log", "family": "catboost", "transform": "log1p", "weight": 0.25,
        "params": {
            "loss_function": "MAE", "iterations": MAX_ITERS, "learning_rate": 0.03,
            "depth": 8, "l2_leaf_reg": 5.0, "bootstrap_type": "Bernoulli",
            "subsample": 0.9, "verbose": False, "allow_writing_files": False,
        }
    },
]


def find_optimal_iters(X_train, y_train, sw, X_val, y_val, logger):
    """Random hold-out으로 optimal iteration 찾기"""
    optimal_iters = {}

    for spec in MODELS:
        params = {**spec["params"]}
        params["random_state" if spec["family"] == "lgbm" else "random_seed"] = SEED
        transform = spec["transform"]
        y_tr_t = transform_target(y_train, transform)
        y_va_t = transform_target(y_val, transform)

        if spec["family"] == "lgbm":
            model = LGBMRegressor(**params)
            model.fit(X_train, y_tr_t, sample_weight=sw,
                     eval_set=[(X_val, y_va_t)], eval_metric="mae",
                     callbacks=[lgb_es(EARLY_STOP_ROUNDS, verbose=False)])
            best = getattr(model, "best_iteration_", None) or MAX_ITERS
        else:
            model = CatBoostRegressor(**params)
            model.fit(X_train, y_tr_t, sample_weight=sw.astype(float),
                     eval_set=(X_val, y_va_t), use_best_model=True,
                     early_stopping_rounds=EARLY_STOP_ROUNDS, verbose=False)
            try:
                best = model.get_best_iteration() + 1
            except:
                best = MAX_ITERS

        # Validation MAE
        val_pred = np.clip(inverse_transform_target(model.predict(X_val), transform), 0, None)
        val_mae = np.mean(np.abs(val_pred - y_val))

        # Clamp iteration count
        clamped = max(MIN_ITERS, min(MAX_ITERS, best))
        logger.info(f"  {spec['name']}: best_iter={best} → clamped={clamped}, val_mae={val_mae:.4f}")
        optimal_iters[spec["name"]] = clamped

    return optimal_iters


def train_with_optimal_iters(X_train, y_train, sw, X_test, optimal_iters, logger):
    """Optimal iteration으로 최종 학습"""
    weighted_preds = []
    weight_sum = 0.0

    for spec in MODELS:
        opt_n = optimal_iters[spec["name"]]
        seed_preds = []
        for seed in FINAL_SEEDS:
            params = {**spec["params"]}
            if spec["family"] == "lgbm":
                params["n_estimators"] = opt_n
                params["random_state"] = seed
            else:
                params["iterations"] = opt_n
                params["random_seed"] = seed

            y_tr_t = transform_target(y_train, spec["transform"])

            if spec["family"] == "lgbm":
                model = LGBMRegressor(**params)
                model.fit(X_train, y_tr_t, sample_weight=sw)
            else:
                model = CatBoostRegressor(**params)
                model.fit(X_train, y_tr_t, sample_weight=sw.astype(float), verbose=False)

            pred = np.clip(inverse_transform_target(model.predict(X_test), spec["transform"]), 0, None)
            seed_preds.append(pred)

        avg_pred = np.mean(seed_preds, axis=0)
        logger.info(f"{spec['name']} (n={opt_n}): mean={avg_pred.mean():.2f} std={avg_pred.std():.2f} max={avg_pred.max():.2f}")
        weighted_preds.append(spec["weight"] * avg_pred)
        weight_sum += spec["weight"]

    test_pred = np.sum(weighted_preds, axis=0) / weight_sum
    return test_pred


if __name__ == "__main__":
    set_seed(SEED)
    logger = get_logger("fixed")

    print("=" * 80)
    print("Smart Warehouse - Fixed Pipeline (V2 수정판)")
    print("핵심: 랜덤 hold-out으로 올바른 iteration count 찾기")
    print("=" * 80)

    logger.info("Loading data...")
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df  = pd.read_csv(DATA_DIR / "test.csv")
    layout_df = pd.read_csv(DATA_DIR / "layout_info.csv")
    sample_sub = pd.read_csv(DATA_DIR / "sample_submission.csv")

    logger.info("Building features...")
    X_train_full = get_features(train_df, layout_df, is_fit=True)
    X_test = get_features(test_df, layout_df, is_fit=False)
    y_train_full = train_df["avg_delay_minutes_next_30m"].astype(np.float32)
    logger.info(f"Features: {X_train_full.shape[1]} cols")

    # 20% 랜덤 hold-out (시나리오 단위)
    all_scenarios = train_df["scenario_id"].unique()
    rng = np.random.default_rng(SEED)
    rng.shuffle(all_scenarios)
    n_val_sc = int(len(all_scenarios) * HOLDOUT_RATIO)
    val_scenarios = set(all_scenarios[:n_val_sc])
    tr_scenarios  = set(all_scenarios[n_val_sc:])

    tr_mask  = train_df["scenario_id"].isin(tr_scenarios).values
    val_mask = train_df["scenario_id"].isin(val_scenarios).values

    X_tr  = X_train_full.iloc[tr_mask].reset_index(drop=True)
    X_va  = X_train_full.iloc[val_mask].reset_index(drop=True)
    y_tr  = y_train_full[tr_mask].reset_index(drop=True)
    y_va  = y_train_full[val_mask].reset_index(drop=True)

    # Sample weights for training portion
    y_tr_vals = y_tr.values
    q90, q95, q99 = np.quantile(y_tr_vals, [0.90, 0.95, 0.99])
    sw_tr = np.ones(len(y_tr_vals), dtype=np.float32)
    sw_tr[y_tr_vals > q90] *= 1.15
    sw_tr[y_tr_vals > q95] *= 1.30
    sw_tr[y_tr_vals > q99] *= 1.60

    logger.info(f"Train: {len(y_tr)} rows ({len(tr_scenarios)} scenarios)")
    logger.info(f"Val: {len(y_va)} rows ({len(val_scenarios)} scenarios)")

    # Step 1: Find optimal iterations
    logger.info("\n[STEP 1: Finding optimal iterations via random hold-out]")
    optimal_iters = find_optimal_iters(X_tr, y_tr.values, sw_tr, X_va, y_va.values, logger)
    logger.info(f"Optimal iters: {optimal_iters}")

    # Step 2: Final training with optimal iters on FULL data
    y_full_vals = y_train_full.values
    q90f, q95f, q99f = np.quantile(y_full_vals, [0.90, 0.95, 0.99])
    sw_full = np.ones(len(y_full_vals), dtype=np.float32)
    sw_full[y_full_vals > q90f] *= 1.15
    sw_full[y_full_vals > q95f] *= 1.30
    sw_full[y_full_vals > q99f] *= 1.60

    logger.info(f"\n[STEP 2: Final training on full data with {FINAL_SEEDS} seeds]")
    test_pred = train_with_optimal_iters(X_train_full, y_full_vals, sw_full, X_test, optimal_iters, logger)

    logger.info(f"\nEnsemble prediction: min={test_pred.min():.2f} max={test_pred.max():.2f} mean={test_pred.mean():.2f} std={test_pred.std():.2f}")

    sub = sample_sub.copy()
    sub["avg_delay_minutes_next_30m"] = test_pred
    sub.to_csv(OUTPUT_DIR / "submission.csv", index=False)

    results = {
        "approach": "fixed_random_holdout",
        "optimal_iters": optimal_iters,
        "n_features": int(X_train_full.shape[1]),
        "n_seeds": len(FINAL_SEEDS),
        "prediction_stats": {
            "mean": float(test_pred.mean()),
            "std": float(test_pred.std()),
            "min": float(test_pred.min()),
            "max": float(test_pred.max()),
        }
    }
    save_json(OUTPUT_DIR / "results.json", results)

    print("\n" + "=" * 80)
    print("DONE! Fixed Pipeline Complete")
    print(f"Optimal iters: {optimal_iters}")
    print(f"Features: {X_train_full.shape[1]}")
    print(f"Final prediction: mean={test_pred.mean():.2f} std={test_pred.std():.2f} max={test_pred.max():.2f}")
    print(f"Submission: {OUTPUT_DIR}/submission.csv")
    print("=" * 80)
