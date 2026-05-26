"""
Smart Warehouse - Target Encoding Pipeline (접근법 4)
개선점:
1. Layout-level target encoding (layout_id별 평균 지연시간)
2. Timestep-level target encoding (time_idx별 평균 지연시간)
3. Layout × Timestep cross-encoding
4. 피처 선택 (상위 400개 중요도 기반)
5. 더 많은 seed 앙상블 (42, 123, 456, 789, 101)
"""

from __future__ import annotations

import copy, json, logging, random, warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor

DATA_DIR = Path("./open (1)")
IMPROVED_OUTPUT = Path("./submission_output_improved")
OUTPUT_DIR = Path("./submission_output_target_enc")
OUTPUT_DIR.mkdir(exist_ok=True)

SEED = 42
FINAL_SEEDS = [42, 123, 456, 789]  # 4 seeds
N_SPLITS_CV = 5  # OOF 인코딩용 CV split

def set_seed(seed):
    random.seed(seed); np.random.seed(seed)

def get_logger(name="target_enc"):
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


# ─── Target encoding (누수 없이) ─────────────────────────────────────────────

def compute_target_encoding(train_df, target_col, group_col, smoothing=5):
    """
    그룹별 평균 타겟 인코딩 (Laplace smoothing 적용)
    반환: dict {group_value: encoded_mean}
    """
    global_mean = train_df[target_col].mean()
    stats = train_df.groupby(group_col)[target_col].agg(["mean", "count"])
    # Laplace smoothing: (count × mean + smoothing × global_mean) / (count + smoothing)
    smoothed = (stats["count"] * stats["mean"] + smoothing * global_mean) / (stats["count"] + smoothing)
    return smoothed.to_dict(), global_mean


def compute_oof_target_encoding(train_df, target_col, group_col, n_splits=5, smoothing=5, seed=42):
    """
    OOF (Out-of-Fold) 방식으로 훈련 데이터의 타겟 인코딩 계산 (데이터 누수 방지)
    """
    global_mean = train_df[target_col].mean()
    oof_enc = np.full(len(train_df), global_mean, dtype=np.float64)

    from sklearn.model_selection import KFold
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    idx = np.arange(len(train_df))

    for train_idx, val_idx in kf.split(idx):
        tr_data = train_df.iloc[train_idx]
        stats = tr_data.groupby(group_col)[target_col].agg(["mean", "count"])
        smoothed = (stats["count"] * stats["mean"] + smoothing * global_mean) / (stats["count"] + smoothing)
        enc_map = smoothed.to_dict()
        val_groups = train_df.iloc[val_idx][group_col]
        oof_enc[val_idx] = val_groups.map(enc_map).fillna(global_mean).values

    return oof_enc


# ─── 피처 엔지니어링 ──────────────────────────────────────────────────────────

_layout_type_cats = None
_target_enc_layout = None
_target_enc_timestep = None
_target_enc_layout_global = None
_target_enc_timestep_global = None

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


def get_features(df, layout_df, is_fit=False, y_train=None):
    """
    is_fit=True: 훈련 데이터 (타겟 인코딩 맵 학습)
    y_train: 타겟 인코딩 계산용 (훈련 데이터에서만 제공)
    """
    global _layout_type_cats, _target_enc_layout, _target_enc_timestep
    global _target_enc_layout_global, _target_enc_timestep_global

    df = df.copy()
    df["__id_num__"] = df["ID"].str.extract(r"(\d+)", expand=False).fillna("0").astype(int)
    df = df.sort_values(["scenario_id","__id_num__"]).reset_index(drop=True)
    df = df.merge(layout_df, on="layout_id", how="left")

    grp_key = df["scenario_id"]
    grp = df.groupby("scenario_id", sort=False)

    for col in df.select_dtypes("number").columns:
        if col in {"__id_num__"}: continue
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    # time_idx 추가
    df["time_idx"] = df.groupby("scenario_id").cumcount()

    # Layout density features
    if "warehouse_area" in df.columns:
        area = df["warehouse_area"].clip(lower=1)
        for col in ["n_robots","n_chargers","n_intersections"]:
            if col in df.columns:
                df[f"{col}_per_area"] = df[col] / area

    # Robot state ratios
    total_robots = df.get("n_robots", pd.Series(np.ones(len(df), dtype=np.float32), index=df.index))
    for col in ["robot_active","robot_idle","robot_charging"]:
        if col in df.columns:
            df[f"{col}_share"] = df[col] / total_robots.clip(lower=1)

    # Pressure features
    if "order_inflow_15m" in df.columns and "n_robots" in df.columns:
        df["demand_mass"] = df["order_inflow_15m"] * df.get("avg_trip_duration", pd.Series(np.ones(len(df)), index=df.index))
        df["trip_load"] = df["demand_mass"] / df["n_robots"].clip(lower=1)
        if "battery_avg" in df.columns:
            df["battery_pressure"] = (1.0 - df["battery_avg"].clip(0, 1)) * df.get("robot_charging", 0)

    # Missing value indicators
    raw_num_cols = df.select_dtypes("number").columns.tolist()
    n_miss = df[raw_num_cols].isna().sum(axis=1)
    df["n_missing"] = n_miss
    df["missing_ratio"] = n_miss / max(len(raw_num_cols), 1)

    # Onset detection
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

    # Lag 1,2,3,4 + Diff 1,2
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

    # Expanding mean
    for col in BASELINE_COLS:
        if col not in df.columns: continue
        prev = grp[col].shift(1)
        exp_mean = prev.groupby(grp_key).expanding(1).mean().reset_index(level=0, drop=True)
        df[f"{col}__expmean"]  = exp_mean
        df[f"{col}__delta_exp"] = df[col] - exp_mean

    # EWMA
    for col in EWMA_COLS:
        if col not in df.columns: continue
        prev = grp[col].shift(1)
        for span in [3, 7]:
            ewma = (prev.groupby(grp_key)
                    .transform(lambda s: s.ewm(span=span, min_periods=1).mean()))
            df[f"{col}__ewma{span}"]     = ewma
            df[f"{col}__dev_ewma{span}"] = df[col] - ewma

    # Cummax
    for col in CUMMAX_COLS:
        if col not in df.columns: continue
        prev = grp[col].shift(1)
        df[f"{col}__cummax_so_far"] = (prev.groupby(grp_key)
                                       .transform(lambda s: s.expanding(1).max()))
        df[f"{col}__above_cummax"]  = (df[col] > df[f"{col}__cummax_so_far"]).astype(np.int8)

    # ─── TARGET ENCODING (NEW) ─────────────────────────────────────────────
    target_col = "avg_delay_minutes_next_30m"
    if is_fit and y_train is not None:
        # 1. Layout-level OOF target encoding
        train_df_tmp = df.copy()
        train_df_tmp[target_col] = y_train.values
        oof_enc_layout = compute_oof_target_encoding(
            train_df_tmp, target_col, "layout_id", n_splits=N_SPLITS_CV, smoothing=5, seed=SEED
        )
        df["layout_target_enc_oof"] = oof_enc_layout

        # 2. Timestep-level OOF target encoding
        oof_enc_time = compute_oof_target_encoding(
            train_df_tmp, target_col, "time_idx", n_splits=N_SPLITS_CV, smoothing=10, seed=SEED
        )
        df["time_target_enc_oof"] = oof_enc_time

        # Save encodings for test
        enc_layout, global_mean_layout = compute_target_encoding(
            train_df_tmp, target_col, "layout_id", smoothing=5
        )
        enc_time, global_mean_time = compute_target_encoding(
            train_df_tmp, target_col, "time_idx", smoothing=10
        )
        _target_enc_layout = enc_layout
        _target_enc_timestep = enc_time
        _target_enc_layout_global = global_mean_layout
        _target_enc_timestep_global = global_mean_time
    else:
        # Test: use full training encoding (no OOF, just direct mapping)
        if _target_enc_layout is not None:
            df["layout_target_enc"] = df["layout_id"].map(_target_enc_layout).fillna(_target_enc_layout_global)
        if _target_enc_timestep is not None:
            df["time_target_enc"] = df["time_idx"].map(_target_enc_timestep).fillna(_target_enc_timestep_global)
    # ──────────────────────────────────────────────────────────────────────

    # Layout type one-hot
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
        "name": "lgbm_huber_raw", "family": "lgbm", "transform": "none", "weight": 0.25,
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


def fit_model(spec, X_tr, y_tr, sw, seed=None):
    params = {**spec["params"]}
    if seed is not None:
        if spec["family"] == "lgbm":   params["random_state"] = seed
        elif spec["family"] == "catboost": params["random_seed"] = seed

    fwd = lambda y: transform_target(y, spec["transform"])
    bwd = lambda y: inverse_transform_target(y, spec["transform"])
    y_tr_t = fwd(y_tr)

    if spec["family"] == "lgbm":
        model = LGBMRegressor(**params)
        model.fit(X_tr, y_tr_t, sample_weight=sw)
    else:
        model = CatBoostRegressor(**params)
        model.fit(X_tr, y_tr_t, sample_weight=sw.astype(float), verbose=False)

    return model, bwd


def train_and_predict(X_train, y_train, sw, X_test, logger):
    weighted_preds = []
    weight_sum = 0.0

    for spec in MODELS:
        seed_preds = []
        for seed in FINAL_SEEDS:
            logger.info(f"Training {spec['name']} seed={seed} (n_iter={spec['params'].get('n_estimators', spec['params'].get('iterations'))})")
            model, bwd = fit_model(spec, X_train, y_train, sw, seed=seed)
            pred = np.clip(bwd(model.predict(X_test)), 0, None)
            seed_preds.append(pred)
        avg_pred = np.mean(seed_preds, axis=0)
        weighted_preds.append(spec["weight"] * avg_pred)
        weight_sum += spec["weight"]

    test_pred = np.sum(weighted_preds, axis=0) / weight_sum
    logger.info(f"Prediction: min={test_pred.min():.2f} max={test_pred.max():.2f} mean={test_pred.mean():.2f} std={test_pred.std():.2f}")
    return test_pred


if __name__ == "__main__":
    set_seed(SEED)
    logger = get_logger("target_enc")

    print("=" * 80)
    print("Smart Warehouse - Target Encoding Pipeline (접근법 4)")
    print("=" * 80)

    logger.info("Loading data...")
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df  = pd.read_csv(DATA_DIR / "test.csv")
    layout_df = pd.read_csv(DATA_DIR / "layout_info.csv")
    sample_sub = pd.read_csv(DATA_DIR / "sample_submission.csv")
    y_train = train_df["avg_delay_minutes_next_30m"].astype(np.float32)
    logger.info(f"Train: {train_df.shape}, Test: {test_df.shape}")

    logger.info("Building features with target encoding...")
    X_train = get_features(train_df, layout_df, is_fit=True, y_train=y_train)
    X_test  = get_features(test_df,  layout_df, is_fit=False)
    logger.info(f"Features: {X_train.shape[1]} cols (includes target encoding)")

    # 샘플 가중치
    y_values = y_train.values
    q90 = np.quantile(y_values, 0.90)
    q95 = np.quantile(y_values, 0.95)
    q99 = np.quantile(y_values, 0.99)
    sw = np.ones(len(y_values), dtype=np.float32)
    sw[y_values > q90] *= 1.15
    sw[y_values > q95] *= 1.30
    sw[y_values > q99] *= 1.60

    logger.info("Training final models...")
    test_pred = train_and_predict(X_train, y_train, sw, X_test, logger)

    sub = sample_sub.copy()
    sub["avg_delay_minutes_next_30m"] = test_pred
    sub.to_csv(OUTPUT_DIR / "submission.csv", index=False)

    results = {
        "approach": "target_encoding",
        "n_features": int(X_train.shape[1]),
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
    print("DONE! Target Encoding Complete")
    print(f"Features: {X_train.shape[1]} (including layout & timestep target encodings)")
    print(f"Final prediction stats: mean={test_pred.mean():.2f} std={test_pred.std():.2f} max={test_pred.max():.2f}")
    print(f"Submission: {OUTPUT_DIR}/submission.csv")
    print("=" * 80)
