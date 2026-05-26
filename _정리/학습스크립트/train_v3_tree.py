"""
V3 Tree Model: 물리 피처 + Raw MAE 직접 학습
핵심 개선:
1. charger_util, robot_util 등 정규화 용량 피처 (charger_count, robot_total 활용)
2. log1p 변환 없이 raw MAE로 직접 학습 → 테스트 메트릭과 동일
3. 시나리오 단위 GroupKFold (리크 없음)
4. 극단값 핵심 피처: order_inflow 누적 스트레스
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, json, time
from pathlib import Path
from sklearn.model_selection import GroupKFold
import lightgbm as lgb
import xgboost as xgb
import catboost as cb

DATA_DIR   = Path("./open (1)")
OUTPUT_DIR = Path("./submission_output_v3_tree")
OUTPUT_DIR.mkdir(exist_ok=True)

DEVICE = "cpu"

SEQ_COLS = [
    "order_inflow_15m","unique_sku_15m","robot_active","robot_idle",
    "robot_charging","battery_mean","battery_std","low_battery_ratio",
    "charge_queue_length","avg_charge_wait","congestion_score",
    "max_zone_density","blocked_path_15m","near_collision_15m",
    "fault_count_15m","avg_recovery_time","task_reassign_15m",
    "replenishment_overlap","pack_utilization","loading_dock_util",
    "staging_area_util","label_print_queue",
]

def make_features(df, layout_df):
    df = df.copy()
    df["__n__"] = df["ID"].str.extract(r"(\d+)", expand=False).fillna("0").astype(int)
    df = df.sort_values(["scenario_id","__n__"]).reset_index(drop=True)
    df = df.merge(layout_df, on="layout_id", how="left")

    # 시간 피처
    df["time_idx"]       = df.groupby("scenario_id").cumcount()
    df["time_frac"]      = df["time_idx"] / 24.0
    df["time_remaining"] = 24 - df["time_idx"]

    # 결측 처리
    num_cols = [c for c in df.select_dtypes(include="number").columns
                if c not in {"avg_delay_minutes_next_30m","__n__"}]
    for c in num_cols:
        if df[c].isna().any():
            df[c] = df[c].fillna(df[c].median())

    grp = df.groupby("scenario_id")

    # ── 기본 lag/diff/lead ─────────────────────────────────────────
    for col in SEQ_COLS:
        if col not in df.columns: continue
        g = grp[col]
        lag1 = g.shift(1).fillna(0)
        lag2 = g.shift(2).fillna(0)
        df[f"{col}__lag1"]  = lag1
        df[f"{col}__lag2"]  = lag2
        df[f"{col}__diff1"] = df[col] - lag1
        df[f"{col}__lead1"] = g.shift(-1).fillna(0)
        df[f"{col}__lead2"] = g.shift(-2).fillna(0)  # +1 선행 피처

    # ── 롤링 통계 ──────────────────────────────────────────────────
    for col in ["order_inflow_15m","robot_active","congestion_score",
                "charge_queue_length","fault_count_15m","pack_utilization",
                "robot_charging","battery_mean"]:
        if col not in df.columns: continue
        lag_vals = grp[col].shift(1)
        df[f"{col}__roll3"]    = lag_vals.transform(lambda x: x.rolling(3, min_periods=1).mean())
        df[f"{col}__rollmax3"] = lag_vals.transform(lambda x: x.rolling(3, min_periods=1).max())
        df[f"{col}__rollstd3"] = lag_vals.transform(lambda x: x.rolling(3, min_periods=1).std().fillna(0))
        df[f"{col}__roll5"]    = lag_vals.transform(lambda x: x.rolling(5, min_periods=1).mean())
        df[f"{col}__rollmax5"] = lag_vals.transform(lambda x: x.rolling(5, min_periods=1).max())

    # ── 극단값 핵심: order_inflow 누적 스트레스 ───────────────────
    if "order_inflow_15m" in df.columns:
        g_order = grp["order_inflow_15m"]
        df["order_inflow__cummax"]   = g_order.shift(1).transform(lambda x: x.expanding().max())
        df["order_inflow__spike"]    = (df["order_inflow_15m"] -
            g_order.shift(1).transform(lambda x: x.rolling(5, min_periods=1).mean())).clip(lower=0)

    # ── 새 물리 피처 (charger_count, robot_total 정규화) ──────────
    if "charger_count" in df.columns:
        df["charger_util"]       = df["robot_charging"] / df["charger_count"].clip(lower=1)
        df["charge_queue_ratio"] = df["charge_queue_length"] / df["charger_count"].clip(lower=1)
        df["charger_excess"]     = (df["charge_queue_length"] - df["charger_count"]).clip(lower=0)

    if "robot_total" in df.columns:
        df["robot_util"]         = df["robot_active"] / df["robot_total"].clip(lower=1)
        df["robot_idle_ratio"]   = df["robot_idle"] / df["robot_total"].clip(lower=1)
        df["area_per_robot"]     = df["floor_area_sqm"] / df["robot_total"].clip(lower=1)

    if "pack_station_count" in df.columns:
        df["order_per_station"]  = df["order_inflow_15m"] / df["pack_station_count"].clip(lower=1)

    # ── 복합 스트레스 피처 ─────────────────────────────────────────
    if "order_inflow_15m" in df.columns and "robot_active" in df.columns:
        eff = df["robot_active"] * (1 - df["congestion_score"].clip(0,100)/100)
        df["eff_cap"]            = eff
        df["cum_in"]             = grp["order_inflow_15m"].cumsum()
        df["cum_cap"]            = grp["eff_cap"].cumsum()
        df["queue_est"]          = (df["cum_in"] - df["cum_cap"]).clip(lower=0)
        df["load_rt"]            = df["order_inflow_15m"] / eff.clip(lower=0.1)
        # 물리 정규화: 로봇당 주문
        if "robot_total" in df.columns:
            df["capacity_stress"] = df["order_inflow_15m"] / (eff.clip(lower=0.1))
            df["queue_per_robot"] = df["queue_est"] / df["robot_total"].clip(lower=1)

    if "battery_mean" in df.columns:
        df["battery_below_44"]   = (44.0 - df["battery_mean"]).clip(lower=0)
        if "charger_count" in df.columns:
            df["robot_crisis"]   = df["battery_below_44"] * df["charge_queue_ratio"].fillna(0)

    if "fault_count_15m" in df.columns and "order_inflow_15m" in df.columns:
        df["fault_order_interact"] = df["fault_count_15m"] * df["order_inflow_15m"]

    # ── 시나리오 통계 피처 (전체 시나리오 맥락) ─────────────────
    for col in ["order_inflow_15m","congestion_score","fault_count_15m",
                "charger_util","charge_queue_ratio","robot_util","capacity_stress"]:
        if col not in df.columns: continue
        df[f"{col}__sc_mean"] = grp[col].transform("mean")
        df[f"{col}__sc_max"]  = grp[col].transform("max")
        df[f"{col}__sc_std"]  = grp[col].transform("std").fillna(0)

    # ── layout_type 더미 ──────────────────────────────────────────
    if "layout_type" in df.columns:
        cats = sorted(layout_df["layout_type"].dropna().astype(str).unique())
        dum  = pd.get_dummies(
            pd.Categorical(df["layout_type"].astype(str), categories=cats),
            prefix="lt", dummy_na=False).astype(np.float32)
        df = pd.concat([df, dum], axis=1)

    return df


def main():
    t0 = time.time()
    print("Loading data...")
    train_df  = pd.read_csv(DATA_DIR / "train.csv")
    test_df   = pd.read_csv(DATA_DIR / "test.csv")
    layout_df = pd.read_csv(DATA_DIR / "layout_info.csv")
    sample    = pd.read_csv(DATA_DIR / "sample_submission.csv")

    print("Building features...")
    tr_df = make_features(train_df, layout_df)
    te_df = make_features(test_df,  layout_df)

    excl = {"ID","scenario_id","layout_id","avg_delay_minutes_next_30m","layout_type","__n__"}
    feat_cols = [c for c in tr_df.columns
                 if c not in excl and not pd.api.types.is_object_dtype(tr_df[c])]
    for col in feat_cols:
        if col not in te_df.columns: te_df[col] = 0.0

    for col in feat_cols:
        tr_df[col] = tr_df[col].fillna(tr_df[col].median())
        te_df[col] = te_df[col].fillna(tr_df[col].median())

    X = tr_df[feat_cols].values.astype(np.float32)
    y = tr_df["avg_delay_minutes_next_30m"].values.astype(np.float32)  # RAW (no log)
    X_te = te_df[feat_cols].values.astype(np.float32)
    groups = tr_df["scenario_id"].values

    print(f"Features: {len(feat_cols)}  (V1 대비 +{len(feat_cols)-180:+d} 추정)")
    print(f"Train: {X.shape}  Test: {X_te.shape}")
    print(f"Target: mean={y.mean():.2f}  std={y.std():.2f}  max={y.max():.2f}")

    N_FOLDS = 5
    gkf = GroupKFold(n_splits=N_FOLDS)

    oof_lgb  = np.zeros(len(X))
    oof_xgb  = np.zeros(len(X))
    oof_cat  = np.zeros(len(X))
    test_lgb = np.zeros(len(X_te))
    test_xgb = np.zeros(len(X_te))
    test_cat = np.zeros(len(X_te))
    cv_maes  = []

    # LightGBM params - raw MAE
    lgb_params = {
        "objective": "regression_l1",   # MAE 직접
        "metric": "mae",
        "n_estimators": 3000,
        "learning_rate": 0.04,
        "num_leaves": 255,
        "min_child_samples": 20,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l1": 0.1,
        "lambda_l2": 0.1,
        "verbose": -1,
        "n_jobs": 4,
    }

    # XGBoost params - raw MAE
    xgb_params = {
        "objective": "reg:absoluteerror",  # XGBoost raw MAE
        "n_estimators": 3000,
        "learning_rate": 0.04,
        "max_depth": 7,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 0.1,
        "tree_method": "hist",
        "n_jobs": 4,
        "verbosity": 0,
    }

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X, y, groups)):
        print(f"\n=== Fold {fold+1}/{N_FOLDS} ===")
        Xtr, ytr = X[tr_idx], y[tr_idx]
        Xva, yva = X[va_idx], y[va_idx]

        # LightGBM
        dtrain_lgb = lgb.Dataset(Xtr, ytr, feature_name=feat_cols)
        dval_lgb   = lgb.Dataset(Xva, yva, feature_name=feat_cols, reference=dtrain_lgb)
        m_lgb = lgb.train(
            lgb_params, dtrain_lgb,
            valid_sets=[dval_lgb],
            callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(500)]
        )
        oof_lgb[va_idx]  = m_lgb.predict(Xva).clip(0)
        test_lgb        += m_lgb.predict(X_te).clip(0) / N_FOLDS

        # XGBoost
        m_xgb = xgb.XGBRegressor(**xgb_params, early_stopping_rounds=100)
        m_xgb.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
        oof_xgb[va_idx]  = m_xgb.predict(Xva).clip(0)
        test_xgb        += m_xgb.predict(X_te).clip(0) / N_FOLDS

        # CatBoost (MAE)
        m_cat = cb.CatBoostRegressor(
            loss_function="MAE", eval_metric="MAE",
            iterations=3000, learning_rate=0.04,
            depth=7, l2_leaf_reg=3,
            early_stopping_rounds=100,
            verbose=0, thread_count=4,
        )
        m_cat.fit(Xtr, ytr, eval_set=(Xva, yva))
        oof_cat[va_idx]  = m_cat.predict(Xva).clip(0)
        test_cat        += m_cat.predict(X_te).clip(0) / N_FOLDS

        # Blend
        oof_blend = (oof_lgb[va_idx] + oof_xgb[va_idx] + oof_cat[va_idx]) / 3
        mae = np.mean(np.abs(oof_blend - yva))
        cv_maes.append(mae)
        lgb_mae = np.mean(np.abs(oof_lgb[va_idx] - yva))
        xgb_mae = np.mean(np.abs(oof_xgb[va_idx] - yva))
        cat_mae = np.mean(np.abs(oof_cat[va_idx] - yva))
        print(f"  LGB={lgb_mae:.4f}  XGB={xgb_mae:.4f}  CAT={cat_mae:.4f}  blend={mae:.4f}")

    # 최종 블렌드
    oof_final  = (oof_lgb + oof_xgb + oof_cat) / 3
    test_final = (test_lgb + test_xgb + test_cat) / 3

    oof_mae = np.mean(np.abs(oof_final - y))
    print(f"\n=== V3 Tree CV: {np.mean(cv_maes):.4f} | OOF MAE: {oof_mae:.4f} ===")
    print(f"Test: mean={test_final.mean():.2f}  std={test_final.std():.2f}  max={test_final.max():.2f}")

    sub = sample.copy()
    sub["avg_delay_minutes_next_30m"] = [test_final[te_df[te_df["ID"]==rid].index[0]]
                                          for rid in sample["ID"]]
    sub.to_csv(OUTPUT_DIR / "submission.csv", index=False)

    json.dump({
        "cv_mae": float(np.mean(cv_maes)),
        "oof_mae": float(oof_mae),
        "per_fold": [float(x) for x in cv_maes],
        "test_mean": float(test_final.mean()),
        "test_max":  float(test_final.max()),
        "features":  len(feat_cols),
        "key_changes": ["raw_mae_loss", "charger_util", "robot_util",
                        "order_per_station", "charge_queue_ratio",
                        "scene_level_stats", "rollmax5", "lead2"]
    }, open(OUTPUT_DIR / "summary.json", "w"), indent=2)

    print(f"Saved → {OUTPUT_DIR}/submission.csv")
    print(f"Elapsed: {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
