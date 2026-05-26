"""
[제출 이력]
  5차 제출: 2track(log×0.8+raw×0.2) + LSTM1 50/50 blend → LB 10.1873

V4 Log Tree: 저쪽 팀 검증된 log+raw 0.8/0.2 블렌드 전략 적용
- 저쪽 팀: log×0.8 + raw×0.2 → LB=10.15795 (물리피처 없음, LSTM 없음)
- 우리: 동일 전략 + 물리피처(charger_util 등) + LSTM_v1 다양성
- V4 raw tree 예측값 이미 있음 → 여기선 log 버전만 훈련
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, json, time
from pathlib import Path
from sklearn.model_selection import GroupKFold
import lightgbm as lgb
import xgboost as xgb
import catboost as cb

DATA_DIR   = Path("./open (1)")
OUTPUT_DIR = Path("./submission_output_v4_log_tree")
OUTPUT_DIR.mkdir(exist_ok=True)

SEQ_COLS = [
    "order_inflow_15m","unique_sku_15m","robot_active","robot_idle",
    "robot_charging","battery_mean","battery_std","low_battery_ratio",
    "charge_queue_length","avg_charge_wait","congestion_score",
    "max_zone_density","blocked_path_15m","near_collision_15m",
    "fault_count_15m","avg_recovery_time","task_reassign_15m",
    "replenishment_overlap","pack_utilization","loading_dock_util",
    "staging_area_util","label_print_queue",
]

EXP_COLS = [
    "order_inflow_15m","pack_utilization","congestion_score",
    "robot_active","battery_mean","charge_queue_length",
    "fault_count_15m","robot_charging",
]

def make_features(df, layout_df):
    df = df.copy()
    df["__n__"] = df["ID"].str.extract(r"(\d+)", expand=False).fillna("0").astype(int)
    df = df.sort_values(["scenario_id","__n__"]).reset_index(drop=True)
    df = df.merge(layout_df, on="layout_id", how="left")
    df["time_idx"]       = df.groupby("scenario_id").cumcount()
    df["time_frac"]      = df["time_idx"] / 24.0
    df["time_remaining"] = 24 - df["time_idx"]

    num_cols = [c for c in df.select_dtypes(include="number").columns
                if c not in {"avg_delay_minutes_next_30m","__n__"}]
    for c in num_cols:
        if df[c].isna().any():
            df[c] = df[c].fillna(df[c].median())

    grp = df.groupby("scenario_id")

    for col in SEQ_COLS:
        if col not in df.columns: continue
        g = grp[col]
        lag1 = g.shift(1).fillna(0)
        lag2 = g.shift(2).fillna(0)
        df[f"{col}__lag1"]  = lag1
        df[f"{col}__lag2"]  = lag2
        df[f"{col}__diff1"] = df[col] - lag1
        df[f"{col}__lead1"] = g.shift(-1).fillna(0)
        df[f"{col}__lead2"] = g.shift(-2).fillna(0)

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

    for col in EXP_COLS:
        if col not in df.columns: continue
        df[f"{col}__expmean"]       = (grp[col].shift(1).fillna(0)
                                       .transform(lambda x: x.ewm(alpha=0.3, adjust=False).mean()))
        df[f"{col}__delta_expmean"] = df[col] - df[f"{col}__expmean"]

    if "order_inflow_15m" in df.columns:
        g_order = grp["order_inflow_15m"]
        df["order_inflow__cummax"] = g_order.shift(1).transform(lambda x: x.expanding().max())
        df["order_inflow__spike"]  = (df["order_inflow_15m"] -
            g_order.shift(1).transform(lambda x: x.rolling(5, min_periods=1).mean())).clip(lower=0)

    if "charger_count" in df.columns:
        df["charger_util"]       = df["robot_charging"] / df["charger_count"].clip(lower=1)
        df["charge_queue_ratio"] = df["charge_queue_length"] / df["charger_count"].clip(lower=1)
        df["charger_excess"]     = (df["charge_queue_length"] - df["charger_count"]).clip(lower=0)

    if "robot_total" in df.columns:
        df["robot_util"]       = df["robot_active"] / df["robot_total"].clip(lower=1)
        df["robot_idle_ratio"] = df["robot_idle"] / df["robot_total"].clip(lower=1)
        df["area_per_robot"]   = df["floor_area_sqm"] / df["robot_total"].clip(lower=1)

    if "pack_station_count" in df.columns:
        df["order_per_station"] = df["order_inflow_15m"] / df["pack_station_count"].clip(lower=1)

    if "order_inflow_15m" in df.columns and "robot_active" in df.columns:
        eff = df["robot_active"] * (1 - df["congestion_score"].clip(0,100)/100)
        df["eff_cap"]   = eff
        df["cum_in"]    = grp["order_inflow_15m"].cumsum()
        df["cum_cap"]   = grp["eff_cap"].cumsum()
        df["queue_est"] = (df["cum_in"] - df["cum_cap"]).clip(lower=0)
        df["load_rt"]   = df["order_inflow_15m"] / eff.clip(lower=0.1)
        if "robot_total" in df.columns:
            df["capacity_stress"] = df["order_inflow_15m"] / eff.clip(lower=0.1)
            df["queue_per_robot"] = df["queue_est"] / df["robot_total"].clip(lower=1)

    if "battery_mean" in df.columns:
        df["battery_below_44"] = (44.0 - df["battery_mean"]).clip(lower=0)
        if "charger_count" in df.columns:
            df["robot_crisis"] = df["battery_below_44"] * df["charge_queue_ratio"].fillna(0)

    if "fault_count_15m" in df.columns and "order_inflow_15m" in df.columns:
        df["fault_order_interact"] = df["fault_count_15m"] * df["order_inflow_15m"]

    for col in ["order_inflow_15m","congestion_score","fault_count_15m",
                "charger_util","charge_queue_ratio","robot_util","capacity_stress"]:
        if col not in df.columns: continue
        df[f"{col}__sc_mean"] = grp[col].transform("mean")
        df[f"{col}__sc_max"]  = grp[col].transform("max")
        df[f"{col}__sc_std"]  = grp[col].transform("std").fillna(0)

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

    X      = tr_df[feat_cols].values.astype(np.float32)
    y_raw  = tr_df["avg_delay_minutes_next_30m"].values.astype(np.float32)
    y_log  = np.log1p(y_raw)        # log 버전 타깃
    X_te   = te_df[feat_cols].values.astype(np.float32)
    groups = tr_df["scenario_id"].values

    print(f"Features: {len(feat_cols)}")
    print(f"Train: {X.shape}  Test: {X_te.shape}")

    N_FOLDS = 5
    gkf = GroupKFold(n_splits=N_FOLDS)

    oof_lgb  = np.zeros(len(X))
    oof_xgb  = np.zeros(len(X))
    oof_cat  = np.zeros(len(X))
    test_lgb = np.zeros(len(X_te))
    test_xgb = np.zeros(len(X_te))
    test_cat = np.zeros(len(X_te))
    cv_maes  = []

    # log1p 타깃으로 학습, 예측 시 expm1 역변환
    lgb_params = {
        "objective": "regression_l1",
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
    xgb_params = {
        "objective": "reg:absoluteerror",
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

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X, y_raw, groups)):
        print(f"\n=== Fold {fold+1}/{N_FOLDS} ===")
        Xtr, ytr_log = X[tr_idx], y_log[tr_idx]
        Xva, yva_raw = X[va_idx], y_raw[va_idx]

        # LightGBM (log1p 타깃)
        dtrain = lgb.Dataset(Xtr, ytr_log, feature_name=feat_cols)
        dval   = lgb.Dataset(Xva, np.log1p(yva_raw), feature_name=feat_cols, reference=dtrain)
        m_lgb  = lgb.train(lgb_params, dtrain, valid_sets=[dval],
                           callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(500)])
        oof_lgb[va_idx]  = np.expm1(m_lgb.predict(Xva)).clip(0)
        test_lgb        += np.expm1(m_lgb.predict(X_te)).clip(0) / N_FOLDS

        # XGBoost (log1p 타깃)
        m_xgb = xgb.XGBRegressor(**xgb_params, early_stopping_rounds=100)
        m_xgb.fit(Xtr, ytr_log, eval_set=[(Xva, np.log1p(yva_raw))], verbose=False)
        oof_xgb[va_idx]  = np.expm1(m_xgb.predict(Xva)).clip(0)
        test_xgb        += np.expm1(m_xgb.predict(X_te)).clip(0) / N_FOLDS

        # CatBoost (log1p 타깃)
        m_cat = cb.CatBoostRegressor(
            loss_function="MAE", eval_metric="MAE",
            iterations=3000, learning_rate=0.04,
            depth=7, l2_leaf_reg=3,
            early_stopping_rounds=100, verbose=0, thread_count=4,
        )
        m_cat.fit(Xtr, ytr_log, eval_set=(Xva, np.log1p(yva_raw)))
        oof_cat[va_idx]  = np.expm1(m_cat.predict(Xva)).clip(0)
        test_cat        += np.expm1(m_cat.predict(X_te)).clip(0) / N_FOLDS

        oof_blend = (oof_lgb[va_idx] + oof_xgb[va_idx] + oof_cat[va_idx]) / 3
        mae = np.mean(np.abs(oof_blend - yva_raw))
        cv_maes.append(mae)
        print(f"  LGB={np.mean(np.abs(oof_lgb[va_idx]-yva_raw)):.4f}  "
              f"XGB={np.mean(np.abs(oof_xgb[va_idx]-yva_raw)):.4f}  "
              f"CAT={np.mean(np.abs(oof_cat[va_idx]-yva_raw)):.4f}  blend={mae:.4f}")

    oof_log  = (oof_lgb + oof_xgb + oof_cat) / 3
    test_log = (test_lgb + test_xgb + test_cat) / 3
    log_cv   = np.mean(np.abs(oof_log - y_raw))
    print(f"\n=== V4 Log Tree CV: {np.mean(cv_maes):.4f} | OOF MAE: {log_cv:.4f} ===")
    print(f"Log pred: mean={test_log.mean():.2f}  max={test_log.max():.2f}")

    # ── ID 순서 정렬 (te_df 순서 → sample_submission 순서) ────────
    te_df_reset = te_df.reset_index(drop=True)
    id_map = {row["ID"]: idx for idx, row in te_df_reset.iterrows()}
    test_log_ordered = np.array([test_log[id_map[rid]] for rid in sample["ID"]])

    # standalone log submission 저장
    sub_log = sample.copy()
    sub_log["avg_delay_minutes_next_30m"] = test_log_ordered.clip(0)
    sub_log.to_csv(OUTPUT_DIR / "submission.csv", index=False)
    print(f"Log standalone: mean={test_log_ordered.mean():.2f}  max={test_log_ordered.max():.2f}")

    # ── 저쪽 팀 검증된 α=0.20 블렌드 ─────────────────────────────
    v4_raw = pd.read_csv("./submission_output_v4_tree/submission.csv")
    raw_pred = v4_raw["avg_delay_minutes_next_30m"].values   # 이미 sample 순서

    ALPHA = 0.20   # 저쪽 팀 최적값
    test_2track = (1-ALPHA)*test_log_ordered + ALPHA*raw_pred   # 둘 다 sample 순서
    print(f"\n2-track (log×0.8+raw×0.2): mean={test_2track.mean():.2f}  max={test_2track.max():.2f}")

    # ── LSTM_v1 추가 블렌드 ───────────────────────────────────────
    lstm_v1 = pd.read_csv("./submission_output_lstm/submission.csv")["avg_delay_minutes_next_30m"].values

    blends = {
        "2track_only":           test_2track,
        "2track_LSTM1_50_50":    0.50*test_2track + 0.50*lstm_v1,
        "2track_LSTM1_60_40":    0.60*test_2track + 0.40*lstm_v1,
        "2track_LSTM1_70_30":    0.70*test_2track + 0.30*lstm_v1,
    }

    out_dir = Path("./submission_output_final_v4")
    out_dir.mkdir(exist_ok=True)

    ref = pd.read_csv("./submission_output_final_best/pb102+LSTM_v1_50_50/submission.csv")["avg_delay_minutes_next_30m"].values
    print(f"\n{'조합':<30} mean   max    corr")
    print("-"*60)
    best_name, best_pred = None, None
    for name, pred in blends.items():
        corr = np.corrcoef(pred, ref)[0,1]
        sub = sample.copy()
        sub["avg_delay_minutes_next_30m"] = pred.clip(0)
        sub.to_csv(out_dir / f"{name}.csv", index=False)
        print(f"{name:<30} {pred.mean():.2f}  {pred.max():.2f}  {corr:.4f}")
        if name == "2track_LSTM1_50_50":
            best_name, best_pred = name, pred

    json.dump({
        "log_cv": float(log_cv),
        "raw_cv": 8.7840,
        "alpha": ALPHA,
        "blends": list(blends.keys()),
        "recommended": "2track_LSTM1_50_50"
    }, open(out_dir / "summary.json", "w"), indent=2)

    print(f"\n★ 추천 제출: {out_dir}/2track_LSTM1_50_50.csv")
    print(f"Elapsed: {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
