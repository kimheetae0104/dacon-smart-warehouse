"""
V5 Tree: 두 가지 핵심 문제 직접 해결
==============================================
문제 1: q99+ 극단값 bias=-142 → Quantile Regression 블렌드
  - 기본 모델(MAE) + q95 quantile 모델 학습
  - 예측값 높은 구간에서 quantile 예측으로 보정

문제 2: Unseen 레이아웃 MAE≈11.5 → Layout Embedding
  - train 레이아웃별 타깃 통계 계산
  - test unseen 레이아웃 → KNN으로 nearest train 레이아웃 찾기
  - nearest 레이아웃 통계를 피처로 추가
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, json, time
from pathlib import Path
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
import xgboost as xgb
import catboost as cb

DATA_DIR   = Path("./open (1)")
OUTPUT_DIR = Path("./submission_output_v5_tree")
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


def build_layout_embedding(train_df, test_df, layout_df):
    """
    Layout Embedding: unseen 레이아웃에 nearest train 레이아웃 통계 부여

    접근법:
    1. train 레이아웃별 타깃 평균/표준편차/분위수 계산
    2. 레이아웃 물리 피처로 KNN 구성
    3. 모든 레이아웃(seen/unseen 모두)에 nearest-K 통계 부여
    """
    print("Building layout embedding...")

    # 1. train 레이아웃별 타깃 통계
    layout_target = train_df.groupby("layout_id")["avg_delay_minutes_next_30m"].agg(
        layout_target_mean   = "mean",
        layout_target_std    = "std",
        layout_target_median = "median",
        layout_target_q90    = lambda x: x.quantile(0.90),
        layout_target_q99    = lambda x: x.quantile(0.99),
        layout_target_max    = "max",
    ).reset_index()
    layout_target["layout_target_std"] = layout_target["layout_target_std"].fillna(0)

    # 2. 레이아웃 물리 피처 (KNN용)
    layout_feat_cols = [c for c in layout_df.columns
                        if c not in {"layout_id","layout_type"}
                        and pd.api.types.is_numeric_dtype(layout_df[c])]
    layout_feats = layout_df[["layout_id"] + layout_feat_cols].copy()
    layout_feats[layout_feat_cols] = layout_feats[layout_feat_cols].fillna(
        layout_feats[layout_feat_cols].median())

    # 3. train 레이아웃만으로 KNN 구성
    train_layouts = layout_target["layout_id"].unique()
    train_layout_feats = layout_feats[layout_feats["layout_id"].isin(train_layouts)]
    train_layout_feats = train_layout_feats.merge(layout_target, on="layout_id")

    scaler = StandardScaler()
    X_train_l = scaler.fit_transform(train_layout_feats[layout_feat_cols].values)

    K = min(5, len(train_layout_feats))
    knn = NearestNeighbors(n_neighbors=K, metric="euclidean")
    knn.fit(X_train_l)

    # 4. 모든 레이아웃에 대해 nearest K train 레이아웃 통계 계산
    all_layouts = layout_feats["layout_id"].unique()
    all_layout_feats = layout_feats.copy()
    X_all_l = scaler.transform(all_layout_feats[layout_feat_cols].values)

    distances, indices = knn.kneighbors(X_all_l)

    stat_cols = ["layout_target_mean","layout_target_std","layout_target_q90",
                 "layout_target_q99","layout_target_max"]
    stat_vals = train_layout_feats[stat_cols].values  # shape: (n_train_layouts, n_stats)

    embedding_rows = []
    for i, lid in enumerate(all_layout_feats["layout_id"].values):
        nn_idx  = indices[i]
        nn_dist = distances[i]
        # 거리 가중 평균 (가까울수록 가중치 높음)
        w = 1.0 / (nn_dist + 1e-6)
        w = w / w.sum()
        weighted_stats = (stat_vals[nn_idx] * w[:, None]).sum(axis=0)

        row = {"layout_id": lid}
        for j, col in enumerate(stat_cols):
            row[f"nn_{col}"] = weighted_stats[j]

        # seen 여부
        row["layout_is_seen"] = int(lid in train_layouts)
        embedding_rows.append(row)

    embed_df = pd.DataFrame(embedding_rows)

    # seen 레이아웃은 자기 자신 통계도 추가
    embed_df = embed_df.merge(layout_target, on="layout_id", how="left")

    n_unseen = (~embed_df["layout_is_seen"].astype(bool)).sum()
    print(f"  Total layouts: {len(embed_df)}  Unseen: {n_unseen}")
    print(f"  Seen target mean: {embed_df[embed_df['layout_is_seen']==1]['layout_target_mean'].mean():.2f}")
    print(f"  Unseen NN mean:   {embed_df[embed_df['layout_is_seen']==0]['nn_layout_target_mean'].mean():.2f}")

    return embed_df


def make_features(df, layout_df, embed_df):
    df = df.copy()
    df["__n__"] = df["ID"].str.extract(r"(\d+)", expand=False).fillna("0").astype(int)
    df = df.sort_values(["scenario_id","__n__"]).reset_index(drop=True)
    df = df.merge(layout_df, on="layout_id", how="left")
    df = df.merge(embed_df, on="layout_id", how="left")   # layout embedding 합치기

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
        g    = grp[col]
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
        lv = grp[col].shift(1)
        df[f"{col}__roll3"]    = lv.transform(lambda x: x.rolling(3, min_periods=1).mean())
        df[f"{col}__rollmax3"] = lv.transform(lambda x: x.rolling(3, min_periods=1).max())
        df[f"{col}__rollstd3"] = lv.transform(lambda x: x.rolling(3, min_periods=1).std().fillna(0))
        df[f"{col}__roll5"]    = lv.transform(lambda x: x.rolling(5, min_periods=1).mean())
        df[f"{col}__rollmax5"] = lv.transform(lambda x: x.rolling(5, min_periods=1).max())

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

    # ── Layout Embedding ──────────────────────────────────────────
    embed_df = build_layout_embedding(train_df, test_df, layout_df)

    print("Building features...")
    tr_df = make_features(train_df, layout_df, embed_df)
    te_df = make_features(test_df,  layout_df, embed_df)

    excl = {"ID","scenario_id","layout_id","avg_delay_minutes_next_30m","layout_type","__n__"}
    feat_cols = [c for c in tr_df.columns
                 if c not in excl and not pd.api.types.is_object_dtype(tr_df[c])]
    for col in feat_cols:
        if col not in te_df.columns: te_df[col] = 0.0
    for col in feat_cols:
        tr_df[col] = tr_df[col].fillna(tr_df[col].median())
        te_df[col] = te_df[col].fillna(tr_df[col].median())

    X      = tr_df[feat_cols].values.astype(np.float32)
    y      = tr_df["avg_delay_minutes_next_30m"].values.astype(np.float32)
    X_te   = te_df[feat_cols].values.astype(np.float32)
    groups = tr_df["scenario_id"].values

    print(f"Features: {len(feat_cols)}  (V4 {316} + layout_embed +{len(feat_cols)-316})")
    print(f"Train: {X.shape}  Test: {X_te.shape}")

    N_FOLDS = 5
    gkf     = GroupKFold(n_splits=N_FOLDS)

    # ── 기본 MAE 모델 ─────────────────────────────────────────────
    lgb_mae_params = {
        "objective": "regression_l1", "metric": "mae",
        "n_estimators": 3000, "learning_rate": 0.04,
        "num_leaves": 255, "min_child_samples": 20,
        "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1,
        "lambda_l1": 0.1, "lambda_l2": 0.1, "verbose": -1, "n_jobs": 4,
    }
    # ── Quantile 모델 (q=0.95) ────────────────────────────────────
    lgb_q95_params = {
        "objective": "quantile", "alpha": 0.95, "metric": "quantile",
        "n_estimators": 2000, "learning_rate": 0.05,
        "num_leaves": 127, "min_child_samples": 20,
        "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1,
        "lambda_l1": 0.1, "lambda_l2": 0.1, "verbose": -1, "n_jobs": 4,
    }
    xgb_params = {
        "objective": "reg:absoluteerror", "n_estimators": 3000,
        "learning_rate": 0.04, "max_depth": 7,
        "subsample": 0.8, "colsample_bytree": 0.8,
        "reg_alpha": 0.1, "reg_lambda": 0.1,
        "tree_method": "hist", "n_jobs": 4, "verbosity": 0,
    }

    oof_mae  = np.zeros(len(X))
    oof_q95  = np.zeros(len(X))
    oof_xgb  = np.zeros(len(X))
    test_mae = np.zeros(len(X_te))
    test_q95 = np.zeros(len(X_te))
    test_xgb = np.zeros(len(X_te))
    cv_maes  = []

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X, y, groups)):
        print(f"\n=== Fold {fold+1}/{N_FOLDS} ===")
        Xtr, ytr = X[tr_idx], y[tr_idx]
        Xva, yva = X[va_idx], y[va_idx]

        # MAE 모델
        dtrain = lgb.Dataset(Xtr, ytr, feature_name=feat_cols)
        dval   = lgb.Dataset(Xva, yva, feature_name=feat_cols, reference=dtrain)
        m_mae  = lgb.train(lgb_mae_params, dtrain, valid_sets=[dval],
                           callbacks=[lgb.early_stopping(100, verbose=False),
                                      lgb.log_evaluation(500)])
        oof_mae[va_idx]  = m_mae.predict(Xva).clip(0)
        test_mae        += m_mae.predict(X_te).clip(0) / N_FOLDS

        # Quantile q95 모델
        dtrain_q = lgb.Dataset(Xtr, ytr, feature_name=feat_cols)
        dval_q   = lgb.Dataset(Xva, yva, feature_name=feat_cols, reference=dtrain_q)
        m_q95    = lgb.train(lgb_q95_params, dtrain_q, valid_sets=[dval_q],
                             callbacks=[lgb.early_stopping(100, verbose=False),
                                        lgb.log_evaluation(500)])
        oof_q95[va_idx]  = m_q95.predict(Xva).clip(0)
        test_q95        += m_q95.predict(X_te).clip(0) / N_FOLDS

        # XGBoost MAE
        m_xgb = xgb.XGBRegressor(**xgb_params, early_stopping_rounds=100)
        m_xgb.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
        oof_xgb[va_idx]  = m_xgb.predict(Xva).clip(0)
        test_xgb        += m_xgb.predict(X_te).clip(0) / N_FOLDS

        # fold별 quantile boost 효과 측정
        base_blend  = (oof_mae[va_idx] + oof_xgb[va_idx]) / 2
        q95_boost   = base_blend + np.maximum(0, (oof_q95[va_idx] - base_blend) * 0.15)
        mae_base    = np.mean(np.abs(base_blend  - yva))
        mae_boosted = np.mean(np.abs(q95_boost   - yva))
        cv_maes.append(mae_boosted)

        # q99+ 구간 효과 측정
        q99_thresh = np.percentile(yva, 99)
        mask_q99   = yva >= q99_thresh
        if mask_q99.sum() > 0:
            q99_base    = np.mean(np.abs(base_blend[mask_q99]  - yva[mask_q99]))
            q99_boosted = np.mean(np.abs(q95_boost[mask_q99]   - yva[mask_q99]))
            print(f"  base={mae_base:.4f}  q95boost={mae_boosted:.4f}  "
                  f"q99+ base={q99_base:.1f} → boosted={q99_boosted:.1f}")
        else:
            print(f"  base={mae_base:.4f}  q95boost={mae_boosted:.4f}")

    # ── 최종 예측 ─────────────────────────────────────────────────
    base_test  = (test_mae + test_xgb) / 2
    final_test = base_test + np.maximum(0, (test_q95 - base_test) * 0.15)

    # ID 정렬
    te_df_reset = te_df.reset_index(drop=True)
    id_map = {row["ID"]: idx for idx, row in te_df_reset.iterrows()}
    final_ordered = np.array([final_test[id_map[rid]] for rid in sample["ID"]])
    base_ordered  = np.array([base_test[id_map[rid]]  for rid in sample["ID"]])

    oof_cv   = np.mean(cv_maes)
    oof_base = np.mean(np.abs((oof_mae + oof_xgb)/2 - y))
    print(f"\n=== V5 Tree ===")
    print(f"  Base (MAE+XGB) CV:     {oof_base:.4f}")
    print(f"  +Q95 boost CV:         {oof_cv:.4f}  (개선: {oof_base-oof_cv:+.4f})")
    print(f"  test mean={final_ordered.mean():.2f}  max={final_ordered.max():.2f}")

    sub = sample.copy()
    sub["avg_delay_minutes_next_30m"] = final_ordered.clip(0)
    sub.to_csv(OUTPUT_DIR / "submission.csv", index=False)

    # LSTM_v1 블렌드
    lstm_v1 = pd.read_csv("./submission_output_lstm/submission.csv")
    blend   = 0.5*final_ordered + 0.5*lstm_v1["avg_delay_minutes_next_30m"].values
    sub_b   = sample.copy()
    sub_b["avg_delay_minutes_next_30m"] = blend.clip(0)
    sub_b.to_csv(OUTPUT_DIR / "V5tree_LSTM1_50_50.csv", index=False)
    print(f"  +LSTM1 blend: mean={blend.mean():.2f}  max={blend.max():.2f}")

    json.dump({
        "base_cv": float(oof_base),
        "q95boost_cv": float(oof_cv),
        "improvement": float(oof_base - oof_cv),
        "test_mean": float(final_ordered.mean()),
        "test_max": float(final_ordered.max()),
        "features": len(feat_cols),
        "new": ["layout_embedding_KNN5", "quantile_q95_boost_0.15",
                "nn_layout_target_mean", "nn_layout_target_q99"]
    }, open(OUTPUT_DIR / "summary.json", "w"), indent=2)

    print(f"Saved → {OUTPUT_DIR}/submission.csv")
    print(f"Elapsed: {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
