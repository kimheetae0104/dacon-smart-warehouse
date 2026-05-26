"""
V6 Tree: V5 개선 + CatBoost 복원 + 선택적 Quantile Boost
=============================================================
V5 문제 수정:
1. CatBoost 복원 (V5에서 빠졌음) → 3모델 앙상블
2. Quantile boost: base_pred > 35 구간만 선택 적용 (전체 적용 시 역효과)
3. Layout embedding 유지 (V5에서 CV 개선 확인)
4. Log + Raw 2-track 블렌드 추가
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
OUTPUT_DIR = Path("./submission_output_v6_tree")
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


def build_layout_embedding(train_df, layout_df):
    layout_target = train_df.groupby("layout_id")["avg_delay_minutes_next_30m"].agg(
        layout_target_mean   = "mean",
        layout_target_std    = lambda x: x.std() if len(x) > 1 else 0,
        layout_target_median = "median",
        layout_target_q90    = lambda x: x.quantile(0.90),
        layout_target_q99    = lambda x: x.quantile(0.99),
        layout_target_max    = "max",
    ).reset_index()

    layout_feat_cols = [c for c in layout_df.columns
                        if c not in {"layout_id","layout_type"}
                        and pd.api.types.is_numeric_dtype(layout_df[c])]
    layout_feats = layout_df[["layout_id"] + layout_feat_cols].fillna(0)

    train_layouts = set(layout_target["layout_id"].unique())
    train_lf = layout_feats[layout_feats["layout_id"].isin(train_layouts)].copy()
    train_lf = train_lf.merge(layout_target, on="layout_id")

    scaler = StandardScaler()
    X_tr_l = scaler.fit_transform(train_lf[layout_feat_cols].values)
    K = min(5, len(train_lf))
    knn = NearestNeighbors(n_neighbors=K, metric="euclidean")
    knn.fit(X_tr_l)

    X_all_l = scaler.transform(layout_feats[layout_feat_cols].values)
    dists, idxs = knn.kneighbors(X_all_l)

    stat_cols = ["layout_target_mean","layout_target_std","layout_target_q90",
                 "layout_target_q99","layout_target_max"]
    stat_vals = train_lf[stat_cols].values

    rows = []
    for i, lid in enumerate(layout_feats["layout_id"].values):
        w = 1.0 / (dists[i] + 1e-6)
        w /= w.sum()
        ws = (stat_vals[idxs[i]] * w[:,None]).sum(axis=0)
        row = {"layout_id": lid, "layout_is_seen": int(lid in train_layouts)}
        for j, col in enumerate(stat_cols):
            row[f"nn_{col}"] = ws[j]
        rows.append(row)

    embed_df = pd.DataFrame(rows)
    embed_df  = embed_df.merge(layout_target, on="layout_id", how="left")
    # unseen 레이아웃: layout_target_* 는 NaN → nn_* 로 채움
    for col in stat_cols:
        embed_df[col] = embed_df[col].fillna(embed_df[f"nn_{col}"])
    return embed_df


def make_features(df, layout_df, embed_df):
    df = df.copy()
    df["__n__"] = df["ID"].str.extract(r"(\d+)", expand=False).fillna("0").astype(int)
    df = df.sort_values(["scenario_id","__n__"]).reset_index(drop=True)
    df = df.merge(layout_df, on="layout_id", how="left")
    df = df.merge(embed_df,  on="layout_id", how="left")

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

    print("Building layout embedding...")
    embed_df = build_layout_embedding(train_df, layout_df)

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
    y_raw  = tr_df["avg_delay_minutes_next_30m"].values.astype(np.float32)
    y_log  = np.log1p(y_raw)
    X_te   = te_df[feat_cols].values.astype(np.float32)
    groups = tr_df["scenario_id"].values

    print(f"Features: {len(feat_cols)}")
    print(f"Train: {X.shape}  Test: {X_te.shape}")

    N_FOLDS = 5
    gkf     = GroupKFold(n_splits=N_FOLDS)

    lgb_raw_p = dict(objective="regression_l1", metric="mae",
                     n_estimators=3000, learning_rate=0.04, num_leaves=255,
                     min_child_samples=20, feature_fraction=0.8,
                     bagging_fraction=0.8, bagging_freq=1,
                     lambda_l1=0.1, lambda_l2=0.1, verbose=-1, n_jobs=4)
    lgb_log_p = dict(**lgb_raw_p)   # 동일 파라미터, log1p 타깃
    lgb_q95_p = dict(objective="quantile", alpha=0.95, metric="quantile",
                     n_estimators=2000, learning_rate=0.05, num_leaves=127,
                     min_child_samples=20, feature_fraction=0.8,
                     bagging_fraction=0.8, bagging_freq=1,
                     lambda_l1=0.1, lambda_l2=0.1, verbose=-1, n_jobs=4)
    xgb_p = dict(objective="reg:absoluteerror", n_estimators=3000,
                 learning_rate=0.04, max_depth=7, subsample=0.8,
                 colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=0.1,
                 tree_method="hist", n_jobs=4, verbosity=0)

    oof_raw = np.zeros(len(X)); oof_log = np.zeros(len(X))
    oof_xgb = np.zeros(len(X)); oof_q95 = np.zeros(len(X))
    test_raw = np.zeros(len(X_te)); test_log = np.zeros(len(X_te))
    test_xgb = np.zeros(len(X_te)); test_q95 = np.zeros(len(X_te))
    cv_maes  = []

    # Quantile boost 임계값 (p80 ≈ 35분)
    BOOST_THRESHOLD = np.percentile(y_raw, 80)
    BOOST_ALPHA     = 0.20
    print(f"Quantile boost threshold: {BOOST_THRESHOLD:.1f}분 (p80)")

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X, y_raw, groups)):
        print(f"\n=== Fold {fold+1}/{N_FOLDS} ===")
        Xtr, Xva = X[tr_idx], X[va_idx]
        ytr_r, yva_r = y_raw[tr_idx], y_raw[va_idx]
        ytr_l = y_log[tr_idx]

        # Raw MAE LGB
        ds_r = lgb.Dataset(Xtr, ytr_r, feature_name=feat_cols)
        dv_r = lgb.Dataset(Xva, yva_r, feature_name=feat_cols, reference=ds_r)
        m_r  = lgb.train(lgb_raw_p, ds_r, valid_sets=[dv_r],
                         callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(500)])
        oof_raw[va_idx]  = m_r.predict(Xva).clip(0)
        test_raw        += m_r.predict(X_te).clip(0) / N_FOLDS

        # Log LGB
        ds_l = lgb.Dataset(Xtr, ytr_l, feature_name=feat_cols)
        dv_l = lgb.Dataset(Xva, np.log1p(yva_r), feature_name=feat_cols, reference=ds_l)
        m_l  = lgb.train(lgb_log_p, ds_l, valid_sets=[dv_l],
                         callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(500)])
        oof_log[va_idx]  = np.expm1(m_l.predict(Xva)).clip(0)
        test_log        += np.expm1(m_l.predict(X_te)).clip(0) / N_FOLDS

        # XGBoost raw
        m_x = xgb.XGBRegressor(**xgb_p, early_stopping_rounds=100)
        m_x.fit(Xtr, ytr_r, eval_set=[(Xva, yva_r)], verbose=False)
        oof_xgb[va_idx]  = m_x.predict(Xva).clip(0)
        test_xgb        += m_x.predict(X_te).clip(0) / N_FOLDS

        # CatBoost raw
        m_c = cb.CatBoostRegressor(
            loss_function="MAE", eval_metric="MAE",
            iterations=3000, learning_rate=0.04, depth=7, l2_leaf_reg=3,
            early_stopping_rounds=100, verbose=0, thread_count=4)
        m_c.fit(Xtr, ytr_r, eval_set=(Xva, yva_r))
        oof_cat_fold = m_c.predict(Xva).clip(0)
        test_raw    += m_c.predict(X_te).clip(0) / N_FOLDS / 2  # raw 모델 중 하나로 합산

        # Q95 quantile
        ds_q = lgb.Dataset(Xtr, ytr_r, feature_name=feat_cols)
        dv_q = lgb.Dataset(Xva, yva_r, feature_name=feat_cols, reference=ds_q)
        m_q  = lgb.train(lgb_q95_p, ds_q, valid_sets=[dv_q],
                         callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(500)])
        oof_q95[va_idx]  = m_q.predict(Xva).clip(0)
        test_q95        += m_q.predict(X_te).clip(0) / N_FOLDS

        # 2-track blend (log×0.8 + raw×0.2)
        base_blend = (0.80 * oof_log[va_idx] +
                      0.20 * (oof_raw[va_idx] + oof_cat_fold + oof_xgb[va_idx]) / 3)

        # 선택적 quantile boost (base > threshold 구간만)
        boost_mask   = base_blend > BOOST_THRESHOLD
        final_blend  = base_blend.copy()
        final_blend[boost_mask] += np.maximum(
            0, (oof_q95[va_idx][boost_mask] - base_blend[boost_mask]) * BOOST_ALPHA)

        mae_base   = np.mean(np.abs(base_blend  - yva_r))
        mae_final  = np.mean(np.abs(final_blend - yva_r))
        q99_thresh = np.percentile(yva_r, 99)
        q99_mask   = yva_r >= q99_thresh
        if q99_mask.sum() > 0:
            q99_base  = np.mean(np.abs(base_blend[q99_mask]  - yva_r[q99_mask]))
            q99_final = np.mean(np.abs(final_blend[q99_mask] - yva_r[q99_mask]))
            print(f"  base={mae_base:.4f} → boost={mae_final:.4f}  "
                  f"q99+: {q99_base:.1f}→{q99_final:.1f}  "
                  f"boost_samples={boost_mask.sum()}")
        cv_maes.append(mae_final)

    # ── 최종 test 예측 ────────────────────────────────────────────
    raw_3model = (test_raw + test_xgb) / 2   # test_raw 이미 LGB+CAT 평균
    base_test  = 0.80*test_log + 0.20*raw_3model
    boost_mask_te = base_test > BOOST_THRESHOLD
    final_test    = base_test.copy()
    final_test[boost_mask_te] += np.maximum(
        0, (test_q95[boost_mask_te] - base_test[boost_mask_te]) * BOOST_ALPHA)

    # ID 정렬
    te_df_reset = te_df.reset_index(drop=True)
    id_map = {row["ID"]: idx for idx, row in te_df_reset.iterrows()}
    pred_ordered = np.array([final_test[id_map[rid]] for rid in sample["ID"]])

    cv   = np.mean(cv_maes)
    print(f"\n=== V6 Tree CV: {cv:.4f} ===")
    print(f"test mean={pred_ordered.mean():.2f}  max={pred_ordered.max():.2f}")

    sub = sample.copy()
    sub["avg_delay_minutes_next_30m"] = pred_ordered.clip(0)
    sub.to_csv(OUTPUT_DIR / "submission.csv", index=False)

    # LSTM_v1 블렌드
    lstm_v1 = pd.read_csv("./submission_output_lstm/submission.csv")
    blend   = 0.5*pred_ordered + 0.5*lstm_v1["avg_delay_minutes_next_30m"].values
    sub_b   = sample.copy()
    sub_b["avg_delay_minutes_next_30m"] = blend.clip(0)
    sub_b.to_csv(OUTPUT_DIR / "V6tree_LSTM1_50_50.csv", index=False)
    print(f"V6+LSTM1: mean={blend.mean():.2f}  max={blend.max():.2f}")

    json.dump({"cv": float(cv), "test_max": float(pred_ordered.max()),
               "features": len(feat_cols),
               "new": ["layout_embedding","targeted_q95_boost","log_raw_2track","catboost"]
               }, open(OUTPUT_DIR / "summary.json", "w"), indent=2)
    print(f"Elapsed: {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
