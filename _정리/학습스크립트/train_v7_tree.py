"""
V7 Tree: V6 base + quantile boost 완전 제거 + 추가 피처 + 파라미터 개선
============================================================
V6 교훈:
- base CV(boost 전): ~8.7293 ← V4 log tree(8.7421)보다 개선 ✓
- quantile boost: base→boosted (8.73→8.89) 역효과 → 완전 제거
V7 목표:
1. Layout embedding 유지 (unseen 레이아웃 일반화 도움)
2. 4모델 앙상블: LGB raw + LGB log + XGB + CatBoost
3. 더 많은 상호작용 피처 (interaction features)
4. 더 많은 rounds + LR 낮춤으로 수렴 개선
5. log×0.8 + raw×0.2 2-track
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
OUTPUT_DIR = Path("./submission_output_v7_tree")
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

    # ── 시계열 피처 (lag/diff/lead/rolling) ──────────────────────────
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
        df["order_inflow__cummax"]  = g_order.shift(1).transform(lambda x: x.expanding().max())
        df["order_inflow__cumsum"]  = g_order.cumsum()
        df["order_inflow__spike"]   = (df["order_inflow_15m"] -
            g_order.shift(1).transform(lambda x: x.rolling(5, min_periods=1).mean())).clip(lower=0)

    # ── 물리 피처 ──────────────────────────────────────────────────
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
        df["cum_cap"]   = grp["eff_cap"].cumsum()
        df["cum_in"]    = grp["order_inflow_15m"].cumsum()
        df["queue_est"] = (df["cum_in"] - df["cum_cap"]).clip(lower=0)
        df["load_rt"]   = df["order_inflow_15m"] / eff.clip(lower=0.1)
        if "robot_total" in df.columns:
            df["capacity_stress"] = df["order_inflow_15m"] / eff.clip(lower=0.1)
            df["queue_per_robot"] = df["queue_est"] / df["robot_total"].clip(lower=1)

    if "battery_mean" in df.columns:
        df["battery_below_44"] = (44.0 - df["battery_mean"]).clip(lower=0)
        if "charger_count" in df.columns:
            df["robot_crisis"]    = df["battery_below_44"] * df["charge_queue_ratio"].fillna(0)
            # V7 신규: 배터리 위기 × 주문량
            df["crisis_x_order"] = df["robot_crisis"] * df["order_inflow_15m"]

    if "fault_count_15m" in df.columns and "order_inflow_15m" in df.columns:
        df["fault_order_interact"] = df["fault_count_15m"] * df["order_inflow_15m"]

    # ── V7 신규: 상호작용 피처 ────────────────────────────────────
    if all(c in df.columns for c in ["charger_util","congestion_score"]):
        # 충전 병목 × 교통 병목 복합 스트레스
        df["charger_x_congestion"] = df["charger_util"] * df["congestion_score"] / 100

    if all(c in df.columns for c in ["robot_util","order_per_station"]):
        # 로봇 가동률 × 스테이션당 주문: 처리 압력
        df["util_x_order"] = df["robot_util"] * df["order_per_station"]

    if all(c in df.columns for c in ["fault_count_15m","robot_active"]):
        # 장애 비율: 활성 로봇 대비 장애 건수
        df["fault_per_robot"] = df["fault_count_15m"] / df["robot_active"].clip(lower=1)

    if all(c in df.columns for c in ["charge_queue_ratio","battery_below_44"]):
        # 충전 대기 × 배터리 부족: 더 정교한 위기 감지
        df["charge_battery_stress"] = df["charge_queue_ratio"] * df["battery_below_44"]

    if all(c in df.columns for c in ["queue_est","pack_station_count"]):
        # 추정 대기열 / 패킹 스테이션
        df["queue_per_station"] = df["queue_est"] / df["pack_station_count"].clip(lower=1)

    if "load_rt" in df.columns:
        # 부하율 누적 평균 (시나리오 전반의 부하 추세)
        df["load_rt__sc_cummax"] = grp["load_rt"].transform(lambda x: x.expanding().max())

    # ── V7 신규: 누적 시나리오 피처 ───────────────────────────────
    if "fault_count_15m" in df.columns:
        df["fault_cumsum"] = grp["fault_count_15m"].cumsum()

    if "robot_charging" in df.columns:
        df["charging_cumsum"] = grp["robot_charging"].cumsum()

    if "congestion_score" in df.columns:
        df["congestion_cummax"] = grp["congestion_score"].transform(
            lambda x: x.expanding().max())
        df["congestion_trend"]  = (df["congestion_score"] -
            grp["congestion_score"].shift(3).fillna(0))

    # ── 시나리오 단위 통계 ─────────────────────────────────────────
    for col in ["order_inflow_15m","congestion_score","fault_count_15m",
                "charger_util","charge_queue_ratio","robot_util",
                "capacity_stress","load_rt","fault_per_robot"]:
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

    # V7 파라미터: 더 낮은 LR + 더 많은 rounds
    lgb_raw_p = dict(
        objective="regression_l1", metric="mae",
        n_estimators=5000, learning_rate=0.02, num_leaves=255,
        min_child_samples=20, feature_fraction=0.8,
        bagging_fraction=0.8, bagging_freq=1,
        lambda_l1=0.1, lambda_l2=0.1, verbose=-1, n_jobs=4
    )
    lgb_log_p = dict(**lgb_raw_p)   # 동일 파라미터, log1p 타깃
    xgb_p = dict(
        objective="reg:absoluteerror", n_estimators=5000,
        learning_rate=0.02, max_depth=7, subsample=0.8,
        colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=0.1,
        tree_method="hist", n_jobs=4, verbosity=0
    )
    cat_p = dict(
        loss_function="MAE", eval_metric="MAE",
        iterations=5000, learning_rate=0.02, depth=8, l2_leaf_reg=3,
        early_stopping_rounds=200, verbose=0, thread_count=4
    )

    oof_raw = np.zeros(len(X)); oof_log = np.zeros(len(X))
    oof_xgb = np.zeros(len(X)); oof_cat = np.zeros(len(X))
    test_raw = np.zeros(len(X_te)); test_log = np.zeros(len(X_te))
    test_xgb = np.zeros(len(X_te)); test_cat = np.zeros(len(X_te))
    cv_base  = []

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X, y_raw, groups)):
        print(f"\n=== Fold {fold+1}/{N_FOLDS} ===")
        Xtr, Xva = X[tr_idx], X[va_idx]
        ytr_r, yva_r = y_raw[tr_idx], y_raw[va_idx]
        ytr_l = y_log[tr_idx]

        # Raw MAE LGB
        ds_r = lgb.Dataset(Xtr, ytr_r, feature_name=feat_cols)
        dv_r = lgb.Dataset(Xva, yva_r, feature_name=feat_cols, reference=ds_r)
        m_r  = lgb.train(lgb_raw_p, ds_r, valid_sets=[dv_r],
                         callbacks=[lgb.early_stopping(200, verbose=False),
                                    lgb.log_evaluation(500)])
        oof_raw[va_idx]  = m_r.predict(Xva).clip(0)
        test_raw        += m_r.predict(X_te).clip(0) / N_FOLDS

        # Log LGB
        ds_l = lgb.Dataset(Xtr, ytr_l, feature_name=feat_cols)
        dv_l = lgb.Dataset(Xva, np.log1p(yva_r), feature_name=feat_cols, reference=ds_l)
        m_l  = lgb.train(lgb_log_p, ds_l, valid_sets=[dv_l],
                         callbacks=[lgb.early_stopping(200, verbose=False),
                                    lgb.log_evaluation(500)])
        oof_log[va_idx]  = np.expm1(m_l.predict(Xva)).clip(0)
        test_log        += np.expm1(m_l.predict(X_te)).clip(0) / N_FOLDS

        # XGBoost raw
        m_x = xgb.XGBRegressor(**xgb_p, early_stopping_rounds=200)
        m_x.fit(Xtr, ytr_r, eval_set=[(Xva, yva_r)], verbose=False)
        oof_xgb[va_idx]  = m_x.predict(Xva).clip(0)
        test_xgb        += m_x.predict(X_te).clip(0) / N_FOLDS

        # CatBoost raw
        m_c = cb.CatBoostRegressor(**cat_p)
        m_c.fit(Xtr, ytr_r, eval_set=(Xva, yva_r))
        oof_cat[va_idx]  = m_c.predict(Xva).clip(0)
        test_cat        += m_c.predict(X_te).clip(0) / N_FOLDS

        # 2-track blend: log×0.8 + raw×0.2 (raw = LGB+XGB+CAT 평균)
        raw_3 = (oof_raw[va_idx] + oof_xgb[va_idx] + oof_cat[va_idx]) / 3
        blend_2track = 0.80 * oof_log[va_idx] + 0.20 * raw_3

        mae_lgb = np.mean(np.abs(oof_raw[va_idx] - yva_r))
        mae_log = np.mean(np.abs(oof_log[va_idx] - yva_r))
        mae_xgb = np.mean(np.abs(oof_xgb[va_idx] - yva_r))
        mae_cat = np.mean(np.abs(oof_cat[va_idx] - yva_r))
        mae_2tr = np.mean(np.abs(blend_2track - yva_r))
        print(f"  LGB={mae_lgb:.4f}  LOG={mae_log:.4f}  XGB={mae_xgb:.4f}  "
              f"CAT={mae_cat:.4f}  2track={mae_2tr:.4f}")
        cv_base.append(mae_2tr)

    # ── 최종 test 예측 (boost 없음) ──────────────────────────────
    raw_3_test = (test_raw + test_xgb + test_cat) / 3
    base_test  = 0.80 * test_log + 0.20 * raw_3_test

    # ── OOF 전체 blend 계산 (스태킹용 저장) ─────────────────────
    oof_raw3   = (oof_raw + oof_xgb + oof_cat) / 3
    oof_blend  = 0.80 * oof_log + 0.20 * oof_raw3
    np.save(OUTPUT_DIR / "oof_v7.npy",  oof_blend)
    np.save(OUTPUT_DIR / "test_v7.npy", base_test)
    print(f"OOF saved: {OUTPUT_DIR}/oof_v7.npy")

    # ID 정렬
    te_df_reset = te_df.reset_index(drop=True)
    id_map = {row["ID"]: idx for idx, row in te_df_reset.iterrows()}
    pred_ordered = np.array([base_test[id_map[rid]] for rid in sample["ID"]])

    cv = np.mean(cv_base)
    print(f"\n=== V7 Tree CV: {cv:.4f} ===")
    print(f"test mean={pred_ordered.mean():.2f}  max={pred_ordered.max():.2f}")

    sub = sample.copy()
    sub["avg_delay_minutes_next_30m"] = pred_ordered.clip(0)
    sub.to_csv(OUTPUT_DIR / "submission_v7.csv", index=False)

    # LSTM_v1 블렌드
    try:
        lstm_v1 = pd.read_csv("./submission_output_lstm/submission.csv")
        blend   = 0.5 * pred_ordered + 0.5 * lstm_v1["avg_delay_minutes_next_30m"].values
        sub_b   = sample.copy()
        sub_b["avg_delay_minutes_next_30m"] = blend.clip(0)
        sub_b.to_csv(OUTPUT_DIR / "V7tree_LSTM1_50_50.csv", index=False)
        print(f"V7+LSTM1 50/50: mean={blend.mean():.2f}  max={blend.max():.2f}")
    except Exception as e:
        print(f"LSTM blend skipped: {e}")

    # 앙상블 조합 비교
    print("\n앙상블 조합 비교:")
    print(f"{'조합':30s} {'mean':>6s} {'max':>7s}")
    print("-" * 50)
    print(f"{'V7_2track_only':30s} {pred_ordered.mean():>6.2f} {pred_ordered.max():>7.2f}")

    # LGB raw / log / XGB / CAT 각각 정렬해서 비교
    raw_ord = np.array([test_raw[id_map[rid]] for rid in sample["ID"]])
    log_ord = np.array([test_log[id_map[rid]] for rid in sample["ID"]])
    xgb_ord = np.array([test_xgb[id_map[rid]] for rid in sample["ID"]])
    cat_ord = np.array([test_cat[id_map[rid]] for rid in sample["ID"]])

    print(f"  LGB raw: mean={raw_ord.mean():.2f} max={raw_ord.max():.2f}")
    print(f"  LGB log: mean={log_ord.mean():.2f} max={log_ord.max():.2f}")
    print(f"  XGB raw: mean={xgb_ord.mean():.2f} max={xgb_ord.max():.2f}")
    print(f"  CAT raw: mean={cat_ord.mean():.2f} max={cat_ord.max():.2f}")

    json.dump({
        "cv": float(cv), "test_max": float(pred_ordered.max()),
        "features": len(feat_cols),
        "changes": ["removed_quantile_boost","lower_lr_0.02","more_rounds_5000",
                    "interaction_features","cumulative_features",
                    "catboost_depth8","layout_embedding"]
    }, open(OUTPUT_DIR / "summary.json", "w"), indent=2)
    print(f"Elapsed: {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
