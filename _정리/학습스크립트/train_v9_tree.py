"""
V9 Tree: V8 + Pack Saturation (대기행렬 이론) + Pack Bottleneck 집중
=========================================================================
분석 발견:
  - ops_sc_max vs max_delay 상관: 0.571 (최강 예측 변수)
  - pack_util 0.87(극단) vs 0.39(정상) = 2.2x
  - pack_saturation = 1/(1-pack_util): 극단=161 vs 정상=26 = 6.3x !!

V9 신규 특성:
1. pack_saturation = 1/(1-pack_util).clip(0,200) → 포화 지수 (비선형!)
2. pack_saturation__sc_max/mean/sum → 시나리오 수준 포화 집계
3. order_per_station__sc_max/mean → 시나리오 수준 주문/스테이션
4. pack_overload = (ops - 15).clip(0) → 임계값 초과분
5. pack_critical = (ops - 50).clip(0) → 심각 임계값 초과분
6. pack_sat_x_order = saturation × order_per_station → 교호 특성

기대: 극단값 예측 개선 (pack_util상관 0.29 → pack_sat 0.32 이상)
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
OUTPUT_DIR = Path("./submission_output_v9_tree")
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
        w = 1.0 / (dists[i] + 1e-6); w /= w.sum()
        ws = (stat_vals[idxs[i]] * w[:,None]).sum(axis=0)
        row = {"layout_id": lid, "layout_is_seen": int(lid in train_layouts)}
        for j, col in enumerate(stat_cols): row[f"nn_{col}"] = ws[j]
        rows.append(row)
    embed_df = pd.DataFrame(rows)
    embed_df = embed_df.merge(layout_target, on="layout_id", how="left")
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
        if df[c].isna().any(): df[c] = df[c].fillna(df[c].median())

    grp = df.groupby("scenario_id")

    # ── 시계열 피처 ────────────────────────────────────────────────
    for col in SEQ_COLS:
        if col not in df.columns: continue
        g = grp[col]; lag1 = g.shift(1).fillna(0); lag2 = g.shift(2).fillna(0)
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
        df[f"{col}__expmean"] = (grp[col].shift(1).fillna(0)
                                 .transform(lambda x: x.ewm(alpha=0.3, adjust=False).mean()))
        df[f"{col}__delta_expmean"] = df[col] - df[f"{col}__expmean"]

    if "order_inflow_15m" in df.columns:
        g_order = grp["order_inflow_15m"]
        df["order_inflow__cummax"]  = g_order.shift(1).transform(lambda x: x.expanding().max())
        df["order_inflow__cumsum"]  = g_order.cumsum()
        df["order_inflow__spike"]   = (df["order_inflow_15m"] -
            g_order.shift(1).transform(lambda x: x.rolling(5, min_periods=1).mean())).clip(lower=0)

    # ── 물리 피처 ─────────────────────────────────────────────────
    if "charger_count" in df.columns:
        df["charger_util"]       = df["robot_charging"] / df["charger_count"].clip(lower=1)
        df["charge_queue_ratio"] = df["charge_queue_length"] / df["charger_count"].clip(lower=1)
        df["charger_excess"]     = (df["charge_queue_length"] - df["charger_count"]).clip(lower=0)

    if "robot_total" in df.columns:
        df["robot_util"]       = df["robot_active"] / df["robot_total"].clip(lower=1)
        df["robot_idle_ratio"] = df["robot_idle"] / df["robot_total"].clip(lower=1)
        df["area_per_robot"]   = df["floor_area_sqm"] / df["robot_total"].clip(lower=1)

    if "pack_station_count" in df.columns:
        df["order_per_station"]    = df["order_inflow_15m"] / df["pack_station_count"].clip(lower=1)
        # V9 신규: Pack 병목 집중 특성
        df["order_per_station_sq"] = df["order_per_station"] ** 2
        df["pack_overload"]        = (df["order_per_station"] - 15.0).clip(0)
        df["pack_severe"]          = (df["order_per_station"] - 40.0).clip(0)
        df["pack_critical"]        = (df["order_per_station"] - 70.0).clip(0)

    # V9 신규: 대기행렬 포화 지수 ρ/(1-ρ) — 비선형 변환 핵심!
    if "pack_utilization" in df.columns:
        df["pack_saturation"]         = (1.0 / (1.0 - df["pack_utilization"].clip(0, 0.999))).clip(0, 200)
        df["pack_saturation_cumsum"]  = grp["pack_saturation"].cumsum()
        df["pack_saturation_cummax"]  = grp["pack_saturation"].transform(lambda x: x.expanding().max())
        df["pack_near_full"]          = (df["pack_utilization"] > 0.85).astype(float)
        df["pack_near_full_cumsum"]   = grp["pack_near_full"].cumsum()
        if "order_per_station" in df.columns:
            df["pack_sat_x_order"]    = df["pack_saturation"] * df["order_per_station"]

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
            df["robot_crisis"]   = df["battery_below_44"] * df["charge_queue_ratio"].fillna(0)
            df["crisis_x_order"] = df["robot_crisis"] * df["order_inflow_15m"]

    if "fault_count_15m" in df.columns and "order_inflow_15m" in df.columns:
        df["fault_order_interact"] = df["fault_count_15m"] * df["order_inflow_15m"]

    # ── 상호작용 피처 ─────────────────────────────────────────────
    if all(c in df.columns for c in ["charger_util","congestion_score"]):
        df["charger_x_congestion"] = df["charger_util"] * df["congestion_score"] / 100
    if all(c in df.columns for c in ["robot_util","order_per_station"]):
        df["util_x_order"] = df["robot_util"] * df["order_per_station"]
    if all(c in df.columns for c in ["fault_count_15m","robot_active"]):
        df["fault_per_robot"] = df["fault_count_15m"] / df["robot_active"].clip(lower=1)
    if all(c in df.columns for c in ["charge_queue_ratio","battery_below_44"]):
        df["charge_battery_stress"] = df["charge_queue_ratio"] * df["battery_below_44"]
    if all(c in df.columns for c in ["queue_est","pack_station_count"]):
        df["queue_per_station"] = df["queue_est"] / df["pack_station_count"].clip(lower=1)
    if "load_rt" in df.columns:
        df["load_rt__sc_cummax"] = grp["load_rt"].transform(lambda x: x.expanding().max())

    # ── V8 신규: 배터리 감소 속도 ─────────────────────────────────
    if "battery_mean" in df.columns:
        df["battery_velocity"]  = grp["battery_mean"].diff().fillna(0)
        df["battery_vel_roll3"] = grp["battery_mean"].shift(1).transform(
            lambda x: x.diff().rolling(3, min_periods=1).mean()).fillna(0)
        # 배터리 가속도 (변화율의 변화 = 2차 미분)
        df["battery_accel"] = grp["battery_mean"].diff().diff().fillna(0)

    # ── V8 신규: 충전 시스템 포화 지수 (비선형) ───────────────────
    if "charge_queue_ratio" in df.columns:
        df["charge_saturation"] = df["charge_queue_ratio"] ** 2  # 포화 가속
        df["charge_overflow"]   = (df["charge_queue_ratio"] - 1.0).clip(lower=0) ** 2

    # ── V8 신규: 대기열 가속도 (2차 미분) ─────────────────────────
    if "queue_est" in df.columns:
        df["queue_velocity"] = grp["queue_est"].diff().fillna(0)
        df["queue_accel"]    = grp["queue_est"].diff().diff().fillna(0)

    # ── V8 신규: 복합 붕괴 위험 지수 ──────────────────────────────
    if all(c in df.columns for c in ["charge_overflow","order_inflow__spike"]):
        df["cascade_risk"] = df["charge_overflow"] * df["order_inflow__spike"]

    if all(c in df.columns for c in ["battery_velocity","charge_queue_length"]):
        # 배터리 감소 중이고 충전 대기가 있을 때 위기
        df["battery_charge_trap"] = ((-df["battery_velocity"]).clip(lower=0) *
                                     df["charge_queue_length"])

    # ── 누적 시나리오 피처 ────────────────────────────────────────
    if "fault_count_15m" in df.columns:
        df["fault_cumsum"] = grp["fault_count_15m"].cumsum()
    if "robot_charging" in df.columns:
        df["charging_cumsum"] = grp["robot_charging"].cumsum()
    if "congestion_score" in df.columns:
        df["congestion_cummax"] = grp["congestion_score"].transform(
            lambda x: x.expanding().max())
        df["congestion_trend"]  = df["congestion_score"] - grp["congestion_score"].shift(3).fillna(0)

    # ── 시나리오 단위 통계 ────────────────────────────────────────
    # V9: 시나리오 통계 (order_per_station + pack_saturation 추가)
    for col in ["order_inflow_15m","congestion_score","fault_count_15m",
                "charger_util","charge_queue_ratio","robot_util",
                "capacity_stress","load_rt","fault_per_robot",
                "battery_velocity","queue_velocity",
                "order_per_station","order_per_station_sq",
                "pack_overload","pack_severe","pack_critical",
                "pack_saturation","pack_sat_x_order"]:
        if col not in df.columns: continue
        df[f"{col}__sc_mean"] = grp[col].transform("mean")
        df[f"{col}__sc_max"]  = grp[col].transform("max")
        df[f"{col}__sc_std"]  = grp[col].transform("std").fillna(0)
        df[f"{col}__sc_min"]  = grp[col].transform("min")
        df[f"{col}__sc_q90"]  = grp[col].transform(lambda x: x.quantile(0.9))
        df[f"{col}__sc_q99"]  = grp[col].transform(lambda x: x.quantile(0.99))

    if "layout_type" in df.columns:
        cats = sorted(layout_df["layout_type"].dropna().astype(str).unique())
        dum  = pd.get_dummies(pd.Categorical(df["layout_type"].astype(str), categories=cats),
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

    X     = tr_df[feat_cols].values.astype(np.float32)
    y_raw = tr_df["avg_delay_minutes_next_30m"].values.astype(np.float32)
    y_log = np.log1p(y_raw)
    X_te  = te_df[feat_cols].values.astype(np.float32)
    groups = tr_df["scenario_id"].values

    print(f"Features: {len(feat_cols)} (V7: 346)")
    print(f"Train: {X.shape}  Test: {X_te.shape}")

    N_FOLDS = 5
    gkf     = GroupKFold(n_splits=N_FOLDS)

    lgb_p = dict(
        objective="regression_l1", metric="mae",
        n_estimators=5000, learning_rate=0.02, num_leaves=255,
        min_child_samples=20, feature_fraction=0.8,
        bagging_fraction=0.8, bagging_freq=1,
        lambda_l1=0.1, lambda_l2=0.1, verbose=-1, n_jobs=4
    )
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

    # 5모델 OOF: LGB_raw, LGB_log, XGB_raw, XGB_log, CAT_raw
    oof_lgb_r = np.zeros(len(X)); oof_lgb_l = np.zeros(len(X))
    oof_xgb_r = np.zeros(len(X)); oof_xgb_l = np.zeros(len(X))
    oof_cat   = np.zeros(len(X))

    test_lgb_r = np.zeros(len(X_te)); test_lgb_l = np.zeros(len(X_te))
    test_xgb_r = np.zeros(len(X_te)); test_xgb_l = np.zeros(len(X_te))
    test_cat   = np.zeros(len(X_te))

    fold_maes = []

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X, y_raw, groups)):
        print(f"\n=== Fold {fold+1}/{N_FOLDS} ===")
        Xtr, Xva = X[tr_idx], X[va_idx]
        ytr_r, yva_r = y_raw[tr_idx], y_raw[va_idx]
        ytr_l = y_log[tr_idx]; yva_l = np.log1p(yva_r)

        # LGB raw
        m = lgb.train(lgb_p,
                      lgb.Dataset(Xtr, ytr_r, feature_name=feat_cols),
                      valid_sets=[lgb.Dataset(Xva, yva_r, reference=lgb.Dataset(Xtr, ytr_r))],
                      callbacks=[lgb.early_stopping(200, verbose=False), lgb.log_evaluation(1000)])
        oof_lgb_r[va_idx]  = m.predict(Xva).clip(0)
        test_lgb_r        += m.predict(X_te).clip(0) / N_FOLDS

        # LGB log
        m = lgb.train(lgb_p,
                      lgb.Dataset(Xtr, ytr_l, feature_name=feat_cols),
                      valid_sets=[lgb.Dataset(Xva, yva_l, reference=lgb.Dataset(Xtr, ytr_l))],
                      callbacks=[lgb.early_stopping(200, verbose=False), lgb.log_evaluation(1000)])
        oof_lgb_l[va_idx]  = np.expm1(m.predict(Xva)).clip(0)
        test_lgb_l        += np.expm1(m.predict(X_te)).clip(0) / N_FOLDS

        # XGB raw
        mx = xgb.XGBRegressor(**xgb_p, early_stopping_rounds=200)
        mx.fit(Xtr, ytr_r, eval_set=[(Xva, yva_r)], verbose=False)
        oof_xgb_r[va_idx]  = mx.predict(Xva).clip(0)
        test_xgb_r        += mx.predict(X_te).clip(0) / N_FOLDS

        # XGB log (V8 신규)
        mx_l = xgb.XGBRegressor(**xgb_p, early_stopping_rounds=200)
        mx_l.fit(Xtr, ytr_l, eval_set=[(Xva, yva_l)], verbose=False)
        oof_xgb_l[va_idx]  = np.expm1(mx_l.predict(Xva)).clip(0)
        test_xgb_l        += np.expm1(mx_l.predict(X_te)).clip(0) / N_FOLDS

        # CatBoost raw
        mc = cb.CatBoostRegressor(**cat_p)
        mc.fit(Xtr, ytr_r, eval_set=(Xva, yva_r))
        oof_cat[va_idx]  = mc.predict(Xva).clip(0)
        test_cat        += mc.predict(X_te).clip(0) / N_FOLDS

        # 2-track blend 계산 (log_3 = LGB_log×0.5 + XGB_log×0.5, raw_3 = 나머지)
        log_3 = (oof_lgb_l[va_idx] + oof_xgb_l[va_idx]) / 2
        raw_3 = (oof_lgb_r[va_idx] + oof_xgb_r[va_idx] + oof_cat[va_idx]) / 3
        blend = 0.82 * log_3 + 0.18 * raw_3
        mae = np.mean(np.abs(blend - yva_r))
        print(f"  LGB_r={np.abs(oof_lgb_r[va_idx]-yva_r).mean():.4f} "
              f"LGB_l={np.abs(oof_lgb_l[va_idx]-yva_r).mean():.4f} "
              f"XGB_r={np.abs(oof_xgb_r[va_idx]-yva_r).mean():.4f} "
              f"XGB_l={np.abs(oof_xgb_l[va_idx]-yva_r).mean():.4f} "
              f"CAT={np.abs(oof_cat[va_idx]-yva_r).mean():.4f} blend={mae:.4f}")
        fold_maes.append(mae)

    # ── OOF blend weight 최적화 ────────────────────────────────────
    print("\n=== OOF Blend Weight 최적화 ===")
    best_cv, best_lw = 1e9, 0.82
    for lw in np.arange(0.70, 0.96, 0.01):
        rw = 1.0 - lw
        log_3 = (oof_lgb_l + oof_xgb_l) / 2
        raw_3 = (oof_lgb_r + oof_xgb_r + oof_cat) / 3
        blend = lw * log_3 + rw * raw_3
        cv = np.mean(np.abs(blend - y_raw))
        if cv < best_cv:
            best_cv, best_lw = cv, lw
    print(f"Optimal log weight: {best_lw:.2f} → CV={best_cv:.4f}")
    print(f"V7 fixed log weight 0.80 → CV (proxy)...")

    # V7 비교
    v8_oof = np.load("./submission_output_v8_tree/oof_v8.npy")
    cv_v8 = np.mean(np.abs(v8_oof - y_raw))
    print(f"V8 CV: {cv_v8:.4f}")

    # 최적 blend로 OOF/test 저장
    log_3 = (oof_lgb_l + oof_xgb_l) / 2
    raw_3 = (oof_lgb_r + oof_xgb_r + oof_cat) / 3
    oof_v8 = (best_lw * log_3 + (1-best_lw) * raw_3)

    test_log_3 = (test_lgb_l + test_xgb_l) / 2
    test_raw_3 = (test_lgb_r + test_xgb_r + test_cat) / 3
    test_v8    = best_lw * test_log_3 + (1-best_lw) * test_raw_3

    np.save(OUTPUT_DIR / "oof_v9.npy",  oof_v8)
    np.save(OUTPUT_DIR / "test_v9.npy", test_v8)

    cv_v8 = np.mean(np.abs(oof_v8 - y_raw))
    print(f"\n=== V9 Tree CV (optimal blend): {cv_v8:.4f} ===")
    print(f"=== V9 fold avg CV: {np.mean(fold_maes):.4f} ===")
    print(f"V7 test max={np.load('./submission_output_v7_tree/test_v7.npy').max():.2f}")
    print(f"V9 test max={test_v8.max():.2f}")

    # Test 예측 정렬
    te_df_reset = te_df.reset_index(drop=True)
    id_map = {row["ID"]: idx for idx, row in te_df_reset.iterrows()}
    pred_ordered = np.array([test_v8[id_map[rid]] for rid in sample["ID"]])

    sub = sample.copy()
    sub["avg_delay_minutes_next_30m"] = pred_ordered.clip(0)
    sub.to_csv(OUTPUT_DIR / "submission_v8.csv", index=False)

    # 3-model blend 탐색 (V8 + LSTM + Trans)
    oof_lstm  = np.load("./submission_output_lstm_zscore/oof_predictions.npy")
    oof_trans = np.load("./submission_output_transformer_v1/oof_predictions.npy")
    best_bl, best_bw = 1e9, None
    for wv in np.arange(0.30, 0.60, 0.05):
        for wl in np.arange(0.10, 0.35, 0.05):
            wt = round(1.0-wv-wl, 2)
            if wt < 0.10 or wt > 0.50: continue
            blend = wv*oof_v8 + wl*oof_lstm + wt*oof_trans
            cv = np.mean(np.abs(blend - y_raw))
            if cv < best_bl:
                best_bl, best_bw = cv, (wv, wl, wt)
    if best_bw:
        print(f"\nBest V8+LSTM+Trans blend: V8×{best_bw[0]:.2f}+LSTM×{best_bw[1]:.2f}+Trans×{best_bw[2]:.2f} = {best_bl:.4f}")

    json.dump({
        "cv": float(cv_v8), "fold_cv": float(np.mean(fold_maes)),
        "features": len(feat_cols), "optimal_log_weight": float(best_lw),
        "test_max": float(test_v8.max()),
        "changes": ["xgb_log_added", "pack_saturation", "battery_velocity", "cascade_risk",
                    "charge_saturation", "queue_velocity", "blend_optimized"]
    }, open(OUTPUT_DIR / "summary.json", "w"), indent=2)
    print(f"Elapsed: {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
