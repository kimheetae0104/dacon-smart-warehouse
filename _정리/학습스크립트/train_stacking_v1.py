"""
Stacking v1: V7 tree OOF + Z-score LSTM OOF → meta-LGB
=========================================================
스태킹 전략:
- Level 0: V7 tree (OOF) + Z-score LSTM (OOF)
- Level 1: LGB meta-learner with raw MAE
- 두 모델의 OOF 예측을 피처로 사용 + 원본 피처 일부도 추가

사용 방법:
  python3 train_stacking_v1.py  (V7 tree + LSTM OOF 파일 필요)

필요 파일:
  submission_output_v7_tree/oof_predictions.npy  (V7 tree OOF)
  submission_output_lstm_zscore/oof_predictions.npy  (Z-score LSTM OOF)

OR: 이 스크립트 자체에서 V7 tree를 다시 OOF 생성해서 저장
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, json, time
from pathlib import Path
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

DATA_DIR   = Path("./open (1)")
OUTPUT_DIR = Path("./submission_output_stacking_v1")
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
    "robot_active","battery_mean","charge_queue_length","fault_count_15m","robot_charging",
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
        if df[c].isna().any(): df[c] = df[c].fillna(df[c].median())

    grp = df.groupby("scenario_id")
    for col in SEQ_COLS:
        if col not in df.columns: continue
        g = grp[col]; lag1 = g.shift(1).fillna(0)
        df[f"{col}__lag1"]  = lag1
        df[f"{col}__diff1"] = df[col] - lag1
        df[f"{col}__lead1"] = g.shift(-1).fillna(0)

    for col in EXP_COLS:
        if col not in df.columns: continue
        df[f"{col}__expmean"] = (grp[col].shift(1).fillna(0)
                                 .transform(lambda x: x.ewm(alpha=0.3, adjust=False).mean()))
        df[f"{col}__delta_expmean"] = df[col] - df[f"{col}__expmean"]

    if "charger_count" in df.columns:
        df["charger_util"]       = df["robot_charging"] / df["charger_count"].clip(lower=1)
        df["charge_queue_ratio"] = df["charge_queue_length"] / df["charger_count"].clip(lower=1)
    if "robot_total" in df.columns:
        df["robot_util"]     = df["robot_active"] / df["robot_total"].clip(lower=1)
    if "pack_station_count" in df.columns:
        df["order_per_station"] = df["order_inflow_15m"] / df["pack_station_count"].clip(lower=1)
    if "order_inflow_15m" in df.columns and "robot_active" in df.columns:
        eff = df["robot_active"] * (1 - df["congestion_score"].clip(0,100)/100)
        df["eff_cap"]   = eff
        df["queue_est"] = (grp["order_inflow_15m"].cumsum() - grp["eff_cap"].cumsum()).clip(lower=0)
        df["load_rt"]   = df["order_inflow_15m"] / eff.clip(lower=0.1)
        df["queue_per_robot"] = df["queue_est"] / df.get("robot_total", pd.Series(1, index=df.index)).clip(lower=1)
    if "battery_mean" in df.columns:
        df["battery_below_44"] = (44.0 - df["battery_mean"]).clip(lower=0)
        if "charger_count" in df.columns:
            df["robot_crisis"] = df["battery_below_44"] * df["charge_queue_ratio"].fillna(0)
    if "fault_count_15m" in df.columns:
        df["fault_cumsum"] = grp["fault_count_15m"].cumsum()
    if "congestion_score" in df.columns:
        df["congestion_trend"] = df["congestion_score"] - grp["congestion_score"].shift(3).fillna(0)

    for col in ["order_inflow_15m","congestion_score","charger_util","robot_util","load_rt"]:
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

    # OOF 예측 로드
    v7_oof_path   = Path("./submission_output_v7_tree/oof_v7.npy")
    lstm_oof_path = Path("./submission_output_lstm_zscore/oof_predictions.npy")

    if not v7_oof_path.exists() or not lstm_oof_path.exists():
        print("OOF 파일이 없습니다. V7 tree와 Z-score LSTM을 먼저 실행하세요.")
        print(f"  필요: {v7_oof_path}")
        print(f"  필요: {lstm_oof_path}")
        return

    print(f"Loading OOF: V7 tree + Z-score LSTM...")
    oof_v7   = np.load(v7_oof_path)    # (250000,) flat
    oof_lstm = np.load(lstm_oof_path)  # (250000,) flat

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
    X_te   = te_df[feat_cols].values.astype(np.float32)
    groups = tr_df["scenario_id"].values

    # 스태킹 메타 피처: [oof_v7, oof_lstm] + 핵심 원본 피처
    KEY_FEATS = [
        "charger_util","robot_util","order_per_station","load_rt",
        "queue_est","robot_crisis","battery_below_44",
        "congestion_score","fault_count_15m","time_frac",
        "charger_util__sc_mean","robot_util__sc_mean",
        "order_inflow_15m__expmean","congestion_score__expmean",
    ]
    key_idx = [feat_cols.index(c) for c in KEY_FEATS if c in feat_cols]
    print(f"Key features used in meta: {len(key_idx)}")

    X_meta_base = X[:, key_idx]
    X_te_meta_base = X_te[:, key_idx]

    # 메타 특성 빌드
    X_meta    = np.column_stack([oof_v7.reshape(-1), oof_lstm.reshape(-1), X_meta_base])
    # 테스트: V7 tree test pred + LSTM test pred 필요
    v7_test_path   = "./submission_output_v7_tree/submission_v7.csv"
    lstm_test_path = "./submission_output_lstm_zscore/submission.csv"

    v7_test   = pd.read_csv(v7_test_path)["avg_delay_minutes_next_30m"].values
    lstm_test = pd.read_csv(lstm_test_path)["avg_delay_minutes_next_30m"].values

    # test를 ID 순서로 맞추기 (te_df는 sort됨, sample은 원본 순서)
    te_df_reset = te_df.reset_index(drop=True)
    id_map = {row["ID"]: idx for idx, row in te_df_reset.iterrows()}
    v7_test_ord   = np.array([v7_test[id_map.get(rid, 0)] for rid in sample["ID"]])
    lstm_test_ord = np.array([lstm_test[id_map.get(rid, 0)] for rid in sample["ID"]])

    # ← 맞춰야 함: te_df 순서로 v7/lstm 예측
    v7_te_df_order   = np.array([v7_test_ord[id_map[rid]] for rid in te_df_reset["ID"]])
    lstm_te_df_order = np.array([lstm_test_ord[id_map[rid]] for rid in te_df_reset["ID"]])
    X_te_meta = np.column_stack([v7_te_df_order, lstm_te_df_order, X_te_meta_base])

    print(f"Meta features shape: train={X_meta.shape}  test={X_te_meta.shape}")

    N_FOLDS = 5
    gkf = GroupKFold(n_splits=N_FOLDS)

    meta_p = dict(
        objective="regression_l1", metric="mae",
        n_estimators=3000, learning_rate=0.03, num_leaves=63,
        min_child_samples=20, feature_fraction=0.8,
        bagging_fraction=0.8, bagging_freq=1,
        lambda_l1=0.1, lambda_l2=0.1, verbose=-1, n_jobs=4
    )

    oof_meta = np.zeros(len(X_meta))
    test_meta = np.zeros(len(X_te_meta))
    cv_maes = []

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X, y_raw, groups)):
        print(f"\n=== Fold {fold+1}/{N_FOLDS} ===")
        Xtr_m, Xva_m = X_meta[tr_idx], X_meta[va_idx]
        ytr, yva = y_raw[tr_idx], y_raw[va_idx]

        ds_tr = lgb.Dataset(Xtr_m, ytr)
        ds_va = lgb.Dataset(Xva_m, yva, reference=ds_tr)
        m = lgb.train(meta_p, ds_tr, valid_sets=[ds_va],
                      callbacks=[lgb.early_stopping(100, verbose=False),
                                  lgb.log_evaluation(500)])
        oof_meta[va_idx] = m.predict(Xva_m).clip(0)
        test_meta += m.predict(X_te_meta).clip(0) / N_FOLDS

        mae = np.mean(np.abs(oof_meta[va_idx] - yva))
        print(f"  Stacking CV: {mae:.4f}")

        # 단순 blend 비교
        blend_va = 0.5 * oof_v7[va_idx] + 0.5 * oof_lstm[va_idx]
        mae_blend = np.mean(np.abs(blend_va - yva))
        print(f"  Simple blend (50/50): {mae_blend:.4f}")
        cv_maes.append(mae)

    cv = np.mean(cv_maes)
    print(f"\n=== Stacking CV: {cv:.4f} ===")

    # test ID 정렬
    pred_ordered = np.array([test_meta[id_map[rid]] for rid in sample["ID"]])
    print(f"Test: mean={pred_ordered.mean():.2f} max={pred_ordered.max():.2f}")

    sub = sample.copy()
    sub["avg_delay_minutes_next_30m"] = pred_ordered.clip(0)
    sub.to_csv(OUTPUT_DIR / "stacking_submission.csv", index=False)

    json.dump({"cv": float(cv), "meta_features": X_meta.shape[1]},
              open(OUTPUT_DIR / "summary.json", "w"), indent=2)
    print(f"Elapsed: {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
