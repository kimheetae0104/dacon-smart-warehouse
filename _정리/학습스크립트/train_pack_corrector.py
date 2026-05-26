"""
Pack Bottleneck Corrector
=========================
분석 결과: 극단 지연의 핵심 원인 = 포장 스테이션 병목
  - order_per_station_max vs max_delay 상관: 0.571
  - 극단 시나리오의 order_per_station: 45x (정상 7x)
  - 극단 시나리오의 pack_util_mean: 0.87 (정상 0.39)

전략:
1. 4-model blend OOF에 pack bottleneck 특성 추가
2. LightGBM meta-model로 blend → corrected 학습
3. 포장 부하가 높은 시나리오에서 예측 상향 조정

핵심 차이: 기존 stacking과 달리 원본 특성도 포함 (pack 관련 특성 중점)
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, json, time
from pathlib import Path
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

DATA_DIR   = Path("./open (1)")
OUTPUT_DIR = Path("./submission_output_pack_corrector")
OUTPUT_DIR.mkdir(exist_ok=True)


def build_layout_embedding(train_df, layout_df):
    layout_target = train_df.groupby("layout_id")["avg_delay_minutes_next_30m"].agg(
        layout_target_mean   = "mean",
        layout_target_q90    = lambda x: x.quantile(0.90),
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
    knn = NearestNeighbors(n_neighbors=min(5, len(train_lf)), metric="euclidean")
    knn.fit(X_tr_l)
    X_all_l = scaler.transform(layout_feats[layout_feat_cols].values)
    dists, idxs = knn.kneighbors(X_all_l)
    stat_cols = ["layout_target_mean","layout_target_q90","layout_target_max"]
    stat_vals = train_lf[stat_cols].values
    rows = []
    for i, lid in enumerate(layout_feats["layout_id"].values):
        w = 1.0 / (dists[i] + 1e-6); w /= w.sum()
        ws = (stat_vals[idxs[i]] * w[:,None]).sum(axis=0)
        row = {"layout_id": lid}
        for j, col in enumerate(stat_cols): row[f"nn_{col}"] = ws[j]
        rows.append(row)
    embed_df = pd.DataFrame(rows)
    embed_df = embed_df.merge(layout_target, on="layout_id", how="left")
    for col in stat_cols:
        embed_df[col] = embed_df[col].fillna(embed_df[f"nn_{col}"])
    return embed_df


def build_pack_features(df, layout_df, embed_df, oof_blend=None):
    """Pack bottleneck 중심 특성 구성"""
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

    # ── 핵심: Pack 병목 특성 ──────────────────────────────────────────
    if "pack_station_count" in df.columns:
        df["order_per_station"]    = df["order_inflow_15m"] / df["pack_station_count"].clip(lower=1)
        df["order_per_station_sq"] = df["order_per_station"] ** 2
        df["pack_overload"]        = (df["order_per_station"] - 15.0).clip(lower=0)
        df["pack_overload_sq"]     = df["pack_overload"] ** 2
        df["pack_severe_overload"] = (df["order_per_station"] - 30.0).clip(lower=0)
        df["pack_critical"]        = (df["order_per_station"] - 50.0).clip(lower=0)

    # 누적 부하
    if "order_per_station" in df.columns:
        df["pack_load_cumsum"]    = grp["order_per_station"].cumsum()
        df["pack_load_cummax"]    = grp["order_per_station"].transform(lambda x: x.expanding().max())
        df["pack_load_roll3"]     = grp["order_per_station"].transform(
            lambda x: x.rolling(3, min_periods=1).mean())
        df["pack_load_trend"]     = df["order_per_station"] - grp["order_per_station"].shift(3).fillna(0)
        # 지속 과부하 스텝 수
        if "pack_station_count" in df.columns:
            df["pack_overload_steps"] = grp["pack_overload"].transform(
                lambda x: (x > 0).cumsum())

    if "pack_utilization" in df.columns:
        df["pack_util_cumsum"]     = grp["pack_utilization"].cumsum()
        df["pack_util_cummax"]     = grp["pack_utilization"].transform(lambda x: x.expanding().max())
        df["pack_near_full"]       = (df["pack_utilization"] > 0.85).astype(float)
        df["pack_near_full_steps"] = grp["pack_near_full"].transform("cumsum")
        df["pack_util_x_order"]    = df["pack_utilization"] * df["order_per_station"] if "order_per_station" in df.columns else 0

    # 시나리오 수준 집계 (전체 25스텝 사용 가능)
    for col in ["order_per_station","order_per_station_sq","pack_overload",
                "pack_severe_overload","pack_critical","pack_utilization"]:
        if col not in df.columns: continue
        df[f"{col}__sc_mean"] = grp[col].transform("mean")
        df[f"{col}__sc_max"]  = grp[col].transform("max")
        df[f"{col}__sc_std"]  = grp[col].transform("std").fillna(0)
        df[f"{col}__sc_min"]  = grp[col].transform("min")
        df[f"{col}__sc_q90"]  = grp[col].transform(lambda x: x.quantile(0.9))
        df[f"{col}__sc_q99"]  = grp[col].transform(lambda x: x.quantile(0.99))
        df[f"{col}__sc_sum"]  = grp[col].transform("sum")

    # ── 기타 핵심 특성 ────────────────────────────────────────────────
    if "robot_total" in df.columns:
        df["robot_util"] = df["robot_active"] / df["robot_total"].clip(lower=1)
    if "charger_count" in df.columns:
        df["charger_util"]       = df["robot_charging"] / df["charger_count"].clip(lower=1)
        df["charge_queue_ratio"] = df["charge_queue_length"] / df["charger_count"].clip(lower=1)
    if "battery_mean" in df.columns:
        df["battery_below_44"] = (44.0 - df["battery_mean"]).clip(lower=0)

    # 시나리오 수준 (기타)
    for col in ["order_inflow_15m","congestion_score","fault_count_15m",
                "robot_util","charger_util","charge_queue_ratio","battery_mean"]:
        if col not in df.columns: continue
        df[f"{col}__sc_mean"] = grp[col].transform("mean")
        df[f"{col}__sc_max"]  = grp[col].transform("max")

    # Layout embedding
    if "nn_layout_target_mean" in df.columns:
        df["prior_x_timefrac"] = df["nn_layout_target_mean"] * df["time_frac"]
        if "order_per_station" in df.columns:
            df["prior_x_ops"] = df["nn_layout_target_mean"] * df["order_per_station__sc_mean"] if "order_per_station__sc_mean" in df.columns else 0

    # blend 예측값 (meta-feature)
    if oof_blend is not None:
        df["blend_pred"]     = oof_blend
        df["blend_pred_log"] = np.log1p(oof_blend)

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

    # OOF / test predictions 로드
    print("Loading OOF predictions...")
    v7_oof   = np.load("./submission_output_v7_tree/oof_v7.npy")
    lstm_oof = np.load("./submission_output_lstm_zscore/oof_predictions.npy")
    tv1_oof  = np.load("./submission_output_transformer_v1/oof_predictions.npy")
    tv3_oof  = np.load("./submission_output_transformer_v3_log/oof_predictions.npy")
    oof_blend = 0.35*v7_oof + 0.15*lstm_oof + 0.15*tv1_oof + 0.35*tv3_oof

    v7_test   = np.load("./submission_output_v7_tree/test_v7.npy")
    lstm_test = np.load("./submission_output_lstm_zscore/test_predictions.npy")
    tv1_test  = np.load("./submission_output_transformer_v1/test_predictions.npy")
    tv3_test  = np.load("./submission_output_transformer_v3_log/test_predictions.npy")
    # TV3 inf 처리
    tv3_test_clean = np.where(np.isinf(tv3_test), 0.0, tv3_test)
    tv3_weight = np.where(np.isinf(tv3_test), 0.0, 0.35)
    other_weight = 0.65  # V7+LSTM+TV1
    test_blend_base = ((0.35*v7_test + 0.15*lstm_test + 0.15*tv1_test + tv3_weight*tv3_test_clean) /
                       (other_weight + np.where(np.isinf(tv3_test), 0.0, 0.35)))
    # Simpler: just use 3-model for inf positions
    test_blend = 0.35*v7_test + 0.15*lstm_test + 0.15*tv1_test + 0.35*np.where(np.isinf(tv3_test),
        (0.35*v7_test + 0.15*lstm_test + 0.15*tv1_test)/0.65, tv3_test)

    # 정렬된 train df 구성
    tr_df_raw = train_df.copy()
    tr_df_raw["__n__"] = tr_df_raw["ID"].str.extract(r"(\d+)", expand=False).fillna("0").astype(int)
    tr_df_raw = tr_df_raw.sort_values(["scenario_id","__n__"]).reset_index(drop=True)
    y = tr_df_raw["avg_delay_minutes_next_30m"].values

    # 베이스라인 CV
    cv_base = np.abs(oof_blend - y).mean()
    print(f"베이스라인 4-model blend CV: {cv_base:.4f}")

    print("Building pack bottleneck features...")
    tr_df = build_pack_features(train_df, layout_df, embed_df, oof_blend=oof_blend)
    te_df = build_pack_features(test_df,  layout_df, embed_df, oof_blend=test_blend)

    excl = {"ID","scenario_id","layout_id","avg_delay_minutes_next_30m","layout_type","__n__"}
    feat_cols = [c for c in tr_df.columns
                 if c not in excl and not pd.api.types.is_object_dtype(tr_df[c])]
    for col in feat_cols:
        if col not in te_df.columns: te_df[col] = 0.0
    for col in feat_cols:
        tr_df[col] = tr_df[col].fillna(tr_df[col].median())
        te_df[col] = te_df[col].fillna(tr_df[col].median())

    print(f"특성 수: {len(feat_cols)}")

    X     = tr_df[feat_cols].values.astype(np.float32)
    y_arr = tr_df["avg_delay_minutes_next_30m"].values.astype(np.float32)
    X_te  = te_df[feat_cols].values.astype(np.float32)
    groups = tr_df["scenario_id"].values

    # GroupKFold meta-model 학습
    gkf = GroupKFold(n_splits=5)
    oof_corrected = np.zeros_like(y_arr)
    test_corrected = np.zeros(len(X_te))

    lgb_p = dict(
        objective="regression_l1", metric="mae",
        n_estimators=3000, learning_rate=0.02, num_leaves=127,
        min_child_samples=20, feature_fraction=0.8,
        bagging_fraction=0.8, bagging_freq=1,
        lambda_l1=0.1, lambda_l2=0.1, verbose=-1, n_jobs=4
    )

    feat_imps = []
    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X, y_arr, groups)):
        print(f"\n=== Fold {fold+1}/5 ===")
        Xtr, Xva = X[tr_idx], X[va_idx]
        ytr, yva = y_arr[tr_idx], y_arr[va_idx]

        m = lgb.train(lgb_p,
                      lgb.Dataset(Xtr, ytr, feature_name=feat_cols),
                      valid_sets=[lgb.Dataset(Xva, yva, reference=lgb.Dataset(Xtr, ytr))],
                      callbacks=[lgb.early_stopping(200, verbose=False), lgb.log_evaluation(500)])
        oof_corrected[va_idx] = m.predict(Xva).clip(0)
        test_corrected       += m.predict(X_te).clip(0) / 5
        feat_imps.append(m.feature_importance(importance_type="gain"))

        fold_mae = np.abs(oof_corrected[va_idx] - yva).mean()
        base_mae = np.abs(oof_blend[va_idx] - yva).mean()
        print(f"  Blend: {base_mae:.4f} → Corrected: {fold_mae:.4f} (delta: {fold_mae-base_mae:+.4f})")

    overall = np.abs(oof_corrected - y_arr).mean()
    print(f"\n=== 보정 후 CV: {overall:.4f} (기준: {cv_base:.4f}, 개선: {cv_base-overall:+.4f}) ===")

    # 특성 중요도
    imp = np.mean(feat_imps, axis=0)
    feat_imp_df = pd.DataFrame({"feature": feat_cols, "importance": imp})
    feat_imp_df = feat_imp_df.sort_values("importance", ascending=False).head(20)
    print("\n=== Top 20 특성 중요도 ===")
    for _, row in feat_imp_df.iterrows():
        print(f"  {row['feature']:45s}: {row['importance']:.1f}")

    # 편향 분석
    print("\n=== 편향 분석 (보정 후) ===")
    bins = [0, 5, 15, 30, 60, 100, 200, 800]
    for i in range(len(bins)-1):
        mask = (y_arr >= bins[i]) & (y_arr < bins[i+1])
        if mask.sum() == 0: continue
        pred = oof_corrected[mask]; true = y_arr[mask]
        base = oof_blend[mask]
        mae = np.abs(pred - true).mean()
        base_mae_b = np.abs(base - true).mean()
        bias = (pred - true).mean()
        print(f"[{bins[i]:4d}-{bins[i+1]:4d}]: N={mask.sum():6d}, "
              f"bias={bias:+.1f}, MAE={mae:.2f} (기준: {base_mae_b:.2f}, delta: {mae-base_mae_b:+.2f})")

    # 제출 파일 저장
    np.save(OUTPUT_DIR / "oof_corrected.npy",  oof_corrected)
    np.save(OUTPUT_DIR / "test_corrected.npy", test_corrected)

    # test 정렬
    te_df_sort = test_df.copy()
    te_df_sort["__n__"] = te_df_sort["ID"].str.extract(r"(\d+)", expand=False).fillna("0").astype(int)
    te_df_sort = te_df_sort.sort_values(["scenario_id","__n__"]).reset_index(drop=True)
    id_to_idx = {row["ID"]: idx for idx, row in te_df_sort.iterrows()}
    pred_flat = np.array([test_corrected[id_to_idx[rid]] for rid in sample["ID"]])

    sub = sample.copy()
    sub["avg_delay_minutes_next_30m"] = pred_flat.clip(0)
    sub.to_csv(OUTPUT_DIR / "submission_pack_corrector.csv", index=False)
    print(f"\nTest: mean={pred_flat.mean():.2f} max={pred_flat.max():.2f}")
    print(f"제출 파일: {OUTPUT_DIR / 'submission_pack_corrector.csv'}")
    print(f"소요 시간: {(time.time()-t0)/60:.1f}분")

    json.dump({
        "cv_corrected": float(overall),
        "cv_baseline": float(cv_base),
        "improvement": float(cv_base - overall),
        "n_features": len(feat_cols),
    }, open(OUTPUT_DIR / "summary.json", "w"), indent=2)


if __name__ == "__main__":
    main()
