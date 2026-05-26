"""
Meta-Stacking Level-2 Model
============================
Level-0 모델들의 OOF 예측값 + 핵심 원시 특성을 입력으로
Level-2 메타 모델로 편향 보정 및 극단값 예측 개선.

핵심 발견:
  [30-60] 버킷: bias=-9.0 (체계적 과소 예측)
  [60-100] 버킷: bias=-39.7 (순수 편향)
  [100-200] 버킷: bias=-92.5 (거의 순수 편향)

메타 모델이 학습할 것:
  V10_pred=40 AND pack_util_future_high_99=20 → true ≈ 200 (not 40)
  V10_pred=40 AND pack_util_future_high_99=0  → true ≈ 35 (correct)

입력 특성:
  - 모든 가용 Level-0 OOF 예측값 (V7, V8, V9, V10, V11, V12, V13, LSTM, TV1, TV3, TV4)
  - 가장 예측력 높은 원시 특성들 (~50개)
    특히 V13 신규 특성: pack_sat_future_sum, pack_util_future_high_99,
                         pack_util_future_streak, danger_future_composite

사용법:
  python train_meta_stacking.py  # 자동으로 가용 OOF 파일 탐지
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, json, time
from pathlib import Path
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

DATA_DIR   = Path("./open (1)")
OUTPUT_DIR = Path("./submission_output_meta_stacking")
OUTPUT_DIR.mkdir(exist_ok=True)

# Level-0 모델 레지스트리 (우선순위 순)
MODEL_REGISTRY = {
    "V13_tree":  ("./submission_output_v13_tree/oof_v13.npy",
                  "./submission_output_v13_tree/test_v13.npy"),
    "V10_tree":  ("./submission_output_v10_tree/oof_v10.npy",
                  "./submission_output_v10_tree/test_v10.npy"),
    "V12_mse":   ("./submission_output_v12_mse/oof_v12.npy",
                  "./submission_output_v12_mse/test_v12.npy"),
    "V11_tree":  ("./submission_output_v11_tree/oof_v11.npy",
                  "./submission_output_v11_tree/test_v11.npy"),
    "V9_tree":   ("./submission_output_v9_tree/oof_v9.npy",
                  "./submission_output_v9_tree/test_v9.npy"),
    "V8_tree":   ("./submission_output_v8_tree/oof_v8.npy",
                  "./submission_output_v8_tree/test_v8.npy"),
    "V7_tree":   ("./submission_output_v7_tree/oof_v7.npy",
                  "./submission_output_v7_tree/test_v7.npy"),
    "TV4_sqrt":  ("./submission_output_transformer_v4_sqrt/oof_predictions.npy",
                  "./submission_output_transformer_v4_sqrt/test_predictions.npy"),
    "TV3_log":   ("./submission_output_transformer_v3_log/oof_predictions.npy",
                  "./submission_output_transformer_v3_log/test_predictions.npy"),
    "TV1":       ("./submission_output_transformer_v1/oof_predictions.npy",
                  "./submission_output_transformer_v1/test_predictions.npy"),
    "LSTM":      ("./submission_output_lstm_zscore/oof_predictions.npy",
                  "./submission_output_lstm_zscore/test_predictions.npy"),
}

# 메타 모델 입력에 포함할 핵심 원시 특성
# (V13 make_features로 계산되므로 V13 OOF 있어야 함)
META_RAW_FEATURES = [
    # 미래 포화 노출 (V13 신규 - 극단값 예측의 핵심)
    "pack_sat_future_sum",
    "pack_sat_future_mean",
    "pack_util_future_high_90",
    "pack_util_future_high_95",
    "pack_util_future_high_99",
    "pack_util_future_streak",
    "danger_future_composite",
    "order_future_sum",
    "pack_sat_max_next12",
    "pack_sat_high_count12",
    # V10 피처
    "pack_sat_max_next3",
    "pack_sat_max_next5",
    "danger_score_next3",
    "pack_sat_high_next3",
    "pack_sat_extreme_next3",
    "pack_sat_velocity",
    "pack_sat_trend_ratio",
    # V9 피처
    "pack_saturation",
    "pack_saturation_cummax",
    "pack_saturation_cumsum",
    "pack_near_full_cumsum",
    # 기본 피처
    "pack_utilization",
    "order_inflow_15m",
    "congestion_score",
    "time_remaining",
    "time_frac",
    # 레이아웃 임베딩
    "layout_target_mean",
    "layout_target_q90",
    "layout_target_q99",
    "layout_target_max",
    "layout_is_seen",
    # 시나리오 통계
    "pack_saturation__sc_max",
    "pack_saturation__sc_mean",
    "danger_score_next3__sc_max",
    "pack_sat_future_sum__sc_max",
    "pack_util_future_high_99__sc_max",
]


def build_layout_embedding(train_df, layout_df):
    layout_target = train_df.groupby("layout_id")["avg_delay_minutes_next_30m"].agg(
        layout_target_mean=   "mean",
        layout_target_std=    lambda x: x.std() if len(x) > 1 else 0,
        layout_target_median= "median",
        layout_target_q90=    lambda x: x.quantile(0.90),
        layout_target_q99=    lambda x: x.quantile(0.99),
        layout_target_max=    "max",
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


def _future_sum(x):
    vals = x.values
    n = len(vals)
    cum = np.cumsum(vals[::-1])[::-1]
    result = np.zeros(n)
    result[:-1] = cum[1:]
    return pd.Series(result, index=x.index)


def _future_high_count(x, thresh):
    vals = x.values
    n = len(vals)
    high = (vals > thresh).astype(np.int32)
    cum = np.cumsum(high[::-1])[::-1]
    result = np.zeros(n)
    result[:-1] = cum[1:]
    return pd.Series(result, index=x.index)


def _future_max_streak(x, thresh=0.90):
    vals = (x.values > thresh).astype(int)
    n = len(vals)
    result = np.zeros(n)
    for i in range(n):
        max_run = curr_run = 0
        for v in vals[i+1:]:
            if v:
                curr_run += 1
                if curr_run > max_run: max_run = curr_run
            else: curr_run = 0
        result[i] = max_run
    return pd.Series(result, index=x.index)


def make_meta_raw_features(df, layout_df, embed_df):
    """핵심 원시 특성만 계산 (메타 모델 입력용)"""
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

    # Pack saturation 기본
    if "pack_utilization" in df.columns:
        df["pack_saturation"]        = (1.0 / (1.0 - df["pack_utilization"].clip(0, 0.999))).clip(0, 200)
        df["pack_saturation_cumsum"] = grp["pack_saturation"].cumsum()
        df["pack_saturation_cummax"] = grp["pack_saturation"].transform(lambda x: x.expanding().max())
        df["pack_near_full"]         = (df["pack_utilization"] > 0.85).astype(float)
        df["pack_near_full_cumsum"]  = grp["pack_near_full"].cumsum()

        # V10 forward-looking
        for lead in [3, 4, 5]:
            df[f"pack_utilization__lead{lead}"] = grp["pack_utilization"].shift(-lead).fillna(
                df["pack_utilization"].median())
        for lead in [1, 2, 3, 4, 5]:
            util_col = f"pack_utilization__lead{lead}"
            if util_col in df.columns:
                df[f"pack_sat_lead{lead}"] = (1.0/(1.0-df[util_col].clip(0,0.999))).clip(0,200)
        lead3 = ["pack_saturation"] + [f"pack_sat_lead{k}" for k in [1,2,3] if f"pack_sat_lead{k}" in df.columns]
        lead5 = ["pack_saturation"] + [f"pack_sat_lead{k}" for k in [1,2,3,4,5] if f"pack_sat_lead{k}" in df.columns]
        df["pack_sat_max_next3"] = df[lead3].max(axis=1)
        df["pack_sat_max_next5"] = df[lead5].max(axis=1)
        if "pack_sat_lead1" in df.columns:
            df["pack_sat_velocity"] = df["pack_sat_lead1"] - df["pack_saturation"]
        df["pack_sat_trend_ratio"] = (df["pack_sat_max_next3"] / (df["pack_saturation"] + 1.0)).clip(0, 10)
        df["pack_sat_high_next3"] = sum(
            (df.get(f"pack_sat_lead{k}", df["pack_saturation"]) > 50).astype(float) for k in [1,2,3])
        df["pack_sat_extreme_next3"] = sum(
            (df.get(f"pack_sat_lead{k}", df["pack_saturation"]) > 100).astype(float) for k in [1,2,3])

        # V13 총 미래 노출
        df["pack_sat_future_sum"]  = grp["pack_saturation"].transform(_future_sum)
        df["pack_sat_future_mean"] = grp["pack_saturation"].transform(
            lambda x: pd.Series(
                [x.iloc[i+1:].mean() if i+1 < len(x) else x.iloc[i] for i in range(len(x))],
                index=x.index
            )
        )
        for thresh, tname in [(0.90,"90"), (0.95,"95"), (0.99,"99")]:
            df[f"pack_util_future_high_{tname}"] = grp["pack_utilization"].transform(
                lambda x, t=thresh: _future_high_count(x, t))
        df["pack_util_future_streak"] = grp["pack_utilization"].transform(_future_max_streak)

        # 확장 leads 6-12
        med_pu = df["pack_utilization"].median()
        for lead in range(6, 13):
            df[f"pack_utilization__lead{lead}"] = grp["pack_utilization"].shift(-lead).fillna(med_pu)
            df[f"pack_sat_lead{lead}"] = (1.0/(1.0-df[f"pack_utilization__lead{lead}"].clip(0,0.999))).clip(0,200)
        all_leads = ["pack_saturation"] + [f"pack_sat_lead{k}" for k in range(1,13) if f"pack_sat_lead{k}" in df.columns]
        df["pack_sat_max_next12"] = df[all_leads].max(axis=1)
        df["pack_sat_high_count12"] = sum((df[c] > 50).astype(float) for c in all_leads if c != "pack_saturation")

    if "order_inflow_15m" in df.columns:
        med_oi = df["order_inflow_15m"].median()
        for lead in range(1, 13):
            if f"order_inflow__lead{lead}" not in df.columns:
                df[f"order_inflow__lead{lead}"] = grp["order_inflow_15m"].shift(-lead).fillna(med_oi)
        df["order_future_sum"] = grp["order_inflow_15m"].transform(_future_sum)
        if "pack_sat_future_sum" in df.columns:
            df["danger_future_composite"] = df["pack_sat_future_sum"] * df["order_future_sum"] / 10000.0

        lead_order = [f"order_inflow__lead{k}" for k in [1,2,3] if f"order_inflow__lead{k}" in df.columns]
        if lead_order:
            df["order_next3_sum"] = df[lead_order].sum(axis=1)

    if "pack_station_count" in df.columns and "pack_sat_max_next3" in df.columns:
        if "order_inflow__lead1" in df.columns:
            df["ops_lead1"] = df["order_inflow__lead1"] / df["pack_station_count"].clip(lower=1)
            df["danger_score_next3"] = df["pack_sat_max_next3"] * df["ops_lead1"]
    elif "pack_sat_max_next3" in df.columns and "order_inflow__lead1" in df.columns:
        df["danger_score_next3"] = df["pack_sat_max_next3"] * df["order_inflow__lead1"] / 10.0

    # 시나리오 통계
    for col in ["pack_saturation","pack_sat_future_sum","pack_util_future_high_99",
                "danger_score_next3","pack_sat_max_next12"]:
        if col not in df.columns: continue
        df[f"{col}__sc_max"]  = grp[col].transform("max")
        df[f"{col}__sc_mean"] = grp[col].transform("mean")
        df[f"{col}__sc_std"]  = grp[col].transform("std").fillna(0)

    return df


def main():
    t0 = time.time()
    print("Loading data...")
    train_df  = pd.read_csv(DATA_DIR / "train.csv")
    test_df   = pd.read_csv(DATA_DIR / "test.csv")
    layout_df = pd.read_csv(DATA_DIR / "layout_info.csv")
    sample    = pd.read_csv(DATA_DIR / "sample_submission.csv")

    # 훈련 데이터 정렬
    df = train_df.copy()
    df["__n__"] = df["ID"].str.extract(r"(\d+)", expand=False).fillna("0").astype(int)
    df = df.sort_values(["scenario_id","__n__"]).reset_index(drop=True)
    y = df["avg_delay_minutes_next_30m"].values

    # 테스트 데이터 정렬
    te_df_raw = test_df.copy()
    te_df_raw["__n__"] = te_df_raw["ID"].str.extract(r"(\d+)", expand=False).fillna("0").astype(int)
    te_df_raw = te_df_raw.sort_values(["scenario_id","__n__"]).reset_index(drop=True)
    id_to_te_idx = {row["ID"]: idx for idx, row in te_df_raw.iterrows()}

    # Level-0 모델 로드
    print("\n=== Level-0 모델 로드 ===")
    L0_train, L0_test = {}, {}
    for name, (oof_p, test_p) in MODEL_REGISTRY.items():
        if Path(oof_p).exists() and Path(test_p).exists():
            oof  = np.load(oof_p)
            test = np.load(test_p)
            if len(oof) == len(y) and len(test) == len(id_to_te_idx):
                cv = np.abs(oof - y).mean()
                L0_train[name] = oof
                L0_test[name]  = test
                print(f"  ✓ {name:12s}: CV={cv:.4f}, max={oof.max():.1f}")
            else:
                print(f"  ✗ {name:12s}: 크기 불일치")
        else:
            print(f"  - {name:12s}: 파일 없음")

    if len(L0_train) < 2:
        print("L0 모델 부족 (최소 2개 필요)!"); return

    # 원시 특성 계산
    print("\n원시 특성 계산 중...")
    embed_df = build_layout_embedding(train_df, layout_df)
    tr_feat_df = make_meta_raw_features(train_df, layout_df, embed_df)
    te_feat_df = make_meta_raw_features(test_df,  layout_df, embed_df)

    # 메타 특성 조립
    available_raw = [c for c in META_RAW_FEATURES if c in tr_feat_df.columns]
    print(f"사용 가능한 원시 특성: {len(available_raw)}/{len(META_RAW_FEATURES)}")

    # L0 OOF → 로그 변환 포함
    l0_names = list(L0_train.keys())
    l0_oof_mat  = np.column_stack([L0_train[n] for n in l0_names])
    l0_test_mat = np.column_stack([L0_test[n]  for n in l0_names])

    # 로그 스케일 L0 예측도 추가 (극단값 구분에 도움)
    l0_oof_log  = np.log1p(l0_oof_mat)
    l0_test_log = np.log1p(l0_test_mat)

    # 앙상블 통계 특성 (L0 예측의 mean/std/max/min)
    l0_ens_tr = np.column_stack([
        l0_oof_mat.mean(axis=1),
        l0_oof_mat.std(axis=1),
        l0_oof_mat.max(axis=1),
        l0_oof_mat.min(axis=1),
        np.percentile(l0_oof_mat, 75, axis=1),
        np.percentile(l0_oof_mat, 90, axis=1),
    ])
    l0_ens_te = np.column_stack([
        l0_test_mat.mean(axis=1),
        l0_test_mat.std(axis=1),
        l0_test_mat.max(axis=1),
        l0_test_mat.min(axis=1),
        np.percentile(l0_test_mat, 75, axis=1),
        np.percentile(l0_test_mat, 90, axis=1),
    ])

    # 원시 특성 행렬
    raw_tr = tr_feat_df[available_raw].fillna(0).values.astype(np.float32)
    raw_te = te_feat_df[available_raw].fillna(0).values.astype(np.float32)

    # 메타 특성 = L0_raw + L0_log + L0_ensemble_stats + raw_features
    X_meta_tr = np.hstack([l0_oof_mat, l0_oof_log, l0_ens_tr, raw_tr]).astype(np.float32)
    X_meta_te = np.hstack([l0_test_mat, l0_test_log, l0_ens_te, raw_te]).astype(np.float32)

    feat_names = (
        [f"l0_{n}_raw" for n in l0_names] +
        [f"l0_{n}_log" for n in l0_names] +
        ["l0_ens_mean","l0_ens_std","l0_ens_max","l0_ens_min","l0_ens_p75","l0_ens_p90"] +
        available_raw
    )

    groups = tr_feat_df["scenario_id"].values
    y_log  = np.log1p(y)

    print(f"\n메타 특성: {X_meta_tr.shape[1]}개")
    print(f"L0 모델: {len(l0_names)}개 ({l0_names})")

    # 메타 모델 파라미터 (과적합 방지를 위해 약하게 규제)
    lgb_meta = dict(
        objective="regression_l1", metric="mae",
        n_estimators=3000, learning_rate=0.03, num_leaves=127,
        min_child_samples=50, feature_fraction=0.7,
        bagging_fraction=0.8, bagging_freq=1,
        lambda_l1=0.5, lambda_l2=0.5, verbose=-1, n_jobs=4
    )
    lgb_meta_log = {**lgb_meta, "n_estimators": 3000}

    N_FOLDS = 5
    gkf = GroupKFold(n_splits=N_FOLDS)

    oof_meta_r = np.zeros(len(y))
    oof_meta_l = np.zeros(len(y))
    test_meta_r = np.zeros(len(id_to_te_idx))
    test_meta_l = np.zeros(len(id_to_te_idx))
    fold_maes = []

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X_meta_tr, y, groups)):
        print(f"\n=== Meta Fold {fold+1}/{N_FOLDS} ===")
        Xtr, Xva = X_meta_tr[tr_idx], X_meta_tr[va_idx]
        ytr_r, yva_r = y[tr_idx], y[va_idx]
        ytr_l, yva_l = y_log[tr_idx], np.log1p(yva_r)

        # Meta LGB raw
        m_r = lgb.train(lgb_meta,
                        lgb.Dataset(Xtr, ytr_r, feature_name=feat_names),
                        valid_sets=[lgb.Dataset(Xva, yva_r, reference=lgb.Dataset(Xtr, ytr_r))],
                        callbacks=[lgb.early_stopping(200, verbose=False), lgb.log_evaluation(500)])
        oof_meta_r[va_idx]  = m_r.predict(Xva).clip(0)
        test_meta_r        += m_r.predict(X_meta_te).clip(0) / N_FOLDS

        # Meta LGB log
        m_l = lgb.train(lgb_meta_log,
                        lgb.Dataset(Xtr, ytr_l, feature_name=feat_names),
                        valid_sets=[lgb.Dataset(Xva, yva_l, reference=lgb.Dataset(Xtr, ytr_l))],
                        callbacks=[lgb.early_stopping(200, verbose=False), lgb.log_evaluation(500)])
        oof_meta_l[va_idx]  = np.expm1(m_l.predict(Xva)).clip(0)
        test_meta_l        += np.expm1(m_l.predict(X_meta_te)).clip(0) / N_FOLDS

        mae_r = np.abs(oof_meta_r[va_idx] - yva_r).mean()
        mae_l = np.abs(oof_meta_l[va_idx] - yva_r).mean()
        blend_fold = 0.7*oof_meta_l[va_idx] + 0.3*oof_meta_r[va_idx]
        mae_b = np.abs(blend_fold - yva_r).mean()
        print(f"  meta_raw={mae_r:.4f}  meta_log={mae_l:.4f}  blend={mae_b:.4f}")
        print(f"  max_pred: raw={oof_meta_r[va_idx].max():.1f} log={oof_meta_l[va_idx].max():.1f}")
        fold_maes.append(mae_b)

    # 최적 blend weight 탐색
    print("\n=== Meta 블렌드 최적화 ===")
    best_cv, best_lw = 1e9, 0.7
    for lw in np.arange(0.5, 0.95, 0.02):
        blend = lw*oof_meta_l + (1-lw)*oof_meta_r
        cv = np.abs(blend - y).mean()
        if cv < best_cv: best_cv, best_lw = cv, lw
    print(f"최적 log weight: {best_lw:.2f} → CV={best_cv:.4f}")

    oof_meta  = best_lw*oof_meta_l + (1-best_lw)*oof_meta_r
    test_meta = best_lw*test_meta_l + (1-best_lw)*test_meta_r

    cv_meta = np.abs(oof_meta - y).mean()
    print(f"\n=== 메타 모델 최종 CV: {cv_meta:.4f} ===")
    print(f"메타 max pred: {oof_meta.max():.1f}")

    # 극단값 분석
    bins = [0, 5, 15, 30, 60, 100, 200, 800]
    print("\n=== 극단값 분석 (메타 vs L0 최고) ===")
    best_l0 = min(L0_train.items(), key=lambda x: np.abs(x[1]-y).mean())
    for label, oof_arr in [("Meta", oof_meta), (f"Best_L0({best_l0[0]})", best_l0[1])]:
        print(f"\n{label}:")
        for i in range(len(bins)-1):
            mask = (y >= bins[i]) & (y < bins[i+1])
            if mask.sum() == 0: continue
            p = oof_arr[mask]; t = y[mask]
            print(f"  [{bins[i]:4d}-{bins[i+1]:4d}]: N={mask.sum():5d} "
                  f"bias={(p-t).mean():+.1f} MAE={np.abs(p-t).mean():.2f} max_pred={p.max():.1f}")

    # 저장
    np.save(OUTPUT_DIR / "oof_meta.npy",  oof_meta)
    np.save(OUTPUT_DIR / "test_meta.npy", test_meta)

    # 제출 파일
    pred_ordered = np.array([test_meta[id_to_te_idx[rid]] for rid in sample["ID"]])
    sub = sample.copy()
    sub["avg_delay_minutes_next_30m"] = pred_ordered.clip(0)
    sub.to_csv(OUTPUT_DIR / "submission_meta.csv", index=False)
    print(f"\nTest: mean={pred_ordered.mean():.2f} max={pred_ordered.max():.2f}")
    print(f"제출 파일: {OUTPUT_DIR}/submission_meta.csv")
    print(f"Elapsed: {(time.time()-t0)/60:.1f} min")

    json.dump({
        "cv": float(cv_meta),
        "fold_cv": float(np.mean(fold_maes)),
        "l0_models": l0_names,
        "l0_cvs": {n: float(np.abs(L0_train[n]-y).mean()) for n in l0_names},
        "meta_features": X_meta_tr.shape[1],
        "test_max": float(test_meta.max()),
        "test_mean": float(pred_ordered.mean()),
    }, open(OUTPUT_DIR / "summary.json", "w"), indent=2)


if __name__ == "__main__":
    main()
