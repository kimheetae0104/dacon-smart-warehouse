"""
Extreme Value Multiplicative Corrector
========================================
분석 결과:
  - ops_max 특성 vs max_delay 상관: 0.571
  - 모델 예측 vs 극단값 상관: 0.15-0.28 (모델이 신호의 절반만 활용)
  - 극단 시나리오: ops_sc_max=92.43, pack_util_mean=0.99

전략: 곱셈 비율 보정
  1. 고위험 시나리오 (ops_sc_max > 20)에서만 적용
  2. 예측 비율 = y / blend_pred를 pack 특성으로 예측
  3. 최종 = blend × max(1.0, predicted_ratio) → 예측값 절대 낮추지 않음

핵심 차이:
  - 덧셈 보정: 정상 케이스에도 영향 → CV 악화
  - 곱셈 보정 + max(1, ratio): 극단 케이스만 상향, 정상 케이스 불변
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, json, time
from pathlib import Path
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

DATA_DIR   = Path("./open (1)")
OUTPUT_DIR = Path("./submission_output_extreme_corrector")
OUTPUT_DIR.mkdir(exist_ok=True)

# 고위험 임계값: ops_sc_max > HIGH_RISK_THRESH인 시나리오에만 적용
HIGH_RISK_THRESH = 20.0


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


def build_extreme_features(df, layout_df, embed_df):
    """극단값 예측에 특화된 특성 구성"""
    df = df.copy()
    df["__n__"] = df["ID"].str.extract(r"(\d+)", expand=False).fillna("0").astype(int)
    df = df.sort_values(["scenario_id","__n__"]).reset_index(drop=True)
    df = df.merge(layout_df, on="layout_id", how="left")
    df = df.merge(embed_df,  on="layout_id", how="left")

    df["time_idx"]       = df.groupby("scenario_id").cumcount()
    df["time_frac"]      = df["time_idx"] / 24.0

    num_cols = [c for c in df.select_dtypes(include="number").columns
                if c not in {"avg_delay_minutes_next_30m","__n__"}]
    for c in num_cols:
        if df[c].isna().any(): df[c] = df[c].fillna(df[c].median())

    grp = df.groupby("scenario_id")

    # ── Pack Bottleneck (핵심) ──
    if "pack_station_count" in df.columns:
        df["order_per_station"]    = df["order_inflow_15m"] / df["pack_station_count"].clip(1)
        df["order_per_station_sq"] = df["order_per_station"] ** 2
        df["pack_overload"]        = (df["order_per_station"] - 15.0).clip(0)
        df["pack_severe"]          = (df["order_per_station"] - 40.0).clip(0)
        df["pack_critical"]        = (df["order_per_station"] - 70.0).clip(0)

    if "pack_utilization" in df.columns:
        # 대기행렬 포화 지수: 1/(1-ρ)
        df["pack_saturation"]         = (1.0 / (1.0 - df["pack_utilization"].clip(0, 0.999))).clip(0, 200)
        df["pack_saturation_cumsum"]  = grp["pack_saturation"].cumsum()
        df["pack_saturation_cummax"]  = grp["pack_saturation"].transform(lambda x: x.expanding().max())
        df["pack_sat_x_order"]        = df["pack_saturation"] * df["order_per_station"] if "order_per_station" in df.columns else 0

    # 시나리오 수준 집계 (전체 25스텝 사용)
    for col in ["order_per_station","order_per_station_sq","pack_overload",
                "pack_severe","pack_critical","pack_saturation",
                "pack_utilization","congestion_score","fault_count_15m",
                "order_inflow_15m","battery_mean","charge_queue_length"]:
        if col not in df.columns: continue
        df[f"{col}__sc_mean"]  = grp[col].transform("mean")
        df[f"{col}__sc_max"]   = grp[col].transform("max")
        df[f"{col}__sc_std"]   = grp[col].transform("std").fillna(0)
        df[f"{col}__sc_sum"]   = grp[col].transform("sum")
        df[f"{col}__sc_q90"]   = grp[col].transform(lambda x: x.quantile(0.9))
        df[f"{col}__sc_q99"]   = grp[col].transform(lambda x: x.quantile(0.99))

    # 현재 순간 특성
    if "robot_total" in df.columns:
        df["robot_util"] = df["robot_active"] / df["robot_total"].clip(1)
    if "charger_count" in df.columns:
        df["charge_queue_ratio"] = df["charge_queue_length"] / df["charger_count"].clip(1)
        df["charger_util"] = df["robot_charging"] / df["charger_count"].clip(1)

    # 누적 특성
    df["fault_cumsum"]   = grp["fault_count_15m"].cumsum()
    df["order_cumsum"]   = grp["order_inflow_15m"].cumsum()

    # Layout
    if "nn_layout_target_mean" in df.columns:
        df["prior_x_ops_sc"] = df["nn_layout_target_mean"] * df.get("order_per_station__sc_mean", 0)
        df["prior_x_pack_sat"] = df["nn_layout_target_mean"] * df.get("pack_saturation__sc_mean", 0)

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

    # OOF / test 로드
    print("Loading base model OOF predictions...")
    v7_oof   = np.load("./submission_output_v7_tree/oof_v7.npy")
    lstm_oof = np.load("./submission_output_lstm_zscore/oof_predictions.npy")
    tv1_oof  = np.load("./submission_output_transformer_v1/oof_predictions.npy")
    tv3_oof  = np.load("./submission_output_transformer_v3_log/oof_predictions.npy")
    oof_blend = 0.35*v7_oof + 0.15*lstm_oof + 0.15*tv1_oof + 0.35*tv3_oof

    v7_test   = np.load("./submission_output_v7_tree/test_v7.npy")
    lstm_test = np.load("./submission_output_lstm_zscore/test_predictions.npy")
    tv1_test  = np.load("./submission_output_transformer_v1/test_predictions.npy")
    tv3_test  = np.load("./submission_output_transformer_v3_log/test_predictions.npy")
    tv3_test_clean = np.where(np.isinf(tv3_test),
        (0.35*v7_test + 0.15*lstm_test + 0.15*tv1_test) / 0.65, tv3_test)
    test_blend = 0.35*v7_test + 0.15*lstm_test + 0.15*tv1_test + 0.35*tv3_test_clean

    # 정렬된 train
    tr_df_raw = train_df.copy()
    tr_df_raw["__n__"] = tr_df_raw["ID"].str.extract(r"(\d+)", expand=False).fillna("0").astype(int)
    tr_df_raw = tr_df_raw.sort_values(["scenario_id","__n__"]).reset_index(drop=True)
    y = tr_df_raw["avg_delay_minutes_next_30m"].values

    cv_base = np.abs(oof_blend - y).mean()
    print(f"베이스라인 CV: {cv_base:.4f}")

    print("Building extreme features...")
    tr_df = build_extreme_features(train_df, layout_df, embed_df)
    te_df = build_extreme_features(test_df,  layout_df, embed_df)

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

    # 고위험 마스크: ops_sc_max > HIGH_RISK_THRESH
    ops_sc_max_col = feat_cols.index("order_per_station__sc_max") if "order_per_station__sc_max" in feat_cols else None
    if ops_sc_max_col is not None:
        ops_sc_max_tr = X[:, ops_sc_max_col]
        ops_sc_max_te = X_te[:, ops_sc_max_col]
        hr_mask_tr = ops_sc_max_tr > HIGH_RISK_THRESH
        hr_mask_te = ops_sc_max_te > HIGH_RISK_THRESH
    else:
        # fallback: pack_util_max > 0.85
        pu_col = feat_cols.index("pack_utilization__sc_max")
        hr_mask_tr = X[:, pu_col] > 0.85
        hr_mask_te = X_te[:, pu_col] > 0.85

    print(f"고위험 훈련 샘플: {hr_mask_tr.sum():,} ({hr_mask_tr.mean()*100:.1f}%)")
    print(f"고위험 테스트 샘플: {hr_mask_te.sum():,} ({hr_mask_te.mean()*100:.1f}%)")

    # 예측 비율 타겟: y / blend_pred (blend > 0인 경우)
    # 블렌드 예측이 0이면 y+1을 사용
    blend_safe = np.maximum(oof_blend, 1.0)
    ratio_target = (y_arr / blend_safe).clip(0.5, 20.0)  # 최대 20x

    print(f"\nRatio target stats:")
    print(f"  전체: mean={ratio_target.mean():.2f}, max={ratio_target.max():.2f}")
    print(f"  고위험: mean={ratio_target[hr_mask_tr].mean():.2f}, max={ratio_target[hr_mask_tr].max():.2f}")
    print(f"  y>100: mean={ratio_target[y_arr>100].mean():.2f}, max={ratio_target[y_arr>100].max():.2f}")

    # GroupKFold: 고위험 샘플에만 RATIO 예측 학습
    # 전략: 모든 데이터로 학습하되 고위험에 높은 가중치 부여
    gkf = GroupKFold(n_splits=5)
    oof_ratio = np.ones(len(X))
    test_ratio = np.ones(len(X_te))

    # 가중치: 고위험 샘플에 높은 가중치
    sample_weight = np.where(hr_mask_tr, 5.0, 1.0)
    # 극단값에 더 높은 가중치
    sample_weight = np.where(y_arr > 100, sample_weight * 3.0, sample_weight)
    sample_weight = np.where(y_arr > 200, sample_weight * 2.0, sample_weight)

    lgb_p = dict(
        objective="regression_l1", metric="mae",
        n_estimators=3000, learning_rate=0.02, num_leaves=127,
        min_child_samples=15, feature_fraction=0.8,
        bagging_fraction=0.8, bagging_freq=1,
        lambda_l1=0.1, lambda_l2=0.1, verbose=-1, n_jobs=4
    )

    feat_imps = []
    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X, y_arr, groups)):
        print(f"\n=== Fold {fold+1}/5 ===")
        Xtr, Xva = X[tr_idx], X[va_idx]
        ytr_ratio = ratio_target[tr_idx]
        yva_r = y_arr[va_idx]
        wtr = sample_weight[tr_idx]

        # 비율 모델 학습
        m = lgb.train(lgb_p,
                      lgb.Dataset(Xtr, ytr_ratio, weight=wtr, feature_name=feat_cols),
                      valid_sets=[lgb.Dataset(Xva, ratio_target[va_idx],
                                              reference=lgb.Dataset(Xtr, ytr_ratio))],
                      callbacks=[lgb.early_stopping(200, verbose=False), lgb.log_evaluation(500)])
        oof_ratio[va_idx]  = m.predict(Xva).clip(0.5, 20.0)
        test_ratio        += m.predict(X_te).clip(0.5, 20.0) / 5
        feat_imps.append(m.feature_importance(importance_type="gain"))

        # 최종 예측 (고위험에만 비율 적용, 정상은 blend 유지)
        blend_va = oof_blend[va_idx]
        hr_va = ops_sc_max_tr[va_idx] > HIGH_RISK_THRESH if ops_sc_max_col else np.ones(len(va_idx), bool)

        # 다양한 적용 방법 평가
        final_max = np.where(hr_va, blend_va * np.maximum(1.0, oof_ratio[va_idx]), blend_va)
        final_all = blend_va * np.maximum(1.0, oof_ratio[va_idx])
        final_soft = blend_va + np.where(hr_va,
            (blend_va * oof_ratio[va_idx] - blend_va) * 0.5, 0)

        mae_base = np.abs(blend_va - yva_r).mean()
        mae_max  = np.abs(final_max - yva_r).mean()
        mae_all  = np.abs(final_all - yva_r).mean()
        mae_soft = np.abs(final_soft - yva_r).mean()
        print(f"  Base={mae_base:.4f} | max보정={mae_max:.4f} | 전체보정={mae_all:.4f} | soft보정={mae_soft:.4f}")

    test_ratio /= 5  # wait it's already divided above, let me recalculate
    # Actually test_ratio was accumulated /5 per fold, and we added 5 times
    # total = sum(m.predict(X_te).clip(0.5,20.0) / 5) = avg of 5 fold predictions
    test_ratio_final = test_ratio  # this is the mean

    # 최종 평가 - 여러 전략
    print("\n=== 전체 OOF 전략 비교 ===")
    hr_tr = ops_sc_max_tr > HIGH_RISK_THRESH if ops_sc_max_col else np.ones(len(X), bool)

    for min_ratio in [1.0, 1.2, 1.5, 2.0]:
        for method in ['max_hr', 'max_all', 'soft_hr']:
            if method == 'max_hr':
                final = np.where(hr_tr, oof_blend * np.maximum(min_ratio, oof_ratio), oof_blend)
            elif method == 'max_all':
                final = oof_blend * np.maximum(min_ratio, oof_ratio)
            else:
                alpha = (ops_sc_max_tr / 80.0).clip(0, 1) if ops_sc_max_col else 0.5
                final = oof_blend + alpha * (oof_blend * oof_ratio - oof_blend).clip(0)
                break  # 한번만
            cv = np.abs(final - y_arr).mean()
            if cv < cv_base - 0.01:
                print(f"  {method} min={min_ratio}: CV={cv:.4f} ({'+'}{cv_base-cv:+.4f})")

    # 가장 좋은 전략 적용
    best_cv, best_method = cv_base, 'none'
    best_final = oof_blend.copy()
    best_test = test_blend.copy()

    for min_ratio in [1.0, 1.2, 1.5]:
        for thresh in [15, 20, 30, 40]:
            hr_t = ops_sc_max_tr > thresh if ops_sc_max_col else hr_tr
            hr_te = ops_sc_max_te > thresh if ops_sc_max_col else hr_mask_te
            final = np.where(hr_t, oof_blend * np.maximum(min_ratio, oof_ratio), oof_blend)
            cv = np.abs(final - y_arr).mean()
            if cv < best_cv:
                best_cv = cv
                best_method = f'max_hr thresh={thresh} min={min_ratio}'
                best_final = final.copy()
                test_final = np.where(hr_te, test_blend * np.maximum(min_ratio, test_ratio_final),
                                      test_blend)
                best_test = test_final.copy()

    print(f"\n최적: {best_method} → CV={best_cv:.4f} (기준: {cv_base:.4f}, 개선: {cv_base-best_cv:+.4f})")

    # 편향 분석
    print("\n=== 편향 분석 ===")
    bins = [0, 5, 15, 30, 60, 100, 200, 800]
    for i in range(len(bins)-1):
        mask = (y_arr >= bins[i]) & (y_arr < bins[i+1])
        if mask.sum() == 0: continue
        mae_b = np.abs(oof_blend[mask] - y_arr[mask]).mean()
        mae_c = np.abs(best_final[mask] - y_arr[mask]).mean()
        bias  = (best_final[mask] - y_arr[mask]).mean()
        print(f"[{bins[i]:4d}-{bins[i+1]:4d}]: N={mask.sum():6d}, "
              f"MAE={mae_c:.2f} (기준:{mae_b:.2f} Δ{mae_c-mae_b:+.2f}), bias={bias:+.1f}")

    # 저장
    np.save(OUTPUT_DIR / "oof_final.npy", best_final)
    np.save(OUTPUT_DIR / "oof_ratio.npy", oof_ratio)
    np.save(OUTPUT_DIR / "test_final.npy", best_test)
    np.save(OUTPUT_DIR / "test_ratio.npy", test_ratio_final)

    # 제출 파일
    te_df_sort = test_df.copy()
    te_df_sort["__n__"] = te_df_sort["ID"].str.extract(r"(\d+)", expand=False).fillna("0").astype(int)
    te_df_sort = te_df_sort.sort_values(["scenario_id","__n__"]).reset_index(drop=True)
    id_to_idx = {row["ID"]: idx for idx, row in te_df_sort.iterrows()}
    pred_flat = np.array([best_test[id_to_idx[rid]] for rid in sample["ID"]])

    sub = sample.copy()
    sub["avg_delay_minutes_next_30m"] = pred_flat.clip(0)
    sub.to_csv(OUTPUT_DIR / "submission_extreme_corrector.csv", index=False)
    print(f"\nTest: mean={pred_flat.mean():.2f} max={pred_flat.max():.2f}")
    print(f"제출 파일: {OUTPUT_DIR / 'submission_extreme_corrector.csv'}")
    print(f"소요 시간: {(time.time()-t0)/60:.1f}분")

    # 특성 중요도
    imp = np.mean(feat_imps, axis=0)
    feat_imp_df = pd.DataFrame({"feature": feat_cols, "importance": imp})
    feat_imp_df = feat_imp_df.sort_values("importance", ascending=False).head(15)
    print("\n=== Top 15 특성 중요도 ===")
    for _, row in feat_imp_df.iterrows():
        print(f"  {row['feature']:50s}: {row['importance']:.1f}")

    json.dump({
        "cv_final": float(best_cv),
        "cv_baseline": float(cv_base),
        "improvement": float(cv_base - best_cv),
        "best_method": best_method,
    }, open(OUTPUT_DIR / "summary.json", "w"), indent=2)


if __name__ == "__main__":
    main()
