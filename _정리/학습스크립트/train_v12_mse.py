"""
V12 MSE: V10 features + MSE loss (conditional mean instead of median)
=========================================================================
핵심 이론:
  MAE loss → conditional median 예측 → 극단값 시스템적 과소 예측
  MSE loss → conditional mean  예측 → heavy-tail에서 median < mean → 더 높은 예측!

실험:
  V10 features (529개) + 다음 모델들:
  1. LGB_mse (raw, MSE 손실)
  2. LGB_mse_log (log1p 후 MSE)
  3. XGB_mse (reg:squarederror)
  4. LGB_tweedie (복합 포아송-감마 분포, variance_power=1.5)
  5. LGB_huber (Huber 손실, alpha=1.0 = delta=1.0)

기대:
  - MSE는 MAE보다 극단값에 더 높은 가중치 부여
  - Tweedie는 0 값 포함 오른쪽 치우침 분포에 적합
  - 이 모델들의 OOF가 기존 MAE 모델과 블렌딩되면 극단값 개선

NOTE: 이 모델의 개별 CV는 MAE 기준이므로 8.5보다 나쁠 수 있음
     중요한 것은 기존 모델과의 앙상블 성능!
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, json, time
from pathlib import Path
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
import xgboost as xgb

DATA_DIR   = Path("./open (1)")
OUTPUT_DIR = Path("./submission_output_v12_mse")
OUTPUT_DIR.mkdir(exist_ok=True)

# V10의 make_features 함수를 재사용하므로 V10 스크립트에서 import
# (코드 중복 방지를 위해 exec 사용)
exec(open("train_v10_tree.py").read().split("def main()")[0])


def main():
    t0 = time.time()
    print("Loading data (V12 MSE experiment)...")
    train_df  = pd.read_csv(DATA_DIR / "train.csv")
    test_df   = pd.read_csv(DATA_DIR / "test.csv")
    layout_df = pd.read_csv(DATA_DIR / "layout_info.csv")
    sample    = pd.read_csv(DATA_DIR / "sample_submission.csv")

    print("Building layout embedding...")
    embed_df = build_layout_embedding(train_df, layout_df)

    print("Building V10 features...")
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

    print(f"Features: {len(feat_cols)}")
    print(f"Train: {X.shape}  Test: {X_te.shape}")

    # ── 모델 파라미터 ──────────────────────────────────────────────────
    base_lgb = dict(
        n_estimators=5000, learning_rate=0.02, num_leaves=255,
        min_child_samples=20, feature_fraction=0.8,
        bagging_fraction=0.8, bagging_freq=1,
        lambda_l1=0.1, lambda_l2=0.1, verbose=-1, n_jobs=4
    )

    # MSE 파라미터
    lgb_mse = {**base_lgb, "objective": "regression_l2", "metric": "mse"}
    lgb_mse_log = {**base_lgb, "objective": "regression_l2", "metric": "mse"}

    # Tweedie 파라미터 (variance_power=1.5 = 복합 포아송-감마)
    lgb_tweedie = {**base_lgb, "objective": "tweedie", "metric": "tweedie",
                   "tweedie_variance_power": 1.5}

    xgb_mse_p = dict(
        objective="reg:squarederror", n_estimators=5000,
        learning_rate=0.02, max_depth=7, subsample=0.8,
        colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=0.1,
        tree_method="hist", n_jobs=4, verbosity=0
    )

    N_FOLDS = 5
    gkf     = GroupKFold(n_splits=N_FOLDS)

    oof_lgb_mse  = np.zeros(len(X))
    oof_lgb_ml   = np.zeros(len(X))  # MSE on log target
    oof_lgb_tw   = np.zeros(len(X))  # Tweedie
    oof_xgb_mse  = np.zeros(len(X))

    test_lgb_mse  = np.zeros(len(X_te))
    test_lgb_ml   = np.zeros(len(X_te))
    test_lgb_tw   = np.zeros(len(X_te))
    test_xgb_mse  = np.zeros(len(X_te))

    fold_maes = []

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X, y_raw, groups)):
        print(f"\n=== Fold {fold+1}/{N_FOLDS} ===")
        Xtr, Xva = X[tr_idx], X[va_idx]
        ytr_r, yva_r = y_raw[tr_idx], y_raw[va_idx]
        ytr_l = y_log[tr_idx]; yva_l = np.log1p(yva_r)

        # ── LGB MSE raw ──────────────────────────────────────────────
        m = lgb.train(lgb_mse,
                      lgb.Dataset(Xtr, ytr_r, feature_name=feat_cols),
                      valid_sets=[lgb.Dataset(Xva, yva_r, reference=lgb.Dataset(Xtr, ytr_r))],
                      callbacks=[lgb.early_stopping(200, verbose=False), lgb.log_evaluation(1000)])
        oof_lgb_mse[va_idx]  = m.predict(Xva).clip(0)
        test_lgb_mse        += m.predict(X_te).clip(0) / N_FOLDS

        # ── LGB MSE log (MSE in log space → 큰 오차에 더 민감) ────────
        m = lgb.train(lgb_mse_log,
                      lgb.Dataset(Xtr, ytr_l, feature_name=feat_cols),
                      valid_sets=[lgb.Dataset(Xva, yva_l, reference=lgb.Dataset(Xtr, ytr_l))],
                      callbacks=[lgb.early_stopping(200, verbose=False), lgb.log_evaluation(1000)])
        oof_lgb_ml[va_idx]  = np.expm1(m.predict(Xva)).clip(0)
        test_lgb_ml        += np.expm1(m.predict(X_te)).clip(0) / N_FOLDS

        # ── LGB Tweedie ──────────────────────────────────────────────
        m = lgb.train(lgb_tweedie,
                      lgb.Dataset(Xtr, (ytr_r + 0.01).clip(0.01), feature_name=feat_cols),
                      valid_sets=[lgb.Dataset(Xva, (yva_r + 0.01).clip(0.01),
                                              reference=lgb.Dataset(Xtr, ytr_r))],
                      callbacks=[lgb.early_stopping(200, verbose=False), lgb.log_evaluation(1000)])
        oof_lgb_tw[va_idx]  = (m.predict(Xva) - 0.01).clip(0)
        test_lgb_tw        += (m.predict(X_te) - 0.01).clip(0) / N_FOLDS

        # ── XGB MSE raw ──────────────────────────────────────────────
        mx = xgb.XGBRegressor(**xgb_mse_p, early_stopping_rounds=200)
        mx.fit(Xtr, ytr_r, eval_set=[(Xva, yva_r)], verbose=False)
        oof_xgb_mse[va_idx]  = mx.predict(Xva).clip(0)
        test_xgb_mse        += mx.predict(X_te).clip(0) / N_FOLDS

        # ── 각 모델 MAE (validation) ──────────────────────────────────
        mae_mse  = np.abs(oof_lgb_mse[va_idx] - yva_r).mean()
        mae_ml   = np.abs(oof_lgb_ml[va_idx] - yva_r).mean()
        mae_tw   = np.abs(oof_lgb_tw[va_idx] - yva_r).mean()
        mae_xmse = np.abs(oof_xgb_mse[va_idx] - yva_r).mean()

        # V12 blend: 4모델 평균
        blend_v12 = (oof_lgb_mse[va_idx] + oof_lgb_ml[va_idx] +
                     oof_lgb_tw[va_idx] + oof_xgb_mse[va_idx]) / 4
        mae_blend = np.abs(blend_v12 - yva_r).mean()

        print(f"  LGB_mse={mae_mse:.4f} LGB_ml={mae_ml:.4f} "
              f"LGB_tw={mae_tw:.4f} XGB_mse={mae_xmse:.4f} blend={mae_blend:.4f}")
        print(f"  max predictions: mse={oof_lgb_mse[va_idx].max():.1f}, "
              f"ml={oof_lgb_ml[va_idx].max():.1f}, tw={oof_lgb_tw[va_idx].max():.1f}, "
              f"xmse={oof_xgb_mse[va_idx].max():.1f}")
        fold_maes.append(mae_blend)

    # ── 최종 V12 blend ──────────────────────────────────────────────
    v12_oof = (oof_lgb_mse + oof_lgb_ml + oof_lgb_tw + oof_xgb_mse) / 4
    v12_test = (test_lgb_mse + test_lgb_ml + test_lgb_tw + test_xgb_mse) / 4
    cv_v12 = np.abs(v12_oof - y_raw).mean()
    print(f"\n=== V12 MSE CV: {cv_v12:.4f} ===")
    print(f"V12 max pred: {v12_oof.max():.1f}")

    # 극단값 분석
    bins = [0, 5, 15, 30, 60, 100, 200, 800]
    print("\n=== V12 극단값 예측 분석 ===")
    for i in range(len(bins)-1):
        mask = (y_raw >= bins[i]) & (y_raw < bins[i+1])
        if mask.sum() == 0: continue
        pred_b = v12_oof[mask]; true_b = y_raw[mask]
        print(f"[{bins[i]:4d}-{bins[i+1]:4d}]: N={mask.sum():6d}, "
              f"bias={(pred_b-true_b).mean():+.1f}, MAE={np.abs(pred_b-true_b).mean():.2f}, "
              f"max_pred={pred_b.max():.1f}")

    np.save(OUTPUT_DIR / "oof_v12.npy", v12_oof)
    np.save(OUTPUT_DIR / "test_v12.npy", v12_test)

    # 기존 모델과의 최적 앙상블 탐색
    baseline_paths = {
        "V7":    "./submission_output_v7_tree/oof_v7.npy",
        "LSTM":  "./submission_output_lstm_zscore/oof_predictions.npy",
        "TV1":   "./submission_output_transformer_v1/oof_predictions.npy",
        "TV3":   "./submission_output_transformer_v3_log/oof_predictions.npy",
    }
    oof_models = {"V12": v12_oof}
    for name, path in baseline_paths.items():
        if Path(path).exists():
            oof_models[name] = np.load(path)
            print(f"Loaded {name}: CV={np.abs(oof_models[name]-y_raw).mean():.4f}")

    if len(oof_models) >= 2:
        print(f"\n=== V12와 기존 모델 앙상블 탐색 ===")
        best_cv, best_w = 1e9, None
        for wv12 in np.arange(0.05, 0.35, 0.05):
            for wv7 in np.arange(0.20, 0.50, 0.05):
                for wl in np.arange(0.05, 0.25, 0.05):
                    wt = round(1.0-wv12-wv7-wl, 2)
                    if wt < 0.10 or wt > 0.50: continue
                    blend = (wv12*v12_oof + wv7*oof_models.get("V7", 0) +
                             wl*oof_models.get("LSTM", 0) + wt*oof_models.get("TV3", 0))
                    cv = np.abs(blend - y_raw).mean()
                    if cv < best_cv:
                        best_cv = cv
                        best_w = {"V12": wv12, "V7": wv7, "LSTM": wl, "TV3": wt}
        print(f"Best blend: {best_w} → CV={best_cv:.4f}")

    # 제출 파일
    te_df_reset = te_df.reset_index(drop=True)
    id_map = {row["ID"]: idx for idx, row in te_df_reset.iterrows()}
    pred_ordered = np.array([v12_test[id_map[rid]] for rid in sample["ID"]])
    sub = sample.copy()
    sub["avg_delay_minutes_next_30m"] = pred_ordered.clip(0)
    sub.to_csv(OUTPUT_DIR / "submission_v12.csv", index=False)
    print(f"\nTest: mean={pred_ordered.mean():.2f} max={pred_ordered.max():.2f}")
    print(f"Elapsed: {(time.time()-t0)/60:.1f} min")

    json.dump({
        "cv": float(cv_v12),
        "fold_cv": float(np.mean(fold_maes)),
        "features": len(feat_cols),
        "test_max": float(v12_test.max()),
        "changes": ["mse_loss", "tweedie_loss", "v10_features"]
    }, open(OUTPUT_DIR / "summary.json", "w"), indent=2)


if __name__ == "__main__":
    main()
