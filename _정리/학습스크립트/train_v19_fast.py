"""
V19: Fast 2-Track Blend (LGB+XGB) + Pack Saturation + V14 Physics
===================================================================
V16 구조에서 개선:
  - LGB + XGB (CatBoost 제외, 속도 2배 향상)
  - V14 물리 피처 추가 (eff_cap, queue_est, robot_crisis)
  - pack_saturation 비선형 피처 추가
  - 극단값 sample weight 강화 (y>200=50, y>100=20, y>60=8)
  - log track 0.85 + raw track 0.15 blend

목표: stress MAE < 10.5, hybrid MAE < 8.2
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, json, time
from pathlib import Path
from sklearn.model_selection import GroupKFold
import lightgbm as lgb
import xgboost as xgb

BASE       = Path("/Users/gimhuitae/공모전/스마트창고공모전DACON")
DATA_DIR   = BASE / "open (1)"
OUTPUT_DIR = BASE / "submission_output_v19_fast"
OUTPUT_DIR.mkdir(exist_ok=True)
TMP_DIR    = BASE / ".val_tmp"
TMP_DIR.mkdir(exist_ok=True)

import sys
sys.path.insert(0, str(BASE))
src = open(BASE / "train_v15_extreme.py").read()
exec(src.split("def main()")[0], globals())


def add_v14_physics(df):
    grp = df.groupby("scenario_id")

    if "battery_mean" in df.columns:
        df["battery_below_44"] = (44 - df["battery_mean"]).clip(lower=0)

    if "charger_count" in df.columns:
        df["charger_util"] = df["robot_charging"] / df["charger_count"].clip(lower=1)
        df["charge_queue_ratio"] = df["charge_queue_length"] / df["charger_count"].clip(lower=1)

    if all(c in df.columns for c in ["battery_below_44", "charge_queue_ratio"]):
        df["robot_crisis"] = df["battery_below_44"] * df["charge_queue_ratio"]

    if all(c in df.columns for c in ["robot_active", "congestion_score"]):
        df["eff_cap"] = df["robot_active"] * (1 - df["congestion_score"].clip(0, 100) / 100)

    if all(c in df.columns for c in ["order_inflow_15m", "eff_cap"]):
        df["queue_est"] = (grp["order_inflow_15m"].cumsum()
                          - grp["eff_cap"].cumsum()).clip(lower=0)

    for col in ["charger_util", "charge_queue_ratio", "robot_crisis"]:
        if col not in df.columns:
            continue
        lv = grp[col].shift(1).fillna(0)
        df[f"{col}__lag2"]      = grp[col].shift(2).fillna(0)
        df[f"{col}__rollmax3"]  = lv.transform(lambda x: x.rolling(3, min_periods=1).max())
        df[f"{col}__expmean"]   = lv.transform(lambda x: x.ewm(alpha=0.3, adjust=False).mean())

    if all(c in df.columns for c in ["pack_utilization", "congestion_score"]):
        df["smooth_pack_extreme"] = (df["pack_saturation"] /
                                     (df["congestion_score"].clip(0.01) + 1)) if "pack_saturation" in df.columns else 0.0

    return df


def main():
    t0 = time.time()
    print("=" * 62)
    print("  V19: Fast 2-Track (LGB+XGB) + V14 Physics + Pack Sat")
    print("  log 0.85 + raw 0.15  |  stress holdout 완전 제외")
    print("=" * 62)

    print("\n[1] 데이터 로드...")
    train_df  = pd.read_csv(DATA_DIR / "train.csv")
    test_df   = pd.read_csv(DATA_DIR / "test.csv")
    layout_df = pd.read_csv(DATA_DIR / "layout_info.csv")
    sample    = pd.read_csv(DATA_DIR / "sample_submission.csv")

    stress_ids = pd.read_csv(BASE / "stress_scenario_ids.csv")['scenario_id'].values
    stress_set = set(stress_ids)
    print(f"  Stress: {len(stress_set):,}개")

    stress_mask  = train_df['scenario_id'].isin(stress_set).values
    train_rest   = train_df[~stress_mask].reset_index(drop=True)
    train_stress = train_df[stress_mask].reset_index(drop=True)
    print(f"  train_rest: {len(train_rest):,}행  |  stress: {len(train_stress):,}행")

    print("\n[2] 피처 생성 (V15 + V14 physics)...")
    embed_df = build_layout_embedding(train_rest, layout_df)
    tr_df = make_features(train_rest,  layout_df, embed_df)
    st_df = make_features(train_stress, layout_df, embed_df)
    te_df = make_features(test_df,      layout_df, embed_df)

    tr_df = add_v14_physics(tr_df)
    st_df = add_v14_physics(st_df)
    te_df = add_v14_physics(te_df)

    excl = {"ID", "scenario_id", "layout_id", "avg_delay_minutes_next_30m",
            "layout_type", "__n__",
            "layout_target_mean", "layout_target_std", "layout_target_median",
            "layout_target_q90", "layout_target_q99", "layout_target_max"}
    feat_cols = [c for c in tr_df.columns
                 if c not in excl and not pd.api.types.is_object_dtype(tr_df[c])]

    for col in feat_cols:
        for df_ in [st_df, te_df]:
            if col not in df_.columns:
                df_[col] = 0.0
    for col in feat_cols:
        med = tr_df[col].median()
        tr_df[col] = tr_df[col].fillna(med)
        st_df[col] = st_df[col].fillna(med)
        te_df[col] = te_df[col].fillna(med)

    X_rest   = tr_df[feat_cols].values.astype(np.float32)
    y_raw    = tr_df["avg_delay_minutes_next_30m"].values.astype(np.float32)
    y_log    = np.log1p(y_raw)
    X_stress = st_df[feat_cols].values.astype(np.float32)
    y_stress = train_stress["avg_delay_minutes_next_30m"].values.astype(np.float32)
    X_te     = te_df[feat_cols].values.astype(np.float32)
    groups   = tr_df["scenario_id"].values
    print(f"  Features: {len(feat_cols)}")

    # Sample weights
    w = np.ones(len(y_raw), dtype=np.float32)
    w[y_raw >= 200] = 50.0
    w[y_raw >= 100] = 20.0
    w[(y_raw >= 60) & (y_raw < 100)] = 8.0
    w[(y_raw >= 30) & (y_raw < 60)]  = 3.0

    lgb_params_log = dict(
        objective="regression_l1", metric="mae",
        num_leaves=255, learning_rate=0.04,
        feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=5,
        min_child_samples=20, lambda_l1=0.1, lambda_l2=0.1,
        n_estimators=3000, random_state=42, n_jobs=-1,
    )
    lgb_params_raw = {**lgb_params_log, "n_estimators": 2000}

    xgb_params_log = dict(
        objective="reg:absoluteerror", eval_metric="mae",
        n_estimators=2000, learning_rate=0.04,
        max_depth=7, subsample=0.8, colsample_bytree=0.7,
        min_child_weight=5, reg_alpha=0.1, reg_lambda=0.1,
        random_state=42, n_jobs=-1, tree_method="hist",
    )
    xgb_params_raw = {**xgb_params_log, "n_estimators": 1500}

    print("\n[3] 5-fold CV (log + raw track)...")
    kf = GroupKFold(n_splits=5)
    fold_maes = []; oof_blend = np.zeros(len(X_rest))
    log_preds_all = []; raw_preds_all = []
    te_log_sum = np.zeros(len(X_te), dtype=np.float64)
    te_raw_sum = np.zeros(len(X_te), dtype=np.float64)

    for fold, (tr_idx, va_idx) in enumerate(kf.split(X_rest, y_raw, groups)):
        print(f"\n  Fold {fold+1}/5...")
        Xtr, ytr_r, ytr_l, wtr = X_rest[tr_idx], y_raw[tr_idx], y_log[tr_idx], w[tr_idx]
        Xva, yva_r, yva_l       = X_rest[va_idx], y_raw[va_idx], y_log[va_idx]

        # Log track: LGB
        m_lgb_l = lgb.LGBMRegressor(**lgb_params_log)
        m_lgb_l.fit(Xtr, ytr_l, sample_weight=wtr,
                    eval_set=[(Xva, yva_l)], callbacks=[lgb.log_evaluation(500), lgb.early_stopping(100, verbose=False)])
        p_lgb_l = np.expm1(m_lgb_l.predict(Xva).clip(0))

        # Log track: XGB
        m_xgb_l = xgb.XGBRegressor(**xgb_params_log)
        m_xgb_l.fit(Xtr, ytr_l, sample_weight=wtr,
                    eval_set=[(Xva, yva_l)], verbose=False)
        p_xgb_l = np.expm1(m_xgb_l.predict(Xva).clip(0))

        log_va = 0.6 * p_lgb_l + 0.4 * p_xgb_l

        # Raw track: LGB
        m_lgb_r = lgb.LGBMRegressor(**lgb_params_raw)
        m_lgb_r.fit(Xtr, ytr_r, sample_weight=wtr,
                    eval_set=[(Xva, yva_r)], callbacks=[lgb.log_evaluation(500), lgb.early_stopping(100, verbose=False)])
        p_lgb_r = m_lgb_r.predict(Xva).clip(0)

        # Raw track: XGB
        m_xgb_r = xgb.XGBRegressor(**xgb_params_raw)
        m_xgb_r.fit(Xtr, ytr_r, sample_weight=wtr,
                    eval_set=[(Xva, yva_r)], verbose=False)
        p_xgb_r = m_xgb_r.predict(Xva).clip(0)

        raw_va = 0.6 * p_lgb_r + 0.4 * p_xgb_r

        blend_va = 0.85 * log_va + 0.15 * raw_va
        mae = np.mean(np.abs(yva_r - blend_va))
        fold_maes.append(mae)
        oof_blend[va_idx] = blend_va
        print(f"  Fold {fold+1}: log={np.mean(np.abs(yva_r - log_va)):.4f} raw={np.mean(np.abs(yva_r - raw_va)):.4f} blend={mae:.4f}")

        # Test 예측 누적
        te_log_sum += (0.6 * np.expm1(m_lgb_l.predict(X_te).clip(0)) +
                       0.4 * np.expm1(m_xgb_l.predict(X_te).clip(0)))
        te_raw_sum += (0.6 * m_lgb_r.predict(X_te).clip(0) +
                       0.4 * m_xgb_r.predict(X_te).clip(0))

    cv_mae = np.mean(fold_maes)
    print(f"\n  CV blend MAE: {cv_mae:.4f} (folds: {[f'{m:.4f}' for m in fold_maes]})")

    # OOF 저장
    oof_df = pd.DataFrame({
        'scenario_id': tr_df['scenario_id'].values,
        'scenario_step': tr_df['__n__'].values,
        'y_true_raw': y_raw,
        'pred_raw': oof_blend,
    })
    oof_df.to_csv(TMP_DIR / "oof_V19.csv", index=False)

    print("\n[4] Final model (train_rest full)...")
    # Full train on train_rest
    m_lgb_l_f = lgb.LGBMRegressor(**{**lgb_params_log, 'n_estimators': 2500})
    m_lgb_l_f.fit(X_rest, y_log, sample_weight=w)
    m_xgb_l_f = xgb.XGBRegressor(**{**xgb_params_log, 'n_estimators': 1500})
    m_xgb_l_f.fit(X_rest, y_log, sample_weight=w, verbose=False)
    m_lgb_r_f = lgb.LGBMRegressor(**{**lgb_params_raw, 'n_estimators': 1500})
    m_lgb_r_f.fit(X_rest, y_raw, sample_weight=w)
    m_xgb_r_f = xgb.XGBRegressor(**{**xgb_params_raw, 'n_estimators': 1200})
    m_xgb_r_f.fit(X_rest, y_raw, sample_weight=w, verbose=False)

    def final_blend(X):
        log_p = 0.6*np.expm1(m_lgb_l_f.predict(X).clip(0)) + 0.4*np.expm1(m_xgb_l_f.predict(X).clip(0))
        raw_p = 0.6*m_lgb_r_f.predict(X).clip(0) + 0.4*m_xgb_r_f.predict(X).clip(0)
        return 0.85 * log_p + 0.15 * raw_p

    # Stress holdout 평가
    st_pred = final_blend(X_stress)
    stress_mae = np.mean(np.abs(y_stress - st_pred))
    print(f"\n  Stress holdout MAE: {stress_mae:.4f}")
    print(f"  Stress pred: mean={st_pred.mean():.2f}, max={st_pred.max():.2f}, p99={np.quantile(st_pred, 0.99):.2f}")

    # 테스트 예측 (CV 평균 + final blend 50/50)
    te_log_avg = te_log_sum / 5
    te_raw_avg = te_raw_sum / 5
    te_cv = 0.85 * te_log_avg + 0.15 * te_raw_avg
    te_final = final_blend(X_te)
    te_pred = 0.5 * te_cv + 0.5 * te_final

    sub = sample.copy()
    sub['avg_delay_minutes_next_30m'] = te_pred.clip(0)
    sub_path = OUTPUT_DIR / f"submission_v19_cv{cv_mae:.4f}_stress{stress_mae:.4f}.csv"
    sub.to_csv(sub_path, index=False)
    print(f"\n  Test pred: mean={te_pred.mean():.2f}, max={te_pred.max():.2f}, p99={np.quantile(te_pred, 0.99):.2f}")
    print(f"  Saved: {sub_path}")

    result = {
        "cv_blend_mae": cv_mae,
        "fold_maes": fold_maes,
        "stress_mae": stress_mae,
        "features": len(feat_cols),
    }
    with open(OUTPUT_DIR / "result.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"\n  Total time: {(time.time()-t0)/60:.1f}분")


if __name__ == "__main__":
    main()
