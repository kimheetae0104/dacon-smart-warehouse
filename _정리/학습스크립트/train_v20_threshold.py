"""
V20: 극단값 이분법 + 경계 분류 모델
=======================================
MAE 8.0 목표를 위한 공격적 접근:

핵심 관찰:
  - 전체 MAE ≈ 18.5 (OOF 기준)
  - Q99 bias ≈ -178 (극단값 심각 과소예측)
  - y > 60분 케이스: 전체의 ~10%, MAE의 ~40% 기여

접근법:
  1. 분류 모델: P(y > 60분) 예측
  2. 회귀 모델 A: y <= 60분 케이스 전문 (MAE 최적화)
  3. 회귀 모델 B: y > 60분 케이스 전문 (log MAE 최적화)
  4. 최종: P_low * pred_A + P_high * pred_B

기대 효과:
  - 극단값 케이스를 미리 식별 → 과소예측 방지
  - 분리 학습으로 각 구간 최적화
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, json, time
from pathlib import Path
from sklearn.model_selection import GroupKFold
import lightgbm as lgb

BASE       = Path("/Users/gimhuitae/공모전/스마트창고공모전DACON")
DATA_DIR   = BASE / "open (1)"
OUTPUT_DIR = BASE / "submission_output_v20_threshold"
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
    return df


THRESH = 60.0   # 극단값 경계 (분)
THRESH2 = 30.0  # 중간 구간

def main():
    t0 = time.time()
    print("=" * 62)
    print(f"  V20: 극단값 이분법 (threshold={THRESH}분)")
    print(f"  분류(is_high) + 전문 회귀 A(low) + B(high)")
    print("=" * 62)

    print("\n[1] 데이터 로드...")
    train_df  = pd.read_csv(DATA_DIR / "train.csv")
    test_df   = pd.read_csv(DATA_DIR / "test.csv")
    layout_df = pd.read_csv(DATA_DIR / "layout_info.csv")
    sample    = pd.read_csv(DATA_DIR / "sample_submission.csv")

    stress_ids = pd.read_csv(BASE / "stress_scenario_ids.csv")['scenario_id'].values
    stress_set = set(stress_ids)
    stress_mask  = train_df['scenario_id'].isin(stress_set).values
    train_rest   = train_df[~stress_mask].reset_index(drop=True)
    train_stress = train_df[stress_mask].reset_index(drop=True)
    print(f"  train_rest: {len(train_rest):,}  stress: {len(train_stress):,}")

    print("\n[2] 피처 생성...")
    embed_df = build_layout_embedding(train_rest, layout_df)
    tr_df = make_features(train_rest,  layout_df, embed_df)
    st_df = make_features(train_stress, layout_df, embed_df)
    te_df = make_features(test_df,      layout_df, embed_df)

    for df_ in [tr_df, st_df, te_df]:
        add_v14_physics(df_)

    excl = {"ID","scenario_id","layout_id","avg_delay_minutes_next_30m",
            "layout_type","__n__",
            "layout_target_mean","layout_target_std","layout_target_median",
            "layout_target_q90","layout_target_q99","layout_target_max"}
    feat_cols = [c for c in tr_df.columns
                 if c not in excl and not pd.api.types.is_object_dtype(tr_df[c])]
    for col in feat_cols:
        for df_ in [st_df, te_df]:
            if col not in df_.columns: df_[col] = 0.0
    for col in feat_cols:
        med = tr_df[col].median()
        for df_ in [tr_df, st_df, te_df]:
            df_[col] = df_[col].fillna(med)

    X_rest   = tr_df[feat_cols].values.astype(np.float32)
    y_raw    = tr_df["avg_delay_minutes_next_30m"].values.astype(np.float32)
    y_cls    = (y_raw >= THRESH).astype(np.float32)   # 분류 레이블
    y_log    = np.log1p(y_raw)
    X_stress = st_df[feat_cols].values.astype(np.float32)
    y_stress = train_stress["avg_delay_minutes_next_30m"].values.astype(np.float32)
    X_te     = te_df[feat_cols].values.astype(np.float32)
    groups   = tr_df["scenario_id"].values
    print(f"  Features: {len(feat_cols)}")
    print(f"  y>={THRESH}: {y_cls.mean()*100:.1f}% ({y_cls.sum():.0f}/{len(y_cls)})")

    # 분류 LGB
    cls_params = dict(
        objective="binary", metric="auc",
        num_leaves=127, learning_rate=0.05,
        feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=5,
        n_estimators=2000, random_state=42, n_jobs=-1,
    )
    # 회귀 (전체, log scale)
    reg_params = dict(
        objective="regression_l1", metric="mae",
        num_leaves=255, learning_rate=0.04,
        feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=5,
        n_estimators=3000, random_state=42, n_jobs=-1,
    )
    # 고지연 전문 (MSE + 극단값 weight)
    high_params = dict(
        objective="regression_l2", metric="rmse",
        num_leaves=127, learning_rate=0.05,
        feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=5,
        n_estimators=2000, random_state=42, n_jobs=-1,
    )

    print("\n[3] 5-fold CV (분류 + 2개 회귀)...")
    kf = GroupKFold(n_splits=5)
    fold_maes = []; oof_blend = np.zeros(len(X_rest))
    te_pred_sum = np.zeros(len(X_te))

    for fold, (tr_idx, va_idx) in enumerate(kf.split(X_rest, y_raw, groups)):
        print(f"\n  Fold {fold+1}/5...")
        Xtr, ytr_r, ytr_l, ytr_c = X_rest[tr_idx], y_raw[tr_idx], y_log[tr_idx], y_cls[tr_idx]
        Xva, yva_r,          yva_c = X_rest[va_idx], y_raw[va_idx], y_cls[va_idx]

        # 고지연 케이스만 추출
        high_tr_mask = ytr_c > 0
        low_tr_mask  = ~high_tr_mask

        # 모델 A: 분류 (is_high)
        m_cls = lgb.LGBMClassifier(**cls_params)
        m_cls.fit(Xtr, ytr_c, eval_set=[(Xva, yva_c)],
                  callbacks=[lgb.log_evaluation(500), lgb.early_stopping(100, verbose=False)])
        p_high = m_cls.predict_proba(Xva)[:, 1]  # P(y >= THRESH)

        # 모델 B: 일반 회귀 (log scale, 전체)
        m_reg = lgb.LGBMRegressor(**reg_params)
        m_reg.fit(Xtr, ytr_l, eval_set=[(Xva, np.log1p(yva_r))],
                  callbacks=[lgb.log_evaluation(500), lgb.early_stopping(100, verbose=False)])
        p_reg = np.expm1(m_reg.predict(Xva).clip(0))

        # 모델 C: 고지연 전문 (y > THRESH 케이스만, log scale)
        if high_tr_mask.sum() > 100:
            Xtr_h = Xtr[high_tr_mask]
            ytr_h = np.log1p(ytr_r[high_tr_mask])
            # High 구간에서 더 극단값 케이스에 가중치
            w_h = np.ones(len(ytr_h))
            w_h[ytr_r[high_tr_mask] >= 200] = 10.0
            w_h[ytr_r[high_tr_mask] >= 100] = 5.0

            m_high = lgb.LGBMRegressor(**high_params)
            m_high.fit(Xtr_h, ytr_h, sample_weight=w_h,
                       eval_set=[(Xva, np.log1p(yva_r))],
                       callbacks=[lgb.log_evaluation(500), lgb.early_stopping(100, verbose=False)])
            p_high_reg = np.expm1(m_high.predict(Xva).clip(0))
        else:
            p_high_reg = p_reg * 3  # 고지연 케이스가 없으면 3배 스케일

        # 최종 blend: P_high가 높으면 p_high_reg를 더 많이 사용
        # blend = (1 - P_high) * p_reg + P_high * p_high_reg
        # = p_reg + P_high * (p_high_reg - p_reg)
        p_blend = p_reg + p_high * (p_high_reg - p_reg)
        p_blend = p_blend.clip(0)

        mae = np.mean(np.abs(yva_r - p_blend))
        fold_maes.append(mae)
        oof_blend[va_idx] = p_blend

        reg_mae  = np.mean(np.abs(yva_r - p_reg))
        high_mae = np.mean(np.abs(yva_r[yva_c > 0] - p_blend[yva_c > 0])) if yva_c.sum() > 0 else 0
        print(f"  Fold {fold+1}: reg={reg_mae:.4f} blend={mae:.4f} high_mae={high_mae:.4f}")
        print(f"    P(high) mean={p_high.mean():.3f}, high pred max={p_high_reg.max():.2f}")

        # Test 예측
        te_p_high = m_cls.predict_proba(X_te)[:, 1]
        te_p_reg  = np.expm1(m_reg.predict(X_te).clip(0))
        te_p_high_reg = np.expm1(m_high.predict(X_te).clip(0)) if high_tr_mask.sum() > 100 else te_p_reg * 3
        te_blend = te_p_reg + te_p_high * (te_p_high_reg - te_p_reg)
        te_pred_sum += te_blend.clip(0)

    cv_mae = np.mean(fold_maes)
    print(f"\n  CV MAE: {cv_mae:.4f} (folds: {[f'{m:.4f}' for m in fold_maes]})")

    # OOF 저장
    oof_df = pd.DataFrame({
        'scenario_id': tr_df['scenario_id'].values,
        'scenario_step': tr_df['__n__'].values,
        'y_true_raw': y_raw,
        'pred_raw': oof_blend,
    })
    oof_df.to_csv(TMP_DIR / "oof_V20.csv", index=False)

    # Test 예측
    te_pred = (te_pred_sum / 5).clip(0)
    sub = sample.copy()
    sub['avg_delay_minutes_next_30m'] = te_pred
    sub_path = OUTPUT_DIR / f"submission_v20_cv{cv_mae:.4f}.csv"
    sub.to_csv(sub_path, index=False)
    print(f"\n  pred: mean={te_pred.mean():.2f}, max={te_pred.max():.2f}, p99={np.quantile(te_pred, 0.99):.2f}")
    print(f"  Saved: {sub_path}")
    print(f"  Total: {(time.time()-t0)/60:.1f}분")


if __name__ == "__main__":
    main()
