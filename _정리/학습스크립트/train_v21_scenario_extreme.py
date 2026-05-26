"""
V21: 시나리오 단위 극단값 분류 + 전문 회귀
===========================================
핵심 발견:
  - 시나리오 단위 극단값 (y_max>=200) 분류 AUC = 0.9638
  - 극단값 시나리오: pack_station_count 적음, pack_util_max 높음, order_sum 많음
  - 이 정보를 피처로 추가하면 극단값 예측 크게 개선 가능

전략:
  1. 시나리오 단위 통계 피처 계산 (pack_util_max, order_sum, etc.)
  2. 시나리오 극단값 확률 피처 추가 (sc_extreme_prob)
  3. 이 피처로 일반 MAE 회귀 모델 학습
  4. 특히 극단값 확률 높은 케이스에서의 예측 개선

기대 효과:
  - AUC 0.96으로 극단값 시나리오 분리 가능
  - 극단값 케이스에서 bias 감소
  - 전체 MAE에서 극단값 기여 감소
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, json, time
from pathlib import Path
from sklearn.model_selection import GroupKFold, StratifiedKFold
import lightgbm as lgb

BASE       = Path("/Users/gimhuitae/공모전/스마트창고공모전DACON")
DATA_DIR   = BASE / "open (1)"
OUTPUT_DIR = BASE / "submission_output_v21_scenario_extreme"
OUTPUT_DIR.mkdir(exist_ok=True)
TMP_DIR    = BASE / ".val_tmp"
TMP_DIR.mkdir(exist_ok=True)

import sys
sys.path.insert(0, str(BASE))
src = open(BASE / "train_v15_extreme.py").read()
exec(src.split("def main()")[0], globals())


def add_scenario_extreme_features(df, train_sc_stats=None):
    """시나리오 단위 통계 및 극단값 확률 피처 추가"""
    if train_sc_stats is None:
        # 훈련 시나리오 통계 계산
        grp = df.groupby('scenario_id')
        sc_stats = grp.agg(
            sc_pack_util_max  = ('pack_utilization', 'max'),
            sc_pack_util_mean = ('pack_utilization', 'mean'),
            sc_order_sum      = ('order_inflow_15m', 'sum'),
            sc_order_max      = ('order_inflow_15m', 'max'),
            sc_congestion_max = ('congestion_score', 'max'),
            sc_battery_min    = ('battery_mean', 'min'),
            sc_fault_sum      = ('fault_count_15m', 'sum'),
            sc_charging_max   = ('robot_charging', 'max'),
        ).reset_index()
        return sc_stats

    # 기존 통계로 join
    df = df.merge(train_sc_stats, on='scenario_id', how='left')

    # 극단값 확률 관련 파생 피처
    if 'sc_pack_util_max' in df.columns:
        df['sc_pack_sat_max'] = (1.0 / (1.0 - df['sc_pack_util_max'].clip(0, 0.999))).clip(0, 500)

    if 'sc_order_sum' in df.columns and 'pack_station_count' in df.columns:
        df['sc_order_per_station_sum'] = df['sc_order_sum'] / df['pack_station_count'].clip(lower=1)
        df['sc_extreme_risk'] = df['sc_pack_sat_max'] * df['sc_order_per_station_sum'] / 1000 if 'sc_pack_sat_max' in df.columns else 0.0

    return df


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


def main():
    t0 = time.time()
    print("=" * 62)
    print("  V21: 시나리오 단위 극단값 분류 + MAE 회귀")
    print("  극단값 분류 AUC=0.96 활용 → 극단값 과소예측 개선")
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

    print("\n[2] 피처 생성 (V15 + V14 physics + 시나리오 극단값 피처)...")
    embed_df = build_layout_embedding(train_rest, layout_df)
    tr_df = make_features(train_rest,  layout_df, embed_df)
    st_df = make_features(train_stress, layout_df, embed_df)
    te_df = make_features(test_df,      layout_df, embed_df)

    # V14 물리 피처
    for df_ in [tr_df, st_df, te_df]:
        add_v14_physics(df_)

    # 시나리오 통계 계산 (train_rest 기반)
    print("  시나리오 단위 통계 계산...")
    sc_stats = add_scenario_extreme_features(train_rest)
    tr_df = add_scenario_extreme_features(tr_df, sc_stats)
    st_df = add_scenario_extreme_features(st_df, sc_stats)
    te_df = add_scenario_extreme_features(te_df, sc_stats)

    # 시나리오 단위 극단값 분류 모델 학습 (out-of-fold로 피처 생성)
    print("  시나리오 극단값 확률 피처 생성 (OOF)...")
    sc_y = train_rest.groupby('scenario_id')['avg_delay_minutes_next_30m'].max()
    sc_extreme = (sc_y >= 200).astype(int)
    sc_ids = sc_extreme.index.values
    sc_labels = sc_extreme.values

    cls_feat_cols = ['sc_pack_util_max', 'sc_pack_util_mean', 'sc_order_sum',
                     'sc_order_max', 'sc_congestion_max', 'sc_battery_min',
                     'sc_fault_sum', 'sc_charging_max', 'sc_pack_sat_max',
                     'sc_order_per_station_sum', 'sc_extreme_risk',
                     'pack_station_count', 'charger_count', 'robot_total', 'floor_area_sqm']
    cls_feat_cols = [c for c in cls_feat_cols if c in tr_df.columns]

    # 시나리오 단위 매트릭스 (unique scenario 기준)
    sc_df = tr_df.groupby('scenario_id')[cls_feat_cols].first().reset_index()
    sc_df = sc_df.merge(pd.DataFrame({'scenario_id': sc_ids, 'sc_is_extreme': sc_labels}), on='scenario_id', how='left')
    sc_df['sc_is_extreme'] = sc_df['sc_is_extreme'].fillna(0).astype(int)

    X_sc = sc_df[cls_feat_cols].fillna(0).values
    y_sc = sc_df['sc_is_extreme'].values

    # 5-fold OOF 분류
    cls_params = dict(
        objective="binary", metric="auc",
        num_leaves=63, learning_rate=0.05,
        feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=5,
        scale_pos_weight=(y_sc==0).sum() / max((y_sc==1).sum(), 1),
        n_estimators=500, random_state=42, n_jobs=-1,
    )

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    sc_oof_prob = np.zeros(len(X_sc))
    aucs = []
    from sklearn.metrics import roc_auc_score

    for tr_idx, va_idx in skf.split(X_sc, y_sc):
        m = lgb.LGBMClassifier(**cls_params)
        m.fit(X_sc[tr_idx], y_sc[tr_idx])
        p = m.predict_proba(X_sc[va_idx])[:, 1]
        sc_oof_prob[va_idx] = p
        aucs.append(roc_auc_score(y_sc[va_idx], p))

    print(f"  시나리오 극단값 분류 AUC: {np.mean(aucs):.4f}")

    # 시나리오 극단값 확률을 행 단위 피처로 추가
    sc_prob_map = dict(zip(sc_df['scenario_id'].values, sc_oof_prob))

    # full model 학습 (test 예측용)
    m_cls_full = lgb.LGBMClassifier(**cls_params)
    m_cls_full.fit(X_sc, y_sc)
    sc_full_prob = m_cls_full.predict_proba(X_sc)[:, 1]
    sc_prob_map_full = dict(zip(sc_df['scenario_id'].values, sc_full_prob))

    # test 시나리오 극단값 확률
    te_sc_df = te_df.groupby('scenario_id')[cls_feat_cols].first().reset_index()
    X_te_sc = te_sc_df[cls_feat_cols].fillna(0).values
    te_sc_prob = m_cls_full.predict_proba(X_te_sc)[:, 1]
    te_prob_map = dict(zip(te_sc_df['scenario_id'].values, te_sc_prob))

    print(f"  Test 극단값 확률: mean={np.mean(te_sc_prob):.4f}, max={np.max(te_sc_prob):.4f}")

    # 피처로 추가
    tr_df['sc_extreme_prob_oof'] = tr_df['scenario_id'].map(sc_prob_map).fillna(0)
    st_df['sc_extreme_prob_oof'] = st_df['scenario_id'].map(sc_prob_map_full).fillna(0)
    te_df['sc_extreme_prob']     = te_df['scenario_id'].map(te_prob_map).fillna(0)

    # V14 피처 등으로 피처 목록 갱신
    excl = {"ID","scenario_id","layout_id","avg_delay_minutes_next_30m",
            "layout_type","__n__",
            "layout_target_mean","layout_target_std","layout_target_median",
            "layout_target_q90","layout_target_q99","layout_target_max"}
    # test에서도 이 피처 사용
    tr_df['sc_extreme_prob'] = tr_df['sc_extreme_prob_oof']
    feat_cols = [c for c in tr_df.columns
                 if c not in excl and c != 'sc_extreme_prob_oof'
                 and not pd.api.types.is_object_dtype(tr_df[c])]

    for col in feat_cols:
        for df_ in [st_df, te_df]:
            if col not in df_.columns: df_[col] = 0.0
    for col in feat_cols:
        med = tr_df[col].median()
        for df_ in [tr_df, st_df, te_df]:
            df_[col] = df_[col].fillna(med)

    X_rest   = tr_df[feat_cols].values.astype(np.float32)
    y_raw    = tr_df["avg_delay_minutes_next_30m"].values.astype(np.float32)
    y_log    = np.log1p(y_raw)
    X_stress = st_df[feat_cols].values.astype(np.float32)
    y_stress = train_stress["avg_delay_minutes_next_30m"].values.astype(np.float32)
    X_te     = te_df[feat_cols].values.astype(np.float32)
    groups   = tr_df["scenario_id"].values
    print(f"  Features: {len(feat_cols)}")

    # Sample weights (극단값 강화)
    w = np.ones(len(y_raw), dtype=np.float32)
    w[y_raw >= 200] = 50.0
    w[y_raw >= 100] = 20.0
    w[(y_raw >= 60) & (y_raw < 100)] = 8.0
    w[(y_raw >= 30) & (y_raw < 60)]  = 3.0

    # sc_extreme_prob 높은 케이스에 추가 가중치
    sc_extreme_high = tr_df['sc_extreme_prob_oof'].values > 0.5
    w[sc_extreme_high] *= 2.0

    lgb_log_params = dict(
        objective="regression_l1", metric="mae",
        num_leaves=255, learning_rate=0.04,
        feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=5,
        n_estimators=3000, random_state=42, n_jobs=-1,
    )
    lgb_raw_params = {**lgb_log_params, "n_estimators": 2000}

    print("\n[3] 5-fold CV (log + raw track)...")
    kf = GroupKFold(n_splits=5)
    fold_maes = []; oof_blend = np.zeros(len(X_rest))
    te_log_sum = np.zeros(len(X_te)); te_raw_sum = np.zeros(len(X_te))

    for fold, (tr_idx, va_idx) in enumerate(kf.split(X_rest, y_raw, groups)):
        print(f"\n  Fold {fold+1}/5...")
        Xtr, ytr_r, ytr_l, wtr = X_rest[tr_idx], y_raw[tr_idx], y_log[tr_idx], w[tr_idx]
        Xva, yva_r, yva_l       = X_rest[va_idx], y_raw[va_idx], y_log[va_idx]

        m_log = lgb.LGBMRegressor(**lgb_log_params)
        m_log.fit(Xtr, ytr_l, sample_weight=wtr,
                  eval_set=[(Xva, yva_l)],
                  callbacks=[lgb.log_evaluation(500), lgb.early_stopping(100, verbose=False)])
        p_log = np.expm1(m_log.predict(Xva).clip(0))

        m_raw = lgb.LGBMRegressor(**lgb_raw_params)
        m_raw.fit(Xtr, ytr_r, sample_weight=wtr,
                  eval_set=[(Xva, yva_r)],
                  callbacks=[lgb.log_evaluation(500), lgb.early_stopping(100, verbose=False)])
        p_raw = m_raw.predict(Xva).clip(0)

        blend = 0.85 * p_log + 0.15 * p_raw
        mae = np.mean(np.abs(yva_r - blend))
        fold_maes.append(mae)
        oof_blend[va_idx] = blend
        print(f"  Fold {fold+1}: log={np.mean(np.abs(yva_r - p_log)):.4f} raw={np.mean(np.abs(yva_r - p_raw)):.4f} blend={mae:.4f}")

        # 극단값 분석
        for lo, hi in [(60, 100), (100, 200), (200, 1000)]:
            m = (yva_r >= lo) & (yva_r < hi)
            if m.sum() > 0:
                print(f"    [{lo:3d}-{hi:4d}] N={m.sum():4d} bias={np.mean(blend[m]-yva_r[m]):+7.1f}")

        te_log_sum += np.expm1(m_log.predict(X_te).clip(0))
        te_raw_sum += m_raw.predict(X_te).clip(0)

    cv_mae = np.mean(fold_maes)
    print(f"\n  CV blend MAE: {cv_mae:.4f}")

    # OOF 저장
    oof_df = pd.DataFrame({
        'scenario_id': tr_df['scenario_id'].values,
        'scenario_step': tr_df['__n__'].values,
        'y_true_raw': y_raw,
        'pred_raw': oof_blend,
    })
    oof_df.to_csv(TMP_DIR / "oof_V21.csv", index=False)

    print("\n[4] Final model + stress holdout...")
    m_log_f = lgb.LGBMRegressor(**{**lgb_log_params, 'n_estimators': 2500})
    m_log_f.fit(X_rest, y_log, sample_weight=w)
    m_raw_f = lgb.LGBMRegressor(**{**lgb_raw_params, 'n_estimators': 1500})
    m_raw_f.fit(X_rest, y_raw, sample_weight=w)

    def blend_pred(X):
        return (0.85 * np.expm1(m_log_f.predict(X).clip(0)) +
                0.15 * m_raw_f.predict(X).clip(0))

    st_pred = blend_pred(X_stress)
    stress_mae = np.mean(np.abs(y_stress - st_pred))
    print(f"  Stress holdout MAE: {stress_mae:.4f}")

    te_cv  = 0.85*(te_log_sum/5) + 0.15*(te_raw_sum/5)
    te_fin = blend_pred(X_te)
    te_pred = 0.5*te_cv + 0.5*te_fin

    sub = sample.copy()
    sub['avg_delay_minutes_next_30m'] = te_pred.clip(0)
    sub_path = OUTPUT_DIR / f"submission_v21_cv{cv_mae:.4f}_stress{stress_mae:.4f}.csv"
    sub.to_csv(sub_path, index=False)
    print(f"  Test: mean={te_pred.mean():.2f}, max={te_pred.max():.2f}, p99={np.quantile(te_pred, 0.99):.2f}")
    print(f"  Saved: {sub_path}")

    result = {"cv_mae": cv_mae, "stress_mae": stress_mae, "features": len(feat_cols)}
    with open(OUTPUT_DIR / "result.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"\n  Total: {(time.time()-t0)/60:.1f}분")


if __name__ == "__main__":
    main()
