"""
V22: V14 구조 유지 + V15 피처 + 시나리오 극단값 확률 + Covariate Shift
=========================================================================
V14 보고서 교훈:
  - CB+LGB+XGB cat-centered, log0.85+raw0.15, alpha=0.15 유지
  - stress holdout 개선 = LB 개선 (ratio ≈ 0.9547)
  - pack_saturation이 다음 핵심 (V15 이미 추가)

V22 추가:
  1. V15 피처 (pack_saturation, future saturation, battery_pack_stress)
  2. 시나리오 극단값 확률 피처 (AUC=0.9638로 검증)
  3. Covariate Shift 가중치 (test-like 샘플 upweight)
  4. ALL 훈련 데이터 (stress 포함, GroupKFold)
  5. 극단값 sample weight (y>=200: 50x)

목표: stress MAE <= 8.38 → LB <= 8.0
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, json, time
from pathlib import Path
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.metrics import roc_auc_score
import lightgbm as lgb
import xgboost as xgb
import catboost as cb

BASE       = Path("/Users/gimhuitae/공모전/스마트창고공모전DACON")
DATA_DIR   = BASE / "open (1)"
OUTPUT_DIR = BASE / "submission_output_v22_v14plus"
OUTPUT_DIR.mkdir(exist_ok=True)
TMP_DIR    = BASE / ".val_tmp"
TMP_DIR.mkdir(exist_ok=True)
VAL_SCRIPT = Path("/Users/gimhuitae/Downloads/local_validation_metrics.py")

import sys
sys.path.insert(0, str(BASE))
src = open(BASE / "train_v15_extreme.py").read()
exec(src.split("def main()")[0], globals())


def add_v14_physics(df):
    grp = df.groupby("scenario_id")
    if "battery_mean" in df.columns:
        df["battery_below_44"] = (44 - df["battery_mean"]).clip(lower=0)
    if "charger_count" in df.columns:
        df["charger_util"]       = df["robot_charging"] / df["charger_count"].clip(lower=1)
        df["charge_queue_ratio"] = df["charge_queue_length"] / df["charger_count"].clip(lower=1)
    if all(c in df.columns for c in ["battery_below_44", "charge_queue_ratio"]):
        df["robot_crisis"] = df["battery_below_44"] * df["charge_queue_ratio"]
    if all(c in df.columns for c in ["robot_active", "congestion_score"]):
        df["eff_cap"] = df["robot_active"] * (1 - df["congestion_score"].clip(0,100)/100)
    if all(c in df.columns for c in ["order_inflow_15m", "eff_cap"]):
        df["queue_est"] = (grp["order_inflow_15m"].cumsum()
                          - grp["eff_cap"].cumsum()).clip(lower=0)
    if "robot_active" in df.columns and "robot_total" in df.columns:
        df["robot_available_ratio"] = (df["robot_total"] - df["robot_active"]
                                       ) / df["robot_total"].clip(lower=1)
    for col in ["charger_util", "charge_queue_ratio", "robot_crisis"]:
        if col not in df.columns: continue
        lv = grp[col].shift(1).fillna(0)
        df[f"{col}__lag2"]     = grp[col].shift(2).fillna(0)
        df[f"{col}__rollmax3"] = lv.transform(lambda x: x.rolling(3, min_periods=1).max())
        df[f"{col}__expmean"]  = lv.transform(lambda x: x.ewm(alpha=0.3, adjust=False).mean())
    return df


def add_scenario_extreme_prob(tr_df, te_df, train_df_raw):
    """시나리오 단위 극단값 확률 (AUC=0.9638) → 피처로 추가"""
    feat_cols_sc = ['sc_pack_util_max', 'sc_pack_util_mean', 'sc_order_sum',
                    'sc_order_max', 'sc_congestion_max', 'sc_battery_min',
                    'sc_fault_sum', 'sc_charging_max']

    # 시나리오 통계 계산
    grp = train_df_raw.groupby('scenario_id')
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

    # 파생 피처
    sc_stats['sc_pack_sat_max'] = (1.0 / (1.0 - sc_stats['sc_pack_util_max'].clip(0, 0.999))).clip(0, 500)

    feat_cols_sc = [c for c in feat_cols_sc + ['sc_pack_sat_max'] if c in sc_stats.columns]

    sc_y    = grp['avg_delay_minutes_next_30m'].max()
    sc_lab  = (sc_y >= 200).astype(int)
    sc_df   = sc_stats.copy()
    sc_df['is_extreme'] = sc_df['scenario_id'].map(sc_lab).fillna(0).astype(int)
    X_sc = sc_df[feat_cols_sc].fillna(0).values
    y_sc = sc_df['is_extreme'].values

    cls_p = dict(objective="binary", metric="auc", num_leaves=63,
                 learning_rate=0.05, feature_fraction=0.7,
                 bagging_fraction=0.8, bagging_freq=5,
                 scale_pos_weight=(y_sc==0).sum()/max((y_sc==1).sum(),1),
                 n_estimators=500, random_state=42, n_jobs=-1)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    sc_oof = np.zeros(len(X_sc))
    aucs = []
    for ti, vi in skf.split(X_sc, y_sc):
        m = lgb.LGBMClassifier(**cls_p)
        m.fit(X_sc[ti], y_sc[ti])
        p = m.predict_proba(X_sc[vi])[:,1]
        sc_oof[vi] = p
        if y_sc[vi].sum() > 0:
            aucs.append(roc_auc_score(y_sc[vi], p))

    print(f"  시나리오 극단값 분류 AUC: {np.mean(aucs):.4f}")

    m_full = lgb.LGBMClassifier(**cls_p)
    m_full.fit(X_sc, y_sc)

    sc_id2oof  = dict(zip(sc_df['scenario_id'], sc_oof))
    sc_id2full = dict(zip(sc_df['scenario_id'], m_full.predict_proba(X_sc)[:,1]))

    # test 시나리오 극단값 확률
    te_raw = pd.read_csv(DATA_DIR / "test.csv")
    te_sc_grp = te_raw.groupby('scenario_id')
    te_sc = te_sc_grp.agg(
        sc_pack_util_max  = ('pack_utilization', 'max'),
        sc_pack_util_mean = ('pack_utilization', 'mean'),
        sc_order_sum      = ('order_inflow_15m', 'sum'),
        sc_order_max      = ('order_inflow_15m', 'max'),
        sc_congestion_max = ('congestion_score', 'max'),
        sc_battery_min    = ('battery_mean', 'min'),
        sc_fault_sum      = ('fault_count_15m', 'sum'),
        sc_charging_max   = ('robot_charging', 'max'),
    ).reset_index()
    te_sc['sc_pack_sat_max'] = (1.0/(1.0 - te_sc['sc_pack_util_max'].clip(0,0.999))).clip(0,500)
    feat_cols_te = [c for c in feat_cols_sc if c in te_sc.columns]
    te_sc_prob = m_full.predict_proba(te_sc[feat_cols_te].fillna(0).values)[:,1]
    te_id2prob = dict(zip(te_sc['scenario_id'], te_sc_prob))
    print(f"  Test 극단값 확률: mean={np.mean(te_sc_prob):.4f} max={np.max(te_sc_prob):.4f}")

    tr_df['sc_extreme_prob'] = tr_df['scenario_id'].map(sc_id2oof).fillna(0)
    te_df['sc_extreme_prob'] = te_df['scenario_id'].map(te_id2prob).fillna(0)
    return tr_df, te_df


def compute_covariate_shift(X_train, X_test):
    """train vs test 도메인 분류 → 중요도 가중치"""
    X_dom = np.vstack([X_train, X_test])
    y_dom = np.concatenate([np.zeros(len(X_train)), np.ones(len(X_test))])
    clf_p = dict(objective="binary", metric="auc", n_estimators=300,
                 learning_rate=0.05, num_leaves=63, feature_fraction=0.7,
                 bagging_fraction=0.7, bagging_freq=1, verbose=-1, n_jobs=4)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    prob_tr = np.zeros(len(X_train))
    for ti, vi in skf.split(X_dom, y_dom):
        ds = lgb.Dataset(X_dom[ti], y_dom[ti])
        va = lgb.Dataset(X_dom[vi], y_dom[vi], reference=ds)
        m  = lgb.train(clf_p, ds, valid_sets=[va],
                       callbacks=[lgb.early_stopping(30, verbose=False),
                                  lgb.log_evaluation(200)])
        mask = vi < len(X_train)
        if mask.sum() > 0:
            prob_tr[vi[mask]] = m.predict(X_dom[vi[mask]])
    prob_tr = np.clip(prob_tr, 0.01, 0.99)
    iw = prob_tr / (1 - prob_tr)
    iw = np.clip(iw, 0.1, 10.0)
    print(f"  IW: mean={iw.mean():.3f} std={iw.std():.3f} "
          f"p10={np.percentile(iw,10):.3f} p90={np.percentile(iw,90):.3f}")
    return iw


def main():
    t0 = time.time()
    print("=" * 66)
    print("  V22: V14 구조 + V15 피처 + 시나리오 극단값 확률 + Cov.Shift")
    print("  CB+LGB+XGB cat-centered | log 0.85 + raw 0.15 | ALL 데이터")
    print("=" * 66)

    print("\n[1] 데이터 로드...")
    train_df  = pd.read_csv(DATA_DIR / "train.csv")
    test_df   = pd.read_csv(DATA_DIR / "test.csv")
    layout_df = pd.read_csv(DATA_DIR / "layout_info.csv")
    sample    = pd.read_csv(DATA_DIR / "sample_submission.csv")
    stress_ids = set(pd.read_csv(BASE / "stress_scenario_ids.csv")['scenario_id'].values)
    print(f"  Train: {len(train_df):,}행 | Test: {len(test_df):,}행")
    print(f"  Stress: {len(stress_ids)}개 시나리오 (GroupKFold로 포함)")

    print("\n[2] 피처 생성 (V15 + V14 물리 피처)...")
    embed_df = build_layout_embedding(train_df, layout_df)
    tr_df = make_features(train_df, layout_df, embed_df)
    te_df = make_features(test_df,  layout_df, embed_df)
    add_v14_physics(tr_df)
    add_v14_physics(te_df)

    print("\n[3] 시나리오 극단값 확률 피처 추가...")
    tr_df, te_df = add_scenario_extreme_prob(tr_df, te_df, train_df)

    excl = {"ID","scenario_id","layout_id","avg_delay_minutes_next_30m",
            "layout_type","__n__",
            "layout_target_mean","layout_target_std","layout_target_median",
            "layout_target_q90","layout_target_q99","layout_target_max"}
    feat_cols = [c for c in tr_df.columns
                 if c not in excl and not pd.api.types.is_object_dtype(tr_df[c])]
    for col in feat_cols:
        if col not in te_df.columns: te_df[col] = 0.0
    for col in feat_cols:
        med = tr_df[col].median()
        tr_df[col] = tr_df[col].fillna(med)
        te_df[col] = te_df[col].fillna(med)

    X_all = tr_df[feat_cols].values.astype(np.float32)
    y_all = tr_df["avg_delay_minutes_next_30m"].values.astype(np.float32)
    y_log = np.log1p(y_all)
    X_te  = te_df[feat_cols].values.astype(np.float32)
    groups = tr_df["scenario_id"].values
    is_stress = tr_df["scenario_id"].isin(stress_ids).values
    print(f"  Features: {len(feat_cols)} | Train: {len(X_all):,} | Stress rows: {is_stress.sum():,}")

    print("\n[4] Covariate Shift 가중치 계산...")
    iw = compute_covariate_shift(X_all, X_te)
    np.save(OUTPUT_DIR / "importance_weights.npy", iw)

    # 최종 sample weight = cov_shift × extreme_weight
    w_ext = np.ones(len(y_all), dtype=np.float32)
    w_ext[y_all >= 200] = 50.0
    w_ext[y_all >= 100] = 20.0
    w_ext[(y_all >= 60) & (y_all < 100)] = 8.0
    w_ext[(y_all >= 30) & (y_all < 60)]  = 3.0
    sc_ep = tr_df['sc_extreme_prob'].values
    w_ext[sc_ep > 0.5] *= 2.0  # 극단값 확률 높은 시나리오 2배 추가
    w_combined = (iw * w_ext).astype(np.float32)

    # 모델 파라미터
    lgb_p = dict(objective="regression_l1", metric="mae",
                 num_leaves=255, learning_rate=0.04,
                 feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
                 lambda_l1=0.1, lambda_l2=0.1, verbose=-1, n_jobs=4)
    xgb_p = dict(objective="reg:absoluteerror", eval_metric="mae",
                 n_estimators=2000, learning_rate=0.04, max_depth=7,
                 subsample=0.8, colsample_bytree=0.8,
                 min_child_weight=5, reg_lambda=1.0, reg_alpha=0.1,
                 tree_method="hist", n_jobs=4, verbosity=0)
    cb_p = dict(loss_function="MAE", iterations=2000, learning_rate=0.04,
                depth=8, l2_leaf_reg=3, subsample=0.8, colsample_bylevel=0.8,
                random_seed=42, verbose=0, thread_count=4,
                early_stopping_rounds=150)

    print("\n[5] 5-fold GroupKFold CV (ALL 데이터, stress 포함)...")
    kf = GroupKFold(n_splits=5)
    oof = {k: np.zeros(len(X_all))
           for k in ['log_cb','log_lgb','log_xgb','raw_lgb']}
    fold_maes = []
    te_sums = {k: np.zeros(len(X_te)) for k in oof}

    for fold, (tr_idx, va_idx) in enumerate(kf.split(X_all, y_all, groups)):
        tf = time.time()
        print(f"\n  === Fold {fold+1}/5 ===")
        Xtr, Xva   = X_all[tr_idx], X_all[va_idx]
        ytr_r, yva_r = y_all[tr_idx], y_all[va_idx]
        ytr_l, yva_l = y_log[tr_idx], np.log1p(yva_r)
        sw = w_combined[tr_idx]
        is_stress_va = is_stress[va_idx]
        print(f"  Stress in val: {is_stress_va.sum():,}행")

        # CatBoost log
        m = cb.CatBoostRegressor(**cb_p)
        m.fit(Xtr, ytr_l, sample_weight=sw, eval_set=(Xva, yva_l), use_best_model=True)
        oof['log_cb'][va_idx] = np.expm1(m.predict(Xva)).clip(0)
        te_sums['log_cb'] += np.expm1(m.predict(X_te)).clip(0)
        print(f"  CB_log: MAE={np.abs(yva_r - oof['log_cb'][va_idx]).mean():.4f}")

        # LGB log
        ds = lgb.Dataset(Xtr, ytr_l, weight=sw)
        va_ds = lgb.Dataset(Xva, yva_l, reference=ds)
        m = lgb.train({**lgb_p, 'n_estimators': 3000}, ds, valid_sets=[va_ds],
                      callbacks=[lgb.early_stopping(150, verbose=False), lgb.log_evaluation(500)])
        oof['log_lgb'][va_idx] = np.expm1(m.predict(Xva)).clip(0)
        te_sums['log_lgb'] += np.expm1(m.predict(X_te)).clip(0)
        print(f"  LGB_log: MAE={np.abs(yva_r - oof['log_lgb'][va_idx]).mean():.4f}")

        # XGB log
        m = xgb.XGBRegressor(**xgb_p)
        m.fit(Xtr, ytr_l, sample_weight=sw, eval_set=[(Xva, yva_l)], verbose=False)
        oof['log_xgb'][va_idx] = np.expm1(m.predict(Xva)).clip(0)
        te_sums['log_xgb'] += np.expm1(m.predict(X_te)).clip(0)
        print(f"  XGB_log: MAE={np.abs(yva_r - oof['log_xgb'][va_idx]).mean():.4f}")

        # LGB raw (보조)
        ds_r = lgb.Dataset(Xtr, ytr_r, weight=sw)
        va_r = lgb.Dataset(Xva, yva_r, reference=ds_r)
        m = lgb.train({**lgb_p, 'n_estimators': 2000}, ds_r, valid_sets=[va_r],
                      callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(500)])
        oof['raw_lgb'][va_idx] = m.predict(Xva).clip(0)
        te_sums['raw_lgb'] += m.predict(X_te).clip(0)
        print(f"  LGB_raw: MAE={np.abs(yva_r - oof['raw_lgb'][va_idx]).mean():.4f}")

        # cat-centered log blend (V14 방식)
        log_f = (0.5 * oof['log_cb'][va_idx]
                 + 0.3 * oof['log_lgb'][va_idx]
                 + 0.2 * oof['log_xgb'][va_idx])
        # alpha=0.15 (V14 최적)
        blend = 0.85 * log_f + 0.15 * oof['raw_lgb'][va_idx]
        mae_f   = np.abs(yva_r - blend).mean()
        s_mae   = np.abs(yva_r[is_stress_va] - blend[is_stress_va]).mean() if is_stress_va.sum() > 0 else float('nan')
        fold_maes.append(mae_f)
        print(f"  Fold {fold+1}: blend={mae_f:.4f}  stress_oof={s_mae:.4f}  [{time.time()-tf:.0f}s]")

        for lo, hi in [(0,5),(5,15),(15,30),(30,60),(60,100),(100,200),(200,1000)]:
            msk = (yva_r >= lo) & (yva_r < hi)
            if msk.sum() > 0:
                print(f"    [{lo:3d}-{hi:4d}] N={msk.sum():5d} "
                      f"bias={np.mean(blend[msk]-yva_r[msk]):+7.1f} "
                      f"MAE={np.abs(yva_r[msk]-blend[msk]).mean():7.2f} "
                      f"max_pred={blend[msk].max():.1f}")

    cv_mae = np.mean(fold_maes)
    print(f"\n  CV blend MAE: {cv_mae:.4f} (folds: {[f'{m:.4f}' for m in fold_maes]})")

    # OOF 블렌드
    log_oof = (0.5*oof['log_cb'] + 0.3*oof['log_lgb'] + 0.2*oof['log_xgb'])
    oof_blend = 0.85*log_oof + 0.15*oof['raw_lgb']
    stress_oof_mae = np.abs(y_all[is_stress] - oof_blend[is_stress]).mean()
    print(f"  OOF stress MAE: {stress_oof_mae:.4f}  (V14 기준: 10.6259)")
    print(f"  예상 LB: {stress_oof_mae * 0.9547:.4f}  (목표: 8.0)")

    # OOF 저장
    oof_df = pd.DataFrame({
        'scenario_id':   tr_df['scenario_id'].values,
        'scenario_step': tr_df['__n__'].values,
        'y_true_raw':    y_all,
        'pred_raw':      oof_blend,
    })
    oof_df.to_csv(TMP_DIR / "oof_V22.csv", index=False)

    # Test 예측
    log_te = (0.5*(te_sums['log_cb']/5)
              + 0.3*(te_sums['log_lgb']/5)
              + 0.2*(te_sums['log_xgb']/5))
    te_pred = (0.85 * log_te + 0.15 * (te_sums['raw_lgb']/5)).clip(0)

    sub = sample.copy()
    sub['avg_delay_minutes_next_30m'] = te_pred
    sub_path = OUTPUT_DIR / f"submission_v22_cv{cv_mae:.4f}_stress{stress_oof_mae:.4f}.csv"
    sub.to_csv(sub_path, index=False)

    print(f"\n  Test: mean={te_pred.mean():.2f} max={te_pred.max():.2f} "
          f"p95={np.quantile(te_pred,0.95):.2f} p99={np.quantile(te_pred,0.99):.2f}")
    print(f"  Saved: {sub_path}")

    # local_validation_metrics.py 평가
    if VAL_SCRIPT.exists():
        import subprocess, tempfile
        oof_path = str(TMP_DIR / "oof_V22.csv")
        cmd = ['python3', str(VAL_SCRIPT), '--preds', oof_path,
               '--stress-scenarios', str(BASE / "stress_scenario_ids.csv"),
               '--train-layout', str(DATA_DIR / "train.csv"),
               '--test-layout',  str(DATA_DIR / "test.csv")]
        r = subprocess.run(cmd, capture_output=True, text=True)
        print("\n=== local_validation_metrics 결과 ===")
        print(r.stdout[-3000:] if len(r.stdout) > 3000 else r.stdout)

    result = {"cv_mae": cv_mae, "stress_oof_mae": stress_oof_mae,
              "features": len(feat_cols), "time_min": (time.time()-t0)/60}
    with open(OUTPUT_DIR / "result.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"\n  Total: {(time.time()-t0)/60:.1f}분")


if __name__ == "__main__":
    main()
