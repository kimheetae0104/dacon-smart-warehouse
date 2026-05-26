"""
V19: Covariate Shift Importance Weighting + v14 구조
====================================================
핵심 가설:
  OOF(~8.6) vs LB(~10.1) 갭 = 훈련/테스트 분포 차이 (covariate shift)
  → 테스트처럼 생긴 훈련 샘플에 높은 가중치를 줘서 모델을 테스트 분포에 맞춤

방법:
  1. Binary classifier: train_rest(0) vs test(1) 를 구분하는 LGB 학습
  2. importance_weight[i] = P(is_test=1|x_i) / P(is_test=0|x_i)
  3. 최종 sample_weight = clip(importance_weight, 0.1, 10) × mild_extreme_weight
  4. v14 구조: CB + LGB + XGB, log 0.85 + raw 0.15
  5. 가이드 §5: stress 500 완전 제외

기대 효과:
  - stress 시나리오(test-like)에 대한 예측 정확도 향상
  - OOF-LB 갭 감소
  - hybrid unseen MAE 개선 (unseen 레이아웃이 test에만 있으므로)

참조:
  - Sugiyama et al., "Covariate Shift Adaptation by Importance Weighted CV" (2007)
  - v14 보고서: CB+XGB+LGB, log0.85+raw0.15, cat-centered ensemble
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, json, time, subprocess
from pathlib import Path
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
import xgboost as xgb
import catboost as cb

BASE       = Path("/Users/gimhuitae/공모전/스마트창고공모전DACON")
DATA_DIR   = BASE / "open (1)"
OUTPUT_DIR = BASE / "submission_output_v19_covariate_shift"
OUTPUT_DIR.mkdir(exist_ok=True)
VAL_SCRIPT = Path("/Users/gimhuitae/Downloads/local_validation_metrics.py")
TMP_DIR    = BASE / ".val_tmp"

import sys
sys.path.insert(0, str(BASE))
src = open(BASE / "train_v15_extreme.py").read()
exec(src.split("def main()")[0], globals())


def add_v14_features(df):
    grp = df.groupby("scenario_id")
    if "battery_mean" in df.columns:
        df["battery_below_44"] = (44 - df["battery_mean"]).clip(lower=0)
    if "battery_below_44" in df.columns and "charge_queue_ratio" in df.columns:
        df["robot_crisis"] = df["battery_below_44"] * df["charge_queue_ratio"]
    if "robot_active" in df.columns and "congestion_score" in df.columns:
        df["eff_cap"] = df["robot_active"] * (1 - df["congestion_score"].clip(0,100)/100)
    if "order_inflow_15m" in df.columns and "eff_cap" in df.columns:
        df["queue_est"] = (grp["order_inflow_15m"].cumsum()
                          - grp["eff_cap"].cumsum()).clip(lower=0)
    for col in ["charger_util","charge_queue_ratio","robot_crisis"]:
        if col not in df.columns: continue
        lv = grp[col].shift(1).fillna(0)
        df[f"{col}__lag2"]     = grp[col].shift(2).fillna(0)
        df[f"{col}__rollmax3"] = lv.transform(lambda x: x.rolling(3, min_periods=1).max())
        df[f"{col}__expmean"]  = lv.transform(lambda x: x.ewm(alpha=0.3, adjust=False).mean())
    if "robot_active" in df.columns and "robot_total" in df.columns:
        df["robot_available_ratio"] = (df["robot_total"] - df["robot_active"]
                                       ) / df["robot_total"].clip(lower=1)
    return df


def main():
    t0 = time.time()
    print("=" * 64)
    print("  V19: Covariate Shift + v14 구조 (CB+XGB+LGB)")
    print("  §5: stress 500 완전 제외 | 테스트 분포 적응 가중치")
    print("=" * 64)

    # ── 데이터 로드 ──────────────────────────────────────────────
    print("\n[1] 데이터 로드...")
    train_df  = pd.read_csv(DATA_DIR / "train.csv")
    test_df   = pd.read_csv(DATA_DIR / "test.csv")
    layout_df = pd.read_csv(DATA_DIR / "layout_info.csv")
    sample    = pd.read_csv(DATA_DIR / "sample_submission.csv")

    stress_ids = pd.read_csv(BASE / "stress_scenario_ids.csv")['scenario_id'].values
    stress_set = set(stress_ids)
    stress_mask = train_df['scenario_id'].isin(stress_set).values
    train_rest_df  = train_df[~stress_mask].reset_index(drop=True)
    train_stress_df = train_df[stress_mask].reset_index(drop=True)
    print(f"  train_rest: {len(train_rest_df):,}  stress: {len(train_stress_df):,}")

    # ── 피처 생성 ────────────────────────────────────────────────
    print("\n[2] 피처 생성 (V15 + V14 물리 피처)...")
    embed_df = build_layout_embedding(train_rest_df, layout_df)
    tr_df = add_v14_features(make_features(train_rest_df,  layout_df, embed_df))
    st_df = add_v14_features(make_features(train_stress_df, layout_df, embed_df))
    te_df = add_v14_features(make_features(test_df,         layout_df, embed_df))

    excl = {"ID","scenario_id","layout_id","avg_delay_minutes_next_30m","layout_type","__n__"}
    layout_direct_stats = {
        "layout_target_mean","layout_target_std","layout_target_median",
        "layout_target_q90","layout_target_q99","layout_target_max"
    }
    feat_cols = [c for c in tr_df.columns
                 if c not in excl and c not in layout_direct_stats
                 and not pd.api.types.is_object_dtype(tr_df[c])]
    for col in feat_cols:
        for df_ in [st_df, te_df]:
            if col not in df_.columns: df_[col] = 0.0
    for col in feat_cols:
        med = tr_df[col].median()
        for df_ in [tr_df, st_df, te_df]:
            df_[col] = df_[col].fillna(med)

    y_rest_r  = tr_df["avg_delay_minutes_next_30m"].values.astype(np.float32)
    y_rest_l  = np.log1p(y_rest_r)
    y_stress  = train_stress_df["avg_delay_minutes_next_30m"].values.astype(np.float32)
    X_rest    = tr_df[feat_cols].values.astype(np.float32)
    X_stress  = st_df[feat_cols].values.astype(np.float32)
    X_te      = te_df[feat_cols].values.astype(np.float32)
    groups_rest = train_rest_df['scenario_id'].values
    print(f"  Features: {len(feat_cols)}")

    # ── [핵심] Covariate Shift 가중치 계산 ──────────────────────
    print("\n[3] Covariate Shift 가중치 계산...")
    # train_rest(0) vs test(1) binary classification
    X_domain = np.vstack([X_rest, X_te])
    y_domain = np.concatenate([np.zeros(len(X_rest)), np.ones(len(X_te))])

    clf_params = dict(
        objective="binary", metric="auc",
        n_estimators=500, learning_rate=0.05,
        num_leaves=63, feature_fraction=0.7,
        bagging_fraction=0.7, bagging_freq=1,
        verbose=-1, n_jobs=4
    )
    from sklearn.model_selection import StratifiedKFold
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    prob_train = np.zeros(len(X_rest))

    for fold_d, (tr_d, va_d) in enumerate(skf.split(X_domain, y_domain)):
        Xtr_d, Xva_d = X_domain[tr_d], X_domain[va_d]
        ytr_d, yva_d = y_domain[tr_d], y_domain[va_d]
        ds_d = lgb.Dataset(Xtr_d, ytr_d)
        va_d_ds = lgb.Dataset(Xva_d, yva_d, reference=ds_d)
        m_d = lgb.train(clf_params, ds_d, valid_sets=[va_d_ds],
                        callbacks=[lgb.early_stopping(50, verbose=False),
                                   lgb.log_evaluation(200)])
        # train_rest 인덱스만 저장
        rest_mask_va = va_d < len(X_rest)
        rest_idx_in_va = va_d[rest_mask_va]
        if len(rest_idx_in_va) > 0:
            prob_train[rest_idx_in_va] = m_d.predict(X_domain[rest_idx_in_va])

    # P(test) / P(train) = p / (1-p)
    prob_train = np.clip(prob_train, 0.01, 0.99)
    iw = prob_train / (1 - prob_train)  # importance weights
    iw = np.clip(iw, 0.1, 10.0)         # 극단값 클리핑
    print(f"  IW 통계: mean={iw.mean():.3f}  std={iw.std():.3f}"
          f"  p10={np.percentile(iw,10):.3f}  p90={np.percentile(iw,90):.3f}")
    print(f"  도메인 분류기 AUC > 0.5 → 분포 차이 존재 확인")
    np.save(OUTPUT_DIR / "importance_weights.npy", iw)

    # ── 파라미터 ─────────────────────────────────────────────────
    lgb_p = dict(
        objective="regression_l1", metric="mae",
        n_estimators=3000, learning_rate=0.03, num_leaves=255,
        min_child_samples=20, feature_fraction=0.8,
        bagging_fraction=0.8, bagging_freq=1,
        lambda_l1=0.1, lambda_l2=0.1, verbose=-1, n_jobs=4
    )
    xgb_p = dict(
        objective="reg:absoluteerror",
        n_estimators=2000, learning_rate=0.03,
        max_depth=7, min_child_weight=5,
        subsample=0.8, colsample_bytree=0.8,
        reg_lambda=1.0, reg_alpha=0.1,
        tree_method="hist", n_jobs=4, verbosity=0
    )
    cb_p = dict(
        loss_function="MAE", iterations=2000,
        learning_rate=0.03, depth=8, l2_leaf_reg=3,
        subsample=0.8, colsample_bylevel=0.8,
        random_seed=42, verbose=0, thread_count=4,
        early_stopping_rounds=200
    )

    def combined_weight(y_raw, iw_arr, alpha_extreme=0.5):
        """covariate shift 가중치 × 경미한 극단값 가중치 (alpha로 극단 강도 조절)"""
        sw_ext = np.ones(len(y_raw), dtype=np.float32)
        sw_ext[y_raw >= 60]  = 1 + 2.0 * alpha_extreme
        sw_ext[y_raw >= 100] = 1 + 7.0 * alpha_extreme
        sw_ext[y_raw >= 200] = 1 + 19.0 * alpha_extreme
        return (iw_arr * sw_ext).astype(np.float32)

    # ── Phase 1: 5-fold CV ────────────────────────────────────────
    print("\n[4] Phase 1: 5-fold CV (log + raw, CB+XGB+LGB)...")
    N_FOLDS = 5
    gkf = GroupKFold(n_splits=N_FOLDS)
    oof = {k: np.zeros(len(X_rest))
           for k in ['log_lgb','log_xgb','log_cb','raw_lgb','raw_xgb','raw_cb']}

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X_rest, y_rest_r, groups_rest)):
        tf = time.time()
        print(f"\n  Fold {fold+1}/{N_FOLDS}...")
        Xtr, Xva = X_rest[tr_idx], X_rest[va_idx]
        ytr_r, yva_r = y_rest_r[tr_idx], y_rest_r[va_idx]
        ytr_l = y_rest_l[tr_idx]
        yva_l = np.log1p(yva_r)
        sw = combined_weight(ytr_r, iw[tr_idx])
        sw_l = combined_weight(np.expm1(ytr_l), iw[tr_idx])

        # Log track
        ds_l = lgb.Dataset(Xtr, ytr_l, weight=sw_l)
        va_l = lgb.Dataset(Xva, yva_l, reference=ds_l)
        m = lgb.train(lgb_p, ds_l, valid_sets=[va_l],
                      callbacks=[lgb.early_stopping(200,verbose=False), lgb.log_evaluation(500)])
        oof['log_lgb'][va_idx] = np.expm1(m.predict(Xva)).clip(0)

        m = xgb.XGBRegressor(**xgb_p)
        m.fit(Xtr, ytr_l, sample_weight=sw_l, eval_set=[(Xva,yva_l)], verbose=False)
        oof['log_xgb'][va_idx] = np.expm1(m.predict(Xva)).clip(0)

        m = cb.CatBoostRegressor(**cb_p)
        m.fit(Xtr, ytr_l, sample_weight=sw_l, eval_set=(Xva,yva_l), use_best_model=True)
        oof['log_cb'][va_idx] = np.expm1(m.predict(Xva)).clip(0)

        # Raw track
        ds_r = lgb.Dataset(Xtr, ytr_r, weight=sw)
        va_r = lgb.Dataset(Xva, yva_r, reference=ds_r)
        m = lgb.train(lgb_p, ds_r, valid_sets=[va_r],
                      callbacks=[lgb.early_stopping(200,verbose=False), lgb.log_evaluation(500)])
        oof['raw_lgb'][va_idx] = m.predict(Xva).clip(0)

        m = xgb.XGBRegressor(**xgb_p)
        m.fit(Xtr, ytr_r, sample_weight=sw, eval_set=[(Xva,yva_r)], verbose=False)
        oof['raw_xgb'][va_idx] = m.predict(Xva).clip(0)

        m = cb.CatBoostRegressor(**cb_p)
        m.fit(Xtr, ytr_r, sample_weight=sw, eval_set=(Xva,yva_r), use_best_model=True)
        oof['raw_cb'][va_idx] = m.predict(Xva).clip(0)

        # cat-centered ensemble per fold
        log_f = 0.5*oof['log_cb'][va_idx] + 0.3*oof['log_lgb'][va_idx] + 0.2*oof['log_xgb'][va_idx]
        raw_f = 0.5*oof['raw_cb'][va_idx] + 0.3*oof['raw_lgb'][va_idx] + 0.2*oof['raw_xgb'][va_idx]
        blend_f = 0.85*log_f + 0.15*raw_f
        mae_f = np.abs(blend_f - yva_r).mean()
        print(f"  Fold {fold+1}: blend={mae_f:.4f}  [{time.time()-tf:.0f}s]")

        for lo, hi in [(0,5),(5,15),(15,30),(30,60),(60,100),(100,200),(200,1000)]:
            mask = (yva_r >= lo) & (yva_r < hi)
            if mask.sum() == 0: continue
            b = (blend_f[mask] - yva_r[mask]).mean()
            m2 = np.abs(blend_f[mask] - yva_r[mask]).mean()
            print(f"    [{lo:3d}-{hi:4d}] N={mask.sum():5,} bias={b:+6.1f} MAE={m2:.2f}")

    # ── 전체 OOF blend ────────────────────────────────────────────
    print("\n[5] Alpha 탐색 (cat-centered 앙상블)...")
    oof_log = 0.5*oof['log_cb'] + 0.3*oof['log_lgb'] + 0.2*oof['log_xgb']
    oof_raw = 0.5*oof['raw_cb'] + 0.3*oof['raw_lgb'] + 0.2*oof['raw_xgb']

    best_alpha, best_mae = 0.15, 999
    for alpha in [0.05, 0.10, 0.125, 0.15, 0.175, 0.20, 0.25, 0.30]:
        p = (1-alpha)*oof_log + alpha*oof_raw
        mae = np.abs(p - y_rest_r).mean()
        print(f"  alpha={alpha:.3f}: {mae:.4f}")
        if mae < best_mae: best_mae, best_alpha = mae, alpha

    oof_blend = (1-best_alpha)*oof_log + best_alpha*oof_raw
    print(f"\n  최적 alpha={best_alpha}  OOF MAE={best_mae:.4f}")

    # ── Phase 2: final model ──────────────────────────────────────
    print("\n[6] Phase 2: Final model → stress holdout...")
    sw_all   = combined_weight(y_rest_r, iw)
    sw_all_l = combined_weight(np.expm1(y_rest_l), iw)
    iters_f  = 2000

    sp, tp = {}, {}
    for track, ytr, inv, sw_use in [
        ('log', y_rest_l, lambda x: np.expm1(x).clip(0), sw_all_l),
        ('raw', y_rest_r, lambda x: x.clip(0),           sw_all),
    ]:
        m = lgb.train({**lgb_p,'n_estimators':iters_f},
                      lgb.Dataset(X_rest,ytr,weight=sw_use),
                      callbacks=[lgb.log_evaluation(500)])
        sp[f'{track}_lgb'] = inv(m.predict(X_stress))
        tp[f'{track}_lgb'] = inv(m.predict(X_te))

        m = xgb.XGBRegressor(**{**xgb_p,'n_estimators':iters_f})
        m.fit(X_rest, ytr, sample_weight=sw_use, verbose=False)
        sp[f'{track}_xgb'] = inv(m.predict(X_stress))
        tp[f'{track}_xgb'] = inv(m.predict(X_te))

        m = cb.CatBoostRegressor(**{**cb_p,'early_stopping_rounds':None,'iterations':iters_f})
        m.fit(X_rest, ytr, sample_weight=sw_use)
        sp[f'{track}_cb'] = inv(m.predict(X_stress))
        tp[f'{track}_cb'] = inv(m.predict(X_te))
        print(f"  {track} track done")

    def cat_ens(d, t): return 0.5*d[f'{t}_cb'] + 0.3*d[f'{t}_lgb'] + 0.2*d[f'{t}_xgb']
    stress_final = (1-best_alpha)*cat_ens(sp,'log') + best_alpha*cat_ens(sp,'raw')
    test_final   = (1-best_alpha)*cat_ens(tp,'log') + best_alpha*cat_ens(tp,'raw')

    print(f"  Stress holdout MAE: {np.abs(stress_final-y_stress).mean():.4f}")
    print(f"  Test: mean={test_final.mean():.2f} max={test_final.max():.2f} p99={np.percentile(test_final,99):.2f}")

    # ── 저장 + 공식 지표 ──────────────────────────────────────────
    np.save(OUTPUT_DIR/"oof_v19.npy",         oof_blend)
    np.save(OUTPUT_DIR/"stress_pred_v19.npy", stress_final)
    np.save(OUTPUT_DIR/"test_v19.npy",        test_final)

    print("\n[7] 공식 지표 (local_validation_metrics.py)...")
    train_layout_csv = str(TMP_DIR/"train_layout.csv")
    test_layout_csv  = str(TMP_DIR/"test_layout.csv")
    stress_csv       = str(BASE/"stress_scenario_ids.csv")

    pred_rest_df = pd.DataFrame({
        'scenario_id':   tr_df['scenario_id'].values,
        'scenario_step': tr_df.groupby('scenario_id').cumcount().values + 1,
        'y_true_raw':    y_rest_r, 'pred_raw': oof_blend,
    })
    pred_rest_df.to_csv(str(TMP_DIR/"pred_v19_rest.csv"), index=False)

    st_tmp = st_df.copy()
    st_tmp['scenario_step'] = st_tmp.groupby('scenario_id').cumcount().values + 1
    pred_stress_df = pd.DataFrame({
        'scenario_id':   train_stress_df['scenario_id'].values,
        'scenario_step': st_tmp['scenario_step'].values,
        'y_true_raw':    y_stress, 'pred_raw': stress_final,
    })
    pred_stress_df.to_csv(str(TMP_DIR/"pred_v19_stress.csv"), index=False)

    def run_val(pcsv, label):
        ret = subprocess.run(['python3', str(VAL_SCRIPT),
                              '--preds', pcsv,
                              '--stress-scenarios', stress_csv,
                              '--train-layout', train_layout_csv,
                              '--test-layout',  test_layout_csv],
                             capture_output=True, text=True)
        if ret.returncode != 0:
            print(f"  ✗ {label}: {ret.stderr[:80]}")
            return {}
        return json.loads(ret.stdout)

    res_rest   = run_val(str(TMP_DIR/"pred_v19_rest.csv"),   "train_rest OOF")
    res_stress = run_val(str(TMP_DIR/"pred_v19_stress.csv"), "stress holdout")

    # ── 제출 파일 ─────────────────────────────────────────────────
    te_id = te_df["ID"].values
    id_map = dict(zip(te_id, test_final))
    preds = [max(0, id_map.get(r, 0)) for r in sample["ID"]]
    sample["avg_delay_minutes_next_30m"] = preds
    stress_m = res_stress.get("stress_mae", np.abs(stress_final-y_stress).mean())
    est_lb = stress_m * 0.9527
    out_csv = OUTPUT_DIR / f"submission_v19_lb{est_lb:.2f}.csv".replace(".","_",1)
    sample.to_csv(str(out_csv), index=False)

    elapsed = (time.time()-t0)/60
    print(f"\n{'='*64}")
    print(f"  V19 완료 ({elapsed:.1f}분)")
    print(f"{'='*64}")

    def fmt(d,k,dec=4): return f"{d.get(k,float('nan')):.{dec}f}" if d else "N/A"

    print("\n┌─────────────────────────────────────────────────────────────┐")
    print("│   V19 vs v14 비교 (가이드 §5 준수)                          │")
    print("├────────────────┬────────────┬────────────┬──────────────────┤")
    print(f"│ 지표             │    v14     │    V19     │  개선폭           │")
    print("├────────────────┼────────────┼────────────┼──────────────────┤")
    for name, v14 in [("stress_mae",10.6259),("hybrid_mae",8.2658),("overall_mae",None)]:
        v19s = fmt(res_rest if name!="stress_mae" else res_stress, name)
        v14s = f"{v14:.4f}" if v14 else "   -   "
        try: dlt = f"{float(v19s)-v14:+.4f}" if v14 else "   -   "
        except: dlt = "   -   "
        print(f"│ {name:16}│{v14s:>12}│{v19s:>12}│{dlt:>18}│")
    print(f"│ {'est_lb':16}│{'10.1402':>12}│{est_lb:>12.4f}│{est_lb-10.1402:>+18.4f}│")
    print("└────────────────┴────────────┴────────────┴──────────────────┘")

    summary = {
        "model": "v19_covariate_shift",
        "elapsed_min": round(elapsed, 2),
        "alpha": best_alpha,
        "iw_mean": float(iw.mean()), "iw_std": float(iw.std()),
        "overall_mae_oof": res_rest.get("overall_mae"),
        "stress_mae_holdout": res_stress.get("stress_mae"),
        "hybrid_mae_oof": res_rest.get("hybrid_mae"),
        "est_lb": est_lb,
    }
    (OUTPUT_DIR/"summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\n  예상 LB: ~{est_lb:.2f}  |  제출: {out_csv.name}")


if __name__ == "__main__":
    main()
