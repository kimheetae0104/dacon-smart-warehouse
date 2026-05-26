"""
V20: Stress-Proxy 최적화 + 시나리오 이상도 피처
=================================================
핵심 가설:
  alpha(log/raw 블렌드)를 OOF MAE로 선택하면 stress 시나리오에 suboptimal.
  → train_rest의 상위 500 hard 시나리오를 proxy stress로 사용해 alpha 최적화

추가 피처 (7개):
  1. congestion_vs_layout_mean   : 레이아웃 평균 대비 현재 혼잡도 편차
  2. pack_util_vs_layout_mean    : 레이아웃 평균 대비 현재 pack 사용률 편차
  3. robot_charging_vs_layout_mean
  4. scenario_max_cong_so_far    : 현재 시나리오 내 최대 혼잡도 (expanding max)
  5. scenario_high_cong_count    : congestion>80 이었던 timestep 누적 수
  6. late_pack_sat               : pack_saturation × (scenario_step/25)
  7. joint_extreme               : (pack>0.85) × (cong>75) × (robot_charging>0.25)

구조: V18 기반 (CB+XGB+LGB, log 0.85 + raw 0.15, §5 준수)
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, json, time, subprocess
from pathlib import Path
from sklearn.model_selection import GroupKFold
import lightgbm as lgb
import xgboost as xgb
import catboost as cb

BASE       = Path("/Users/gimhuitae/공모전/스마트창고공모전DACON")
DATA_DIR   = BASE / "open (1)"
OUTPUT_DIR = BASE / "submission_output_v20_stress_proxy"
OUTPUT_DIR.mkdir(exist_ok=True)
VAL_SCRIPT = Path("/Users/gimhuitae/Downloads/local_validation_metrics.py")
TMP_DIR    = BASE / ".val_tmp"
LB_RATIO   = 0.9527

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
        df[f"{col}__rollmax3"] = lv.transform(lambda x: x.rolling(3,min_periods=1).max())
        df[f"{col}__expmean"]  = lv.transform(lambda x: x.ewm(alpha=0.3,adjust=False).mean())
    if "robot_active" in df.columns and "robot_total" in df.columns:
        df["robot_available_ratio"] = (df["robot_total"] - df["robot_active"]
                                       ) / df["robot_total"].clip(lower=1)
    return df


def add_v20_features(df):
    """V20 새 피처 7개: 시나리오 이상도 + 레이아웃 정규화"""
    grp = df.groupby("scenario_id")

    # 1-3. 레이아웃 평균 대비 편차 (seen 레이아웃에서 강력)
    if "congestion_score" in df.columns and "layout_id" in df.columns:
        layout_mean_cong = df.groupby("layout_id")["congestion_score"].transform("mean")
        df["congestion_vs_layout_mean"] = df["congestion_score"] - layout_mean_cong

    if "pack_utilization" in df.columns and "layout_id" in df.columns:
        layout_mean_pack = df.groupby("layout_id")["pack_utilization"].transform("mean")
        df["pack_util_vs_layout_mean"] = df["pack_utilization"] - layout_mean_pack

    if "robot_charging_ratio" in df.columns and "layout_id" in df.columns:
        layout_mean_rc = df.groupby("layout_id")["robot_charging_ratio"].transform("mean")
        df["robot_charging_vs_layout_mean"] = df["robot_charging_ratio"] - layout_mean_rc

    # 4-5. 시나리오 내 이력
    if "congestion_score" in df.columns:
        df["scenario_max_cong_so_far"] = grp["congestion_score"].transform(
            lambda x: x.expanding().max()
        )
        df["scenario_high_cong_count"] = grp["congestion_score"].transform(
            lambda x: (x > 80).cumsum()
        )

    # 6. 후반부 포화도 (시나리오 후반일수록 가중치 증가)
    if "pack_saturation" in df.columns and "scenario_step" in df.columns:
        df["late_pack_sat"] = df["pack_saturation"] * (df["scenario_step"] / 25.0)

    # 7. 세 가지 스트레스 동시 발생 지표
    cond1 = (df["pack_utilization"] > 0.85).astype(float) if "pack_utilization" in df.columns else 0
    cond2 = (df["congestion_score"] > 75).astype(float)   if "congestion_score" in df.columns else 0
    cond3 = (df["robot_charging_ratio"] > 0.25).astype(float) if "robot_charging_ratio" in df.columns else 0
    df["joint_extreme"] = cond1 * cond2 * cond3

    return df


def main():
    t0 = time.time()
    print("=" * 64)
    print("  V20: Stress-Proxy 최적화 + 7개 신규 피처")
    print("  CB+XGB+LGB  |  §5 준수  |  stress-proxy alpha 선택")
    print("=" * 64)

    # ── 데이터 로드 ─────────────────────────────────────────────
    print("\n[1] 데이터 로드...")
    train_df  = pd.read_csv(DATA_DIR / "train.csv")
    test_df   = pd.read_csv(DATA_DIR / "test.csv")
    layout_df = pd.read_csv(DATA_DIR / "layout_info.csv")
    sample    = pd.read_csv(DATA_DIR / "sample_submission.csv")

    stress_ids = pd.read_csv(BASE / "stress_scenario_ids.csv")['scenario_id'].values
    stress_set = set(stress_ids)
    stress_mask = train_df['scenario_id'].isin(stress_set).values
    train_rest_df   = train_df[~stress_mask].reset_index(drop=True)
    train_stress_df = train_df[stress_mask].reset_index(drop=True)
    print(f"  train_rest: {len(train_rest_df):,}  stress: {len(train_stress_df):,}")

    # ── 피처 생성 ────────────────────────────────────────────────
    print("\n[2] 피처 생성 (V15 + V14 + V20 신규)...")
    embed_df = build_layout_embedding(train_rest_df, layout_df)
    tr_df = add_v20_features(add_v14_features(make_features(train_rest_df,  layout_df, embed_df)))
    st_df = add_v20_features(add_v14_features(make_features(train_stress_df, layout_df, embed_df)))
    te_df = add_v20_features(add_v14_features(make_features(test_df,         layout_df, embed_df)))

    layout_direct_stats = {
        "layout_target_mean","layout_target_std","layout_target_median",
        "layout_target_q90","layout_target_q99","layout_target_max"
    }
    excl = {"ID","scenario_id","layout_id","avg_delay_minutes_next_30m","layout_type","__n__"}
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

    y_rest_r = tr_df["avg_delay_minutes_next_30m"].values.astype(np.float32)
    y_rest_l = np.log1p(y_rest_r)
    y_stress = train_stress_df["avg_delay_minutes_next_30m"].values.astype(np.float32)
    X_rest   = tr_df[feat_cols].values.astype(np.float32)
    X_stress = st_df[feat_cols].values.astype(np.float32)
    X_te     = te_df[feat_cols].values.astype(np.float32)
    groups_rest = train_rest_df['scenario_id'].values
    print(f"  Features: {len(feat_cols)}")

    # ── Proxy Stress 시나리오 식별 ──────────────────────────────
    # train_rest에서 평균 y 상위 500 시나리오를 proxy stress로 사용
    print("\n[3] Proxy Stress 식별 (train_rest 상위 500 시나리오)...")
    scen_mean_y = train_rest_df.groupby("scenario_id")["avg_delay_minutes_next_30m"].mean()
    proxy_stress_ids = set(scen_mean_y.nlargest(500).index.tolist())
    proxy_stress_mask = train_rest_df["scenario_id"].isin(proxy_stress_ids).values
    print(f"  Proxy stress 시나리오: {len(proxy_stress_ids)}개 "
          f"({proxy_stress_mask.sum():,} 행) "
          f"mean_y={y_rest_r[proxy_stress_mask].mean():.2f}")

    # ── 모델 파라미터 ────────────────────────────────────────────
    lgb_p = dict(
        objective="regression_l1", metric="mae",
        n_estimators=3000, learning_rate=0.03, num_leaves=255,
        min_child_samples=20, feature_fraction=0.8,
        bagging_fraction=0.8, bagging_freq=1,
        lambda_l1=0.1, lambda_l2=0.1, verbose=-1, n_jobs=4
    )
    xgb_p = dict(
        objective="reg:absoluteerror", n_estimators=2000, learning_rate=0.03,
        max_depth=7, min_child_weight=5,
        subsample=0.8, colsample_bytree=0.8,
        reg_lambda=1.0, reg_alpha=0.1,
        tree_method="hist", n_jobs=4, verbosity=0
    )
    cb_p = dict(
        loss_function="MAE", iterations=2000, learning_rate=0.03,
        depth=8, l2_leaf_reg=3, subsample=0.8, colsample_bylevel=0.8,
        random_seed=42, verbose=0, thread_count=4, early_stopping_rounds=200
    )
    N_FOLDS = 5
    gkf = GroupKFold(n_splits=N_FOLDS)
    oof = {k: np.zeros(len(X_rest))
           for k in ['log_lgb','log_xgb','log_cb','raw_lgb','raw_xgb','raw_cb']}

    # ── Phase 1: 5-fold CV ───────────────────────────────────────
    print("\n[4] Phase 1: 5-fold CV (CB+XGB+LGB, log+raw)...")
    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X_rest, y_rest_r, groups_rest)):
        tf = time.time()
        print(f"\n  Fold {fold+1}/{N_FOLDS}...")
        Xtr, Xva = X_rest[tr_idx], X_rest[va_idx]
        ytr_r, yva_r = y_rest_r[tr_idx], y_rest_r[va_idx]
        ytr_l = y_rest_l[tr_idx]

        # Log track
        ds_l = lgb.Dataset(Xtr, ytr_l)
        va_l = lgb.Dataset(Xva, np.log1p(yva_r), reference=ds_l)
        m = lgb.train(lgb_p, ds_l, valid_sets=[va_l],
                      callbacks=[lgb.early_stopping(200,verbose=False), lgb.log_evaluation(500)])
        oof['log_lgb'][va_idx] = np.expm1(m.predict(Xva)).clip(0)

        m = xgb.XGBRegressor(**xgb_p)
        m.fit(Xtr, ytr_l, eval_set=[(Xva,np.log1p(yva_r))], verbose=False)
        oof['log_xgb'][va_idx] = np.expm1(m.predict(Xva)).clip(0)

        m = cb.CatBoostRegressor(**cb_p)
        m.fit(Xtr, ytr_l, eval_set=(Xva,np.log1p(yva_r)), use_best_model=True)
        oof['log_cb'][va_idx] = np.expm1(m.predict(Xva)).clip(0)

        # Raw track
        ds_r = lgb.Dataset(Xtr, ytr_r)
        va_r = lgb.Dataset(Xva, yva_r, reference=ds_r)
        m = lgb.train(lgb_p, ds_r, valid_sets=[va_r],
                      callbacks=[lgb.early_stopping(200,verbose=False), lgb.log_evaluation(500)])
        oof['raw_lgb'][va_idx] = m.predict(Xva).clip(0)

        m = xgb.XGBRegressor(**xgb_p)
        m.fit(Xtr, ytr_r, eval_set=[(Xva,yva_r)], verbose=False)
        oof['raw_xgb'][va_idx] = m.predict(Xva).clip(0)

        m = cb.CatBoostRegressor(**cb_p)
        m.fit(Xtr, ytr_r, eval_set=(Xva,yva_r), use_best_model=True)
        oof['raw_cb'][va_idx] = m.predict(Xva).clip(0)

        # cat-centered fold result
        log_f = 0.5*oof['log_cb'][va_idx] + 0.3*oof['log_lgb'][va_idx] + 0.2*oof['log_xgb'][va_idx]
        raw_f = 0.5*oof['raw_cb'][va_idx] + 0.3*oof['raw_lgb'][va_idx] + 0.2*oof['raw_xgb'][va_idx]
        blend_f = 0.85*log_f + 0.15*raw_f
        print(f"  Fold {fold+1}: MAE={np.abs(blend_f-yva_r).mean():.4f}  [{time.time()-tf:.0f}s]")
        # 구간별 breakdown
        for lo, hi in [(0,5),(5,15),(15,30),(30,60),(60,100),(100,200),(200,1000)]:
            mask = (yva_r>=lo)&(yva_r<hi)
            if mask.sum()==0: continue
            b = (blend_f[mask]-yva_r[mask]).mean()
            m2 = np.abs(blend_f[mask]-yva_r[mask]).mean()
            print(f"    [{lo:3d}-{hi:4d}] N={mask.sum():5,} bias={b:+.1f} MAE={m2:.2f}")

    # ── Alpha 탐색 (두 가지 기준) ─────────────────────────────────
    print("\n[5] Alpha 탐색 (OOF MAE vs Proxy Stress MAE)...")
    oof_log = 0.5*oof['log_cb'] + 0.3*oof['log_lgb'] + 0.2*oof['log_xgb']
    oof_raw = 0.5*oof['raw_cb'] + 0.3*oof['raw_lgb'] + 0.2*oof['raw_xgb']

    print(f"  {'alpha':>7} | {'OOF MAE':>9} | {'Proxy Stress':>12}")
    best_oof_alpha, best_oof_mae = 0.15, 999
    best_ps_alpha,  best_ps_mae  = 0.15, 999
    for alpha in [0.05, 0.10, 0.125, 0.15, 0.175, 0.20, 0.25, 0.30, 0.40, 0.50]:
        p = (1-alpha)*oof_log + alpha*oof_raw
        oof_mae = np.abs(p - y_rest_r).mean()
        ps_mae  = np.abs(p[proxy_stress_mask] - y_rest_r[proxy_stress_mask]).mean()
        print(f"  {alpha:>7.3f} | {oof_mae:>9.4f} | {ps_mae:>12.4f}")
        if oof_mae < best_oof_mae: best_oof_mae, best_oof_alpha = oof_mae, alpha
        if ps_mae  < best_ps_mae:  best_ps_mae,  best_ps_alpha  = ps_mae,  alpha

    print(f"\n  OOF 최적 alpha:         {best_oof_alpha} (MAE={best_oof_mae:.4f})")
    print(f"  Proxy Stress 최적 alpha: {best_ps_alpha} (MAE={best_ps_mae:.4f})")

    # Proxy Stress 최적 alpha 사용 (핵심 변경점)
    best_alpha = best_ps_alpha
    oof_blend  = (1-best_alpha)*oof_log + best_alpha*oof_raw
    print(f"\n  → 채택: alpha={best_alpha}  OOF MAE={np.abs(oof_blend-y_rest_r).mean():.4f}")

    # ── Phase 2: Final model ─────────────────────────────────────
    print("\n[6] Phase 2: Final model → stress holdout...")
    iters_f = 2000
    sp, tp = {}, {}
    for track, ytr, inv in [
        ('log', y_rest_l, lambda x: np.expm1(x).clip(0)),
        ('raw', y_rest_r, lambda x: x.clip(0)),
    ]:
        m = lgb.train({**lgb_p,'n_estimators':iters_f},
                      lgb.Dataset(X_rest,ytr),
                      callbacks=[lgb.log_evaluation(500)])
        sp[f'{track}_lgb'] = inv(m.predict(X_stress))
        tp[f'{track}_lgb'] = inv(m.predict(X_te))

        m = xgb.XGBRegressor(**{**xgb_p,'n_estimators':iters_f})
        m.fit(X_rest, ytr, verbose=False)
        sp[f'{track}_xgb'] = inv(m.predict(X_stress))
        tp[f'{track}_xgb'] = inv(m.predict(X_te))

        m = cb.CatBoostRegressor(**{**cb_p,'early_stopping_rounds':None,'iterations':iters_f})
        m.fit(X_rest, ytr)
        sp[f'{track}_cb'] = inv(m.predict(X_stress))
        tp[f'{track}_cb'] = inv(m.predict(X_te))
        print(f"  {track} track 완료")

    def cat_ens(d, t): return 0.5*d[f'{t}_cb'] + 0.3*d[f'{t}_lgb'] + 0.2*d[f'{t}_xgb']
    stress_final = (1-best_alpha)*cat_ens(sp,'log') + best_alpha*cat_ens(sp,'raw')
    test_final   = (1-best_alpha)*cat_ens(tp,'log') + best_alpha*cat_ens(tp,'raw')

    print(f"  Stress holdout MAE: {np.abs(stress_final-y_stress).mean():.4f}")
    print(f"  Test: mean={test_final.mean():.2f} max={test_final.max():.2f}")

    # ── 저장 + 공식 지표 ─────────────────────────────────────────
    np.save(OUTPUT_DIR/"oof_v20.npy",         oof_blend)
    np.save(OUTPUT_DIR/"stress_pred_v20.npy", stress_final)
    np.save(OUTPUT_DIR/"test_v20.npy",        test_final)

    print("\n[7] 공식 지표 (local_validation_metrics.py)...")
    pred_rest_df = pd.DataFrame({
        'scenario_id':   tr_df['scenario_id'].values,
        'scenario_step': tr_df.groupby('scenario_id').cumcount().values + 1,
        'y_true_raw':    y_rest_r, 'pred_raw': oof_blend,
    })
    pred_rest_df.to_csv(str(TMP_DIR/"pred_v20_rest.csv"), index=False)

    st_tmp = st_df.copy()
    st_tmp['scenario_step'] = st_tmp.groupby('scenario_id').cumcount().values + 1
    pred_stress_df = pd.DataFrame({
        'scenario_id':   train_stress_df['scenario_id'].values,
        'scenario_step': st_tmp['scenario_step'].values,
        'y_true_raw':    y_stress, 'pred_raw': stress_final,
    })
    pred_stress_df.to_csv(str(TMP_DIR/"pred_v20_stress.csv"), index=False)

    stress_csv  = str(BASE/"stress_scenario_ids.csv")
    def run_val(pcsv, label):
        ret = subprocess.run(
            ['python3', str(VAL_SCRIPT), '--preds', pcsv,
             '--stress-scenarios', stress_csv,
             '--train-layout', str(TMP_DIR/"train_layout.csv"),
             '--test-layout',  str(TMP_DIR/"test_layout.csv")],
            capture_output=True, text=True)
        if ret.returncode != 0:
            print(f"  ✗ {label}: {ret.stderr[:80]}")
            return {}
        return json.loads(ret.stdout)

    res_rest   = run_val(str(TMP_DIR/"pred_v20_rest.csv"),   "train_rest OOF")
    res_stress = run_val(str(TMP_DIR/"pred_v20_stress.csv"), "stress holdout")

    stress_m = res_stress.get("stress_mae", np.abs(stress_final-y_stress).mean())
    est_lb = stress_m * LB_RATIO

    te_id  = te_df["ID"].values
    id_map = dict(zip(te_id, test_final))
    preds  = [max(0, id_map.get(r, 0)) for r in sample["ID"]]
    sample["avg_delay_minutes_next_30m"] = preds
    out_csv = OUTPUT_DIR / f"submission_v20_lb{est_lb:.2f}.csv".replace(".","_",1)
    sample.to_csv(str(out_csv), index=False)

    elapsed = (time.time()-t0)/60
    print(f"\n{'='*64}")
    print(f"  V20 완료 ({elapsed:.1f}분)  |  예상 LB={est_lb:.4f}")
    print(f"  stress_mae={stress_m:.4f}  hybrid_mae={res_rest.get('hybrid_mae',float('nan')):.4f}")
    print(f"{'='*64}")

    summary = {
        "model": "v20_stress_proxy",
        "alpha": best_alpha,
        "elapsed_min": round(elapsed,2),
        "overall_mae_oof": res_rest.get("overall_mae"),
        "stress_mae_holdout": res_stress.get("stress_mae"),
        "hybrid_mae_oof": res_rest.get("hybrid_mae"),
        "est_lb": est_lb,
        "features": len(feat_cols),
        "proxy_stress_alpha": best_ps_alpha,
        "oof_alpha": best_oof_alpha,
    }
    (OUTPUT_DIR/"summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False))
    print(f"  제출: {out_csv.name}")


if __name__ == "__main__":
    main()
