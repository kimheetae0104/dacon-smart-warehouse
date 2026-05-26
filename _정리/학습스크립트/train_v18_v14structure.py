"""
V18: v14 구조 충실 재현 + V15 pack_saturation 피처 추가
========================================================
v14 보고서 핵심:
  1. CatBoost + XGBoost + LightGBM (log track + raw track = 6모델)
  2. cat-centered 앙상블: CatBoost 가중 우선
  3. 최종 블렌드: 0.85 × log_track + 0.15 × raw_track
  4. v14 물리 피처: eff_cap, queue_est, battery_below_44, robot_crisis

v14 → v18 추가 (v14 보고서 섹션 11 권장사항):
  - pack_saturation = 1 / (1 - pack_utilization).clip(0.01)
  - pack_saturation × order_pressure
  - pack_saturation__expmean_prev
  → v15에서 이미 검증된 피처들

가이드 §5 준수:
  - stress 500개 시나리오 학습에서 완전 제외
  - train_rest 9500개로 5-fold CV
  - final model → stress holdout 예측
  - local_validation_metrics.py 로 공식 지표 산출

기대 효과:
  - v14 proper holdout: stress=10.6259, hybrid=8.2658, LB=10.140
  - V18 target: stress <10.55, hybrid <8.20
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
OUTPUT_DIR = BASE / "submission_output_v18_v14structure"
OUTPUT_DIR.mkdir(exist_ok=True)
VAL_SCRIPT = Path("/Users/gimhuitae/Downloads/local_validation_metrics.py")
TMP_DIR    = BASE / ".val_tmp"
TMP_DIR.mkdir(exist_ok=True)

import sys
sys.path.insert(0, str(BASE))
src = open(BASE / "train_v15_extreme.py").read()
exec(src.split("def main()")[0], globals())


# ── V14 추가 피처 (v14 보고서 섹션 3) ──────────────────────────────
def add_v14_features(df):
    """v14 보고서 섹션 3의 물리 피처 추가"""
    grp = df.groupby("scenario_id")

    # battery_below_44: 저배터리 압박 지수
    if "battery_mean" in df.columns:
        df["battery_below_44"] = (44 - df["battery_mean"]).clip(lower=0)

    # robot_crisis: 배터리 부족 + 충전 대기 동시 발생
    if "battery_below_44" in df.columns and "charge_queue_ratio" in df.columns:
        df["robot_crisis"] = df["battery_below_44"] * df["charge_queue_ratio"]

    # eff_cap: 혼잡을 반영한 실효 처리 능력
    if "robot_active" in df.columns and "congestion_score" in df.columns:
        df["eff_cap"] = df["robot_active"] * (1 - df["congestion_score"].clip(0, 100) / 100)

    # queue_est: 시나리오 내 누적 대기열 추정
    if "order_inflow_15m" in df.columns and "eff_cap" in df.columns:
        df["queue_est"] = (grp["order_inflow_15m"].cumsum()
                          - grp["eff_cap"].cumsum()).clip(lower=0)

    # v14 flow 피처: charger_util, charge_queue_ratio, robot_crisis 에 lag2/rollmax3/expmean
    for col in ["charger_util", "charge_queue_ratio", "robot_crisis"]:
        if col not in df.columns:
            continue
        lv = grp[col].shift(1).fillna(0)
        df[f"{col}__lag2"]       = grp[col].shift(2).fillna(0)
        df[f"{col}__rollmax3"]   = lv.transform(lambda x: x.rolling(3, min_periods=1).max())
        df[f"{col}__expmean"]    = lv.transform(lambda x: x.ewm(alpha=0.3, adjust=False).mean())

    # robot_available_ratio (v14 중요도 10위)
    if "robot_active" in df.columns and "robot_total" in df.columns:
        df["robot_available_ratio"] = (df["robot_total"] - df["robot_active"]
                                       ) / df["robot_total"].clip(lower=1)

    return df


def main():
    t0 = time.time()
    print("=" * 62)
    print("  V18: v14 구조 + V15 pack_saturation 피처")
    print("  CatBoost + XGBoost + LightGBM  |  log 0.85 + raw 0.15")
    print("  가이드 §5: stress 500 시나리오 학습 완전 제외")
    print("=" * 62)

    # ── 데이터 로드 ─────────────────────────────────────────────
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
    print(f"  train_rest: {len(train_rest_df):,}행  |  stress: {len(train_stress_df):,}행")

    # ── 피처 생성 (V15 기반 + V14 물리 피처 추가) ──────────────
    print("\n[2] 피처 생성 (V15 + V14 물리 피처)...")
    embed_df = build_layout_embedding(train_rest_df, layout_df)
    tr_df = add_v14_features(make_features(train_rest_df, layout_df, embed_df))
    st_df = add_v14_features(make_features(train_stress_df, layout_df, embed_df))
    te_df = add_v14_features(make_features(test_df, layout_df, embed_df))

    # layout_direct_stats 제거 (v16과 동일 - unseen 일반화)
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

    y_rest_r = tr_df["avg_delay_minutes_next_30m"].values.astype(np.float32)
    y_rest_l = np.log1p(y_rest_r)
    y_stress  = train_stress_df["avg_delay_minutes_next_30m"].values.astype(np.float32)

    X_rest   = tr_df[feat_cols].values.astype(np.float32)
    X_stress = st_df[feat_cols].values.astype(np.float32)
    X_te     = te_df[feat_cols].values.astype(np.float32)

    groups_rest = train_rest_df['scenario_id'].values
    print(f"  Features: {len(feat_cols)}")

    # ── 하이퍼파라미터 (v14 기준 + 약간 조정) ──────────────────
    lgb_params = dict(
        objective="regression_l1", metric="mae",
        n_estimators=3000, learning_rate=0.03, num_leaves=255,
        min_child_samples=20, feature_fraction=0.8,
        bagging_fraction=0.8, bagging_freq=1,
        lambda_l1=0.1, lambda_l2=0.1, verbose=-1, n_jobs=4
    )
    xgb_params = dict(
        objective="reg:absoluteerror",
        n_estimators=2000, learning_rate=0.03,
        max_depth=7, min_child_weight=5,
        subsample=0.8, colsample_bytree=0.8,
        reg_lambda=1.0, reg_alpha=0.1,
        tree_method="hist", n_jobs=4, verbosity=0
    )
    cb_params = dict(
        loss_function="MAE",
        iterations=2000, learning_rate=0.03,
        depth=8, l2_leaf_reg=3,
        subsample=0.8, colsample_bylevel=0.8,
        random_seed=42, verbose=0,
        thread_count=4, early_stopping_rounds=200
    )

    # ── Phase 1: 5-fold CV ────────────────────────────────────────
    print("\n[3] Phase 1: 5-fold CV (log + raw track, 3모델씩)...")
    N_FOLDS = 5
    gkf = GroupKFold(n_splits=N_FOLDS)

    # OOF 저장 (log track: 3모델, raw track: 3모델)
    oof = {
        'log_lgb': np.zeros(len(X_rest)),
        'log_xgb': np.zeros(len(X_rest)),
        'log_cb':  np.zeros(len(X_rest)),
        'raw_lgb': np.zeros(len(X_rest)),
        'raw_xgb': np.zeros(len(X_rest)),
        'raw_cb':  np.zeros(len(X_rest)),
    }

    fold_stress_approx = []  # 각 fold의 train 일부로 stress 근사

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X_rest, y_rest_r, groups_rest)):
        tf = time.time()
        print(f"\n  Fold {fold+1}/{N_FOLDS}...")
        Xtr, Xva = X_rest[tr_idx], X_rest[va_idx]
        ytr_r, yva_r = y_rest_r[tr_idx], y_rest_r[va_idx]
        ytr_l = y_rest_l[tr_idx]
        yva_l = np.log1p(yva_r)

        # ── Log Track ──────────────────────────────────────────
        # LGB log
        ds_l = lgb.Dataset(Xtr, ytr_l)
        va_l = lgb.Dataset(Xva, yva_l, reference=ds_l)
        m_ll = lgb.train(lgb_params, ds_l, valid_sets=[va_l],
                         callbacks=[lgb.early_stopping(200, verbose=False),
                                    lgb.log_evaluation(500)])
        oof['log_lgb'][va_idx] = np.expm1(m_ll.predict(Xva)).clip(0)

        # XGB log
        m_xl = xgb.XGBRegressor(**xgb_params)
        m_xl.fit(Xtr, ytr_l, eval_set=[(Xva, yva_l)],
                 verbose=False)
        oof['log_xgb'][va_idx] = np.expm1(m_xl.predict(Xva)).clip(0)

        # CatBoost log
        m_cl = cb.CatBoostRegressor(**cb_params)
        m_cl.fit(Xtr, ytr_l, eval_set=(Xva, yva_l), use_best_model=True)
        oof['log_cb'][va_idx] = np.expm1(m_cl.predict(Xva)).clip(0)

        # ── Raw Track ──────────────────────────────────────────
        # LGB raw
        ds_r = lgb.Dataset(Xtr, ytr_r)
        va_r = lgb.Dataset(Xva, yva_r, reference=ds_r)
        m_rl = lgb.train(lgb_params, ds_r, valid_sets=[va_r],
                         callbacks=[lgb.early_stopping(200, verbose=False),
                                    lgb.log_evaluation(500)])
        oof['raw_lgb'][va_idx] = m_rl.predict(Xva).clip(0)

        # XGB raw
        m_xr = xgb.XGBRegressor(**xgb_params)
        m_xr.fit(Xtr, ytr_r, eval_set=[(Xva, yva_r)], verbose=False)
        oof['raw_xgb'][va_idx] = m_xr.predict(Xva).clip(0)

        # CatBoost raw
        m_cr = cb.CatBoostRegressor(**cb_params)
        m_cr.fit(Xtr, ytr_r, eval_set=(Xva, yva_r), use_best_model=True)
        oof['raw_cb'][va_idx] = m_cr.predict(Xva).clip(0)

        # 각 모델 성능
        for key in oof:
            if va_idx[0] in range(len(oof[key])):
                pred_v = oof[key][va_idx]
                if key.startswith('log'):
                    mae_v = np.abs(pred_v - yva_r).mean()
                else:
                    mae_v = np.abs(pred_v - yva_r).mean()
                print(f"    {key}: MAE={mae_v:.4f}")

        print(f"  Fold {fold+1} 완료 [{time.time()-tf:.0f}s]")

    # ── Track 앙상블 (cat-centered: CB=0.5, LGB=0.3, XGB=0.2) ──
    print("\n[4] Track 앙상블 + 블렌드 최적화...")

    def cat_centered(a, b, c):  # CB, LGB, XGB 순서
        return 0.5*a + 0.3*b + 0.2*c

    oof_log = cat_centered(oof['log_cb'], oof['log_lgb'], oof['log_xgb'])
    oof_raw = cat_centered(oof['raw_cb'], oof['raw_lgb'], oof['raw_xgb'])

    # v14 alpha 그리드 탐색 (0.05~0.30)
    print("\n  Alpha 탐색 (log track 앙상블 + raw track 앙상블 블렌드):")
    best_alpha, best_mae = 0.15, 999
    for alpha in [0.05, 0.10, 0.125, 0.15, 0.175, 0.20, 0.25, 0.30]:
        p = (1 - alpha) * oof_log + alpha * oof_raw
        mae = np.abs(p - y_rest_r).mean()
        print(f"    alpha={alpha:.3f}: OOF MAE={mae:.4f}")
        if mae < best_mae:
            best_mae, best_alpha = mae, alpha

    print(f"\n  최적 alpha={best_alpha:.3f}  OOF MAE={best_mae:.4f}")
    oof_blend = (1 - best_alpha) * oof_log + best_alpha * oof_raw
    overall_mae = np.abs(oof_blend - y_rest_r).mean()
    print(f"  전체 OOF blend MAE: {overall_mae:.4f}")

    # 범위별 분석
    print("\n  [OOF 범위별 분석]")
    print(f"  {'범위':10} {'N':7} {'MAE':8} {'bias':8} {'max예측':10}")
    for lo, hi in [(0,5),(5,15),(15,30),(30,60),(60,100),(100,200),(200,1000)]:
        mask = (y_rest_r >= lo) & (y_rest_r < hi)
        if mask.sum() == 0: continue
        b = (oof_blend[mask] - y_rest_r[mask]).mean()
        m = np.abs(oof_blend[mask] - y_rest_r[mask]).mean()
        mp = oof_blend[mask].max()
        print(f"  [{lo:3d}-{hi:4d}] {mask.sum():7,} {m:8.2f} {b:+8.1f} {mp:10.1f}")

    # ── Phase 2: final model on ALL train_rest → stress holdout ──
    print("\n[5] Phase 2: Final model → stress holdout...")
    iters_final = 2000
    stress_preds = {}
    test_preds   = {}

    for track, y_tr, inv_fn in [
        ('log', y_rest_l, lambda x: np.expm1(x).clip(0)),
        ('raw', y_rest_r, lambda x: x.clip(0))
    ]:
        # LGB
        m = lgb.train({**lgb_params, 'n_estimators': iters_final},
                       lgb.Dataset(X_rest, y_tr),
                       callbacks=[lgb.log_evaluation(500)])
        stress_preds[f'{track}_lgb'] = inv_fn(m.predict(X_stress)) if track=='log' else m.predict(X_stress).clip(0)
        test_preds  [f'{track}_lgb'] = inv_fn(m.predict(X_te))     if track=='log' else m.predict(X_te).clip(0)

        # XGB
        m = xgb.XGBRegressor(**{**xgb_params, 'n_estimators': iters_final})
        m.fit(X_rest, y_tr, verbose=False)
        stress_preds[f'{track}_xgb'] = inv_fn(m.predict(X_stress)) if track=='log' else m.predict(X_stress).clip(0)
        test_preds  [f'{track}_xgb'] = inv_fn(m.predict(X_te))     if track=='log' else m.predict(X_te).clip(0)

        # CatBoost (early stopping 없음, full iterations)
        m = cb.CatBoostRegressor(**{**cb_params, 'early_stopping_rounds': None, 'iterations': iters_final})
        m.fit(X_rest, y_tr)
        stress_preds[f'{track}_cb'] = inv_fn(m.predict(X_stress)) if track=='log' else m.predict(X_stress).clip(0)
        test_preds  [f'{track}_cb'] = inv_fn(m.predict(X_te))     if track=='log' else m.predict(X_te).clip(0)

        print(f"  {track} track done")

    # cat-centered ensemble
    stress_log_ens = cat_centered(stress_preds['log_cb'], stress_preds['log_lgb'], stress_preds['log_xgb'])
    stress_raw_ens = cat_centered(stress_preds['raw_cb'], stress_preds['raw_lgb'], stress_preds['raw_xgb'])
    test_log_ens   = cat_centered(test_preds['log_cb'],   test_preds['log_lgb'],   test_preds['log_xgb'])
    test_raw_ens   = cat_centered(test_preds['raw_cb'],   test_preds['raw_lgb'],   test_preds['raw_xgb'])

    stress_final = (1 - best_alpha) * stress_log_ens + best_alpha * stress_raw_ens
    test_final   = (1 - best_alpha) * test_log_ens   + best_alpha * test_raw_ens

    raw_stress_mae = np.abs(stress_final - y_stress).mean()
    print(f"\n  Stress holdout MAE (raw): {raw_stress_mae:.4f}")
    print(f"  Test: mean={test_final.mean():.2f}  max={test_final.max():.2f}  p99={np.percentile(test_final,99):.2f}")

    # ── 저장 ──────────────────────────────────────────────────────
    np.save(OUTPUT_DIR / "oof_v18.npy",         oof_blend)
    np.save(OUTPUT_DIR / "stress_pred_v18.npy", stress_final)
    np.save(OUTPUT_DIR / "test_v18.npy",        test_final)

    # ── 공식 지표 (local_validation_metrics.py) ───────────────────
    print("\n[6] 공식 지표 산출...")
    train_layout_csv = str(TMP_DIR / "train_layout.csv")
    test_layout_csv  = str(TMP_DIR / "test_layout.csv")
    stress_scen_csv  = str(BASE / "stress_scenario_ids.csv")

    pred_rest = pd.DataFrame({
        'scenario_id':   tr_df['scenario_id'].values,
        'scenario_step': tr_df.groupby('scenario_id').cumcount().values + 1,
        'y_true_raw':    y_rest_r,
        'pred_raw':      oof_blend,
    })
    pred_rest.to_csv(str(TMP_DIR / "pred_v18_rest.csv"), index=False)

    st_tmp = st_df.copy()
    st_tmp['scenario_step'] = st_tmp.groupby('scenario_id').cumcount().values + 1
    pred_stress = pd.DataFrame({
        'scenario_id':   train_stress_df['scenario_id'].values,
        'scenario_step': st_tmp['scenario_step'].values,
        'y_true_raw':    y_stress,
        'pred_raw':      stress_final,
    })
    pred_stress.to_csv(str(TMP_DIR / "pred_v18_stress.csv"), index=False)

    def run_val(pred_csv, label):
        cmd = ['python3', str(VAL_SCRIPT),
               '--preds', pred_csv,
               '--stress-scenarios', stress_scen_csv,
               '--train-layout', train_layout_csv,
               '--test-layout',  test_layout_csv]
        ret = subprocess.run(cmd, capture_output=True, text=True)
        if ret.returncode != 0:
            print(f"  ✗ {label}: {ret.stderr[:80]}")
            return {}
        return json.loads(ret.stdout)

    res_rest   = run_val(str(TMP_DIR / "pred_v18_rest.csv"),   "train_rest OOF")
    res_stress = run_val(str(TMP_DIR / "pred_v18_stress.csv"), "stress holdout")

    # ── 제출 파일 생성 ─────────────────────────────────────────────
    te_id = te_df["ID"].values
    id_map = dict(zip(te_id, test_final))
    final_preds = [max(0, id_map.get(rid, 0)) for rid in sample["ID"]]
    sample["avg_delay_minutes_next_30m"] = final_preds

    stress_m = res_stress.get("stress_mae", raw_stress_mae)
    est_lb = stress_m * 0.9527
    lb_tag = f"{est_lb:.2f}".replace(".", "_")
    out_csv = OUTPUT_DIR / f"submission_v18_lb{lb_tag}.csv"
    sample.to_csv(out_csv, index=False)

    elapsed = (time.time()-t0)/60
    print(f"\n{'='*62}")
    print(f"  V18 완료  ({elapsed:.1f}분)")
    print(f"{'='*62}")

    def fmt(d, k, dec=4): return f"{d.get(k,float('nan')):.{dec}f}" if d else "N/A"

    # ── 가이드 지표 최종 보고 (v14 비교) ─────────────────────────
    print("\n┌─────────────────────────────────────────────────────────┐")
    print("│   V18 vs V14 비교 (가이드 §5 준수 지표)                 │")
    print("├─────────────┬──────────┬──────────┬───────────────────────┤")
    print(f"│ 지표          │   V14     │   V18     │ 개선폭               │")
    print("├─────────────┼──────────┼──────────┼───────────────────────┤")

    def delta(v14, v18_str):
        try:
            v18 = float(v18_str)
            d = v18 - v14
            return f"{d:+.4f}"
        except: return "   -   "

    metrics = [
        ("stress_mae",  10.6259, res_stress),
        ("hybrid_mae",   8.2658, res_rest),
        ("overall_mae",  None,   res_rest),
        ("q95_mae",      None,   res_rest),
        ("pred_max",     138.3,  res_rest),
    ]
    for name, v14_val, res in metrics:
        v18_val = fmt(res, name)
        v14_str = f"{v14_val:.4f}" if v14_val else "   -  "
        dlt = delta(v14_val, v18_val) if v14_val else "   -  "
        print(f"│ {name:13}│{v14_str:>10}│{v18_val:>10}│{dlt:>23}│")

    print("├─────────────┼──────────┼──────────┼───────────────────────┤")
    print(f"│ 예상 LB      │ 10.1402  │{est_lb:>10.4f}│{est_lb-10.1402:>+23.4f}│")
    print("└─────────────┴──────────┴──────────┴───────────────────────┘")

    summary = {
        "model": "v18_v14structure",
        "elapsed_min": round(elapsed, 2),
        "alpha": best_alpha,
        "overall_mae_oof": res_rest.get("overall_mae"),
        "stress_mae_holdout": res_stress.get("stress_mae"),
        "hybrid_mae_oof": res_rest.get("hybrid_mae"),
        "est_lb": est_lb,
        "vs_v14_stress_delta": stress_m - 10.6259,
    }
    (OUTPUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\n  예상 LB: ~{est_lb:.2f}")
    print(f"  테스트 예측: mean={np.mean(final_preds):.2f}  max={max(final_preds):.2f}")


if __name__ == "__main__":
    main()
