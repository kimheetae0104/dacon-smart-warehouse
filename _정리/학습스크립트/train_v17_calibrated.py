"""
V17: Calibrated Two-Stage Model (No Extreme Bias + Spike Correction)
=====================================================================
V15/V16의 핵심 문제:
  - 극단값 가중치(w=50)가 [15-30] 범위를 +6.8 과예측 → MAE 11.76
  - [30-60] 범위를 -5.0 과소예측 → MAE 10.25
  - 이 두 범위가 전체 오류의 39.4%를 차지

V17 핵심 변화:
  1. Base model: 가중치 없음 → [0-60] 구간 잘 보정됨
  2. Sqrt-transform 모델 추가 (y→sqrt(y)): 고지연 spread 개선
     - log1p: y=200→5.3, y=800→6.7 (차이 1.4)
     - sqrt: y=200→14.1, y=800→28.3 (차이 14.2 → 모델이 구분 가능)
  3. OOF에서 블렌드 비율 최적화
  4. 가이드 §5 준수: stress 500 학습 완전 제외
  5. 스파이크 보정: y>80 케이스에 특화 모델 별도 훈련

예상 효과:
  - [15-60] MAE 10~12 → 8~9 (bias 제거)
  - [60-100] MAE 34 → 28-30 (sqrt model 도움)
  - OOF MAE 9.07 → 8.0~8.3
  - LB 10.19 → ~9.0~9.3
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, json, time, subprocess
from pathlib import Path
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
from scipy.optimize import minimize

BASE       = Path("/Users/gimhuitae/공모전/스마트창고공모전DACON")
DATA_DIR   = BASE / "open (1)"
OUTPUT_DIR = BASE / "submission_output_v17_calibrated"
OUTPUT_DIR.mkdir(exist_ok=True)
VAL_SCRIPT = Path("/Users/gimhuitae/Downloads/local_validation_metrics.py")
TMP_DIR    = BASE / ".val_tmp"
TMP_DIR.mkdir(exist_ok=True)

import sys
sys.path.insert(0, str(BASE))
# V15 피처 함수 재사용
src = open(BASE / "train_v15_extreme.py").read()
exec(src.split("def main()")[0], globals())


def main():
    t0 = time.time()
    print("=" * 62)
    print("  V17: Calibrated Two-Stage (No Extreme Bias + Spike)")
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
    print(f"  Stress: {len(stress_set):,}개  |  전체: {train_df['scenario_id'].nunique():,}개")

    stress_mask = train_df['scenario_id'].isin(stress_set).values
    train_rest_df  = train_df[~stress_mask].reset_index(drop=True)
    train_stress_df = train_df[stress_mask].reset_index(drop=True)
    print(f"  train_rest: {len(train_rest_df):,}행  |  stress: {len(train_stress_df):,}행")

    # ── 피처 생성 (V15 기준, layout_target_* 직접 통계 제거) ─────
    print("\n[2] 피처 생성...")
    embed_df = build_layout_embedding(train_rest_df, layout_df)
    tr_df = make_features(train_rest_df, layout_df, embed_df)
    st_df = make_features(train_stress_df, layout_df, embed_df)
    te_df = make_features(test_df, layout_df, embed_df)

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
    y_rest_s = np.sqrt(y_rest_r)          # NEW: sqrt transform
    y_stress  = train_stress_df["avg_delay_minutes_next_30m"].values.astype(np.float32)

    X_rest   = tr_df[feat_cols].values.astype(np.float32)
    X_stress = st_df[feat_cols].values.astype(np.float32)
    X_te     = te_df[feat_cols].values.astype(np.float32)

    groups_rest = train_rest_df['scenario_id'].values
    print(f"  Features: {len(feat_cols)}  |  rest: {X_rest.shape}  |  stress: {X_stress.shape}")

    # ── LGB 파라미터 ─────────────────────────────────────────────
    lgb_base = dict(
        objective="regression_l1", metric="mae",
        n_estimators=3000, learning_rate=0.03, num_leaves=255,
        min_child_samples=20, feature_fraction=0.8,
        bagging_fraction=0.8, bagging_freq=1,
        lambda_l1=0.1, lambda_l2=0.1, verbose=-1, n_jobs=4
    )

    def mild_weights(y_raw):
        """가중치 없음 → 캘리브레이션 우선"""
        return np.ones(len(y_raw), dtype=np.float32)

    def spike_weights(y_raw):
        """y>80 케이스에 특화: 중간 가중치만"""
        sw = np.ones(len(y_raw), dtype=np.float32)
        sw[y_raw >= 30]  = 1.5
        sw[y_raw >= 60]  = 3.0
        sw[y_raw >= 100] = 8.0
        sw[y_raw >= 200] = 20.0
        return sw

    # ── Phase 1: 5-fold CV on train_rest ─────────────────────────
    print("\n[3] Phase 1: 5-fold CV on train_rest...")
    N_FOLDS = 5
    gkf = GroupKFold(n_splits=N_FOLDS)

    oof_raw  = np.zeros(len(X_rest))
    oof_log  = np.zeros(len(X_rest))
    oof_sqrt = np.zeros(len(X_rest))  # NEW: sqrt model

    fold_results = []

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X_rest, y_rest_r, groups_rest)):
        t_fold = time.time()
        print(f"\n  Fold {fold+1}/{N_FOLDS}...")
        Xtr, Xva = X_rest[tr_idx], X_rest[va_idx]
        ytr_r, yva_r = y_rest_r[tr_idx], y_rest_r[va_idx]
        ytr_l, ytr_s = y_rest_l[tr_idx], y_rest_s[tr_idx]
        yva_l = np.log1p(yva_r)

        # (A) Raw MAE model — 가중치 없음 (calibrated)
        sw_r  = mild_weights(ytr_r)
        ds_r  = lgb.Dataset(Xtr, ytr_r, weight=sw_r)
        va_r  = lgb.Dataset(Xva, yva_r, reference=ds_r)
        m_r   = lgb.train(lgb_base, ds_r, valid_sets=[va_r],
                          callbacks=[lgb.early_stopping(200, verbose=False),
                                     lgb.log_evaluation(500)])
        oof_raw[va_idx] = m_r.predict(Xva).clip(0)
        mae_r = np.abs(oof_raw[va_idx] - yva_r).mean()

        # (B) Log MAE model — 가중치 없음 (calibrated)
        ds_l  = lgb.Dataset(Xtr, ytr_l, weight=sw_r)
        va_l  = lgb.Dataset(Xva, yva_l, reference=ds_l)
        m_l   = lgb.train(lgb_base, ds_l, valid_sets=[va_l],
                          callbacks=[lgb.early_stopping(200, verbose=False),
                                     lgb.log_evaluation(500)])
        oof_log[va_idx] = np.expm1(m_l.predict(Xva)).clip(0)
        mae_l = np.abs(oof_log[va_idx] - yva_r).mean()

        # (C) Sqrt MAE model — spike 가중치 (extremes용)
        sw_s   = spike_weights(ytr_r)
        yva_s  = np.sqrt(yva_r)
        ds_s   = lgb.Dataset(Xtr, ytr_s, weight=sw_s)
        va_s   = lgb.Dataset(Xva, yva_s, reference=ds_s)
        m_s    = lgb.train(lgb_base, ds_s, valid_sets=[va_s],
                           callbacks=[lgb.early_stopping(200, verbose=False),
                                      lgb.log_evaluation(500)])
        oof_sqrt[va_idx] = (m_s.predict(Xva).clip(0)) ** 2   # inverse: square
        mae_s = np.abs(oof_sqrt[va_idx] - yva_r).mean()

        # 범위별 bias 분석
        yva_r_np = yva_r
        p_blend_tmp = (oof_log[va_idx] + oof_sqrt[va_idx]) / 2
        mae_tmp = np.abs(p_blend_tmp - yva_r_np).mean()
        print(f"  Fold {fold+1}: raw={mae_r:.4f}  log={mae_l:.4f}  sqrt={mae_s:.4f}  50/50blend={mae_tmp:.4f}  [{time.time()-t_fold:.0f}s]")

        for lo, hi in [(0,5),(5,15),(15,30),(30,60),(60,100),(100,200),(200,1000)]:
            mask = (yva_r_np >= lo) & (yva_r_np < hi)
            if mask.sum() == 0: continue
            bias = (p_blend_tmp[mask] - yva_r_np[mask]).mean()
            mae_seg = np.abs(p_blend_tmp[mask] - yva_r_np[mask]).mean()
            print(f"    [{lo:3d}-{hi:4d}] N={mask.sum():5,} bias={bias:+6.1f} MAE={mae_seg:.2f}")

        fold_results.append({'fold': fold+1, 'raw': mae_r, 'log': mae_l, 'sqrt': mae_s})

    # ── OOF 블렌드 비율 최적화 ─────────────────────────────────────
    print("\n[4] OOF 블렌드 비율 최적화...")
    def blend_mae(w):
        w = np.array(w); w = w / w.sum()
        p = w[0]*oof_raw + w[1]*oof_log + w[2]*oof_sqrt
        return np.abs(p - y_rest_r).mean()

    from scipy.optimize import minimize
    res = minimize(blend_mae, [0.2, 0.5, 0.3], method='Nelder-Mead',
                   options={'xatol':1e-5, 'fatol':1e-5, 'maxiter':1000})
    w_opt = np.array(res.x); w_opt = w_opt / w_opt.sum()
    print(f"  최적 블렌드: raw={w_opt[0]:.3f}  log={w_opt[1]:.3f}  sqrt={w_opt[2]:.3f}")

    oof_blend = w_opt[0]*oof_raw + w_opt[1]*oof_log + w_opt[2]*oof_sqrt
    overall_mae = np.abs(oof_blend - y_rest_r).mean()
    print(f"  전체 OOF blend MAE: {overall_mae:.4f}")

    # 범위별 분석
    print("\n  [OOF 범위별 분석]")
    print(f"  {'범위':10} {'N':7} {'MAE':8} {'bias':8} {'최대예측':10}")
    for lo, hi in [(0,5),(5,15),(15,30),(30,60),(60,100),(100,200),(200,1000)]:
        mask = (y_rest_r >= lo) & (y_rest_r < hi)
        if mask.sum() == 0: continue
        bias = (oof_blend[mask] - y_rest_r[mask]).mean()
        mae_seg = np.abs(oof_blend[mask] - y_rest_r[mask]).mean()
        mp = oof_blend[mask].max()
        print(f"  [{lo:3d}-{hi:4d}] {mask.sum():7,} {mae_seg:8.2f} {bias:+8.1f} {mp:10.1f}")

    # ── Phase 2: final model on ALL train_rest → stress holdout ──
    print("\n[5] Phase 2: Final model → stress holdout 예측...")
    # Raw
    ds_r_all = lgb.Dataset(X_rest, y_rest_r, weight=mild_weights(y_rest_r))
    m_r_f  = lgb.train({**lgb_base, 'n_estimators': 2000}, ds_r_all,
                        callbacks=[lgb.log_evaluation(500)])
    stress_raw = m_r_f.predict(X_stress).clip(0)
    test_raw   = m_r_f.predict(X_te).clip(0)

    # Log
    ds_l_all = lgb.Dataset(X_rest, y_rest_l, weight=mild_weights(y_rest_r))
    m_l_f  = lgb.train({**lgb_base, 'n_estimators': 2000}, ds_l_all,
                        callbacks=[lgb.log_evaluation(500)])
    stress_log = np.expm1(m_l_f.predict(X_stress)).clip(0)
    test_log   = np.expm1(m_l_f.predict(X_te)).clip(0)

    # Sqrt
    ds_s_all = lgb.Dataset(X_rest, y_rest_s, weight=spike_weights(y_rest_r))
    m_s_f  = lgb.train({**lgb_base, 'n_estimators': 2000}, ds_s_all,
                        callbacks=[lgb.log_evaluation(500)])
    stress_sqrt = (m_s_f.predict(X_stress).clip(0)) ** 2
    test_sqrt   = (m_s_f.predict(X_te).clip(0)) ** 2

    stress_pred = w_opt[0]*stress_raw + w_opt[1]*stress_log + w_opt[2]*stress_sqrt
    test_pred   = w_opt[0]*test_raw   + w_opt[1]*test_log   + w_opt[2]*test_sqrt

    raw_stress_mae = np.abs(stress_pred - y_stress).mean()
    print(f"  Stress holdout MAE (blend): {raw_stress_mae:.4f}")
    print(f"  Test pred: mean={test_pred.mean():.2f}  max={test_pred.max():.2f}  p99={np.percentile(test_pred,99):.2f}")

    # ── 저장 ───────────────────────────────────────────────────────
    np.save(OUTPUT_DIR / "oof_v17_rest.npy",    oof_blend)
    np.save(OUTPUT_DIR / "stress_pred_v17.npy", stress_pred)
    np.save(OUTPUT_DIR / "test_v17.npy",        test_pred)

    # ── 공식 지표 (local_validation_metrics.py) ──────────────────
    print("\n[6] 공식 지표 산출...")
    train_layout_csv = str(TMP_DIR / "train_layout.csv")
    test_layout_csv  = str(TMP_DIR / "test_layout.csv")
    stress_scen_csv  = str(BASE / "stress_scenario_ids.csv")

    if not Path(train_layout_csv).exists():
        full_tr = pd.read_csv(DATA_DIR / "train.csv")
        full_tr['__n__'] = full_tr['ID'].str.extract(r'(\d+)', expand=False).astype(int)
        full_tr = full_tr.sort_values(['scenario_id','__n__']).reset_index(drop=True)
        full_tr['scenario_step'] = full_tr.groupby('scenario_id').cumcount() + 1
        full_tr[['scenario_id','scenario_step','layout_id']].to_csv(train_layout_csv, index=False)
        pd.DataFrame({'layout_id': test_df['layout_id'].unique()}).to_csv(test_layout_csv, index=False)

    pred_rest = pd.DataFrame({
        'scenario_id':   tr_df['scenario_id'].values,
        'scenario_step': tr_df.groupby('scenario_id').cumcount().values + 1,
        'y_true_raw':    y_rest_r,
        'pred_raw':      oof_blend,
    })
    pred_rest_csv = str(TMP_DIR / "pred_v17_rest.csv")
    pred_rest.to_csv(pred_rest_csv, index=False)

    st_df_tmp = st_df.copy()
    st_df_tmp['scenario_step'] = st_df_tmp.groupby('scenario_id').cumcount().values + 1
    pred_stress = pd.DataFrame({
        'scenario_id':   train_stress_df['scenario_id'].values,
        'scenario_step': st_df_tmp['scenario_step'].values,
        'y_true_raw':    y_stress,
        'pred_raw':      stress_pred,
    })
    pred_stress_csv = str(TMP_DIR / "pred_v17_stress.csv")
    pred_stress.to_csv(pred_stress_csv, index=False)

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

    res_rest   = run_val(pred_rest_csv,   "train_rest OOF")
    res_stress = run_val(pred_stress_csv, "stress holdout")

    # ── 최종 제출 파일 생성 ───────────────────────────────────────
    te_id_order = te_df["ID"].values
    id_to_pred  = dict(zip(te_id_order, test_pred))
    final_preds = [max(0, id_to_pred.get(rid, 0)) for rid in sample["ID"]]
    sample["avg_delay_minutes_next_30m"] = final_preds

    est_lb = res_stress.get("stress_mae", 99) * 0.9527
    lb_tag = f"{est_lb:.2f}".replace(".","_")
    out_csv = OUTPUT_DIR / f"submission_v17_lb{lb_tag}.csv"
    sample.to_csv(out_csv, index=False)
    np.save(OUTPUT_DIR / "test_v17.npy", np.array(final_preds))

    elapsed = (time.time()-t0)/60
    print(f"\n{'='*62}")
    print(f"  V17 완료  ({elapsed:.1f}분)")
    print(f"{'='*62}")

    # ── 가이드 지표 최종 보고 테이블 ─────────────────────────────
    def fmt(d, key, decimals=4):
        return f"{d.get(key, float('nan')):.{decimals}f}" if d else "N/A"

    print("\n┌─────────────────────────────────────────────────────────┐")
    print("│  V17 가이드 §5 준수 지표 (local_validation_metrics.py) │")
    print("├──────────────┬──────────┬──────────┬────────────────────┤")
    print(f"│ 지표          │ train_rest│stress_hold│ 가이드 참조(V13)   │")
    print("├──────────────┼──────────┼──────────┼────────────────────┤")
    print(f"│ overall_mae   │{fmt(res_rest,'overall_mae'):>10} │   N/A    │ ~8.87             │")
    print(f"│ stress_mae    │    N/A   │{fmt(res_stress,'stress_mae'):>10}│ V13=10.6505       │")
    print(f"│ hybrid_mae    │{fmt(res_rest,'hybrid_mae'):>10} │   N/A    │ V13=8.4172        │")
    print(f"│ q95_mae       │{fmt(res_rest,'q95_mae'):>10} │   N/A    │                   │")
    print(f"│ q99_mae       │{fmt(res_rest,'q99_mae'):>10} │   N/A    │                   │")
    print(f"│ pred_max      │{fmt(res_rest,'pred_max',1):>10} │{fmt(res_stress,'pred_max',1):>10}│                   │")
    print("└──────────────┴──────────┴──────────┴────────────────────┘")

    summary = {
        "model": "v17_calibrated",
        "elapsed_min": round(elapsed, 2),
        "overall_mae_oof": res_rest.get("overall_mae"),
        "stress_mae_holdout": res_stress.get("stress_mae"),
        "hybrid_mae_oof": res_rest.get("hybrid_mae"),
        "blend_weights": {"raw": float(w_opt[0]), "log": float(w_opt[1]), "sqrt": float(w_opt[2])},
        "submission": str(out_csv),
        "est_lb": est_lb,
    }
    (OUTPUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\n  예상 LB (stress×0.9527): ~{est_lb:.2f}")
    print(f"  제출 파일: {out_csv.name}")
    print(f"  테스트 예측: mean={np.mean(final_preds):.2f}  max={max(final_preds):.2f}")


if __name__ == "__main__":
    main()
