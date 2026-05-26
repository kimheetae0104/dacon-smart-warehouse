"""
V16: Proper Stress Holdout Training
=====================================
가이드 §5 조건 완전 충족:
  - stress 500개 시나리오 학습에서 완전 제외
  - 나머지 9500개 시나리오로 5-fold CV (overall MAE, hybrid MAE용)
  - 9500개 전체로 final 모델 학습 → stress 500개 예측 (진짜 stress MAE)
  - local_validation_metrics.py 로 공식 지표 산출

V15 피처 + 극단값 가중치 유지
빠른 실행: LGB only, 3000iter, 학습률 0.03
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, json, time, subprocess
from pathlib import Path
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

BASE       = Path("/Users/gimhuitae/공모전/스마트창고공모전DACON")
DATA_DIR   = BASE / "open (1)"
OUTPUT_DIR = BASE / "submission_output_v16_stress_holdout"
OUTPUT_DIR.mkdir(exist_ok=True)
VAL_SCRIPT = Path("/Users/gimhuitae/Downloads/local_validation_metrics.py")
TMP_DIR    = BASE / ".val_tmp"
TMP_DIR.mkdir(exist_ok=True)

import sys
sys.path.insert(0, str(BASE))
# V15 피처 함수 재사용
src = open(BASE/"train_v15_extreme.py").read()
exec(src.split("def main()")[0], globals())


def main():
    t0 = time.time()
    print("=" * 60)
    print("  V16 Proper Stress Holdout Training")
    print("  가이드 §5: stress 500 시나리오 학습 완전 제외")
    print("=" * 60)

    # ── 데이터 로드 ─────────────────────────────────────────
    print("\n[1] 데이터 로드 중...")
    train_df  = pd.read_csv(DATA_DIR / "train.csv")
    test_df   = pd.read_csv(DATA_DIR / "test.csv")
    layout_df = pd.read_csv(DATA_DIR / "layout_info.csv")
    sample    = pd.read_csv(DATA_DIR / "sample_submission.csv")

    # stress scenario 로드
    stress_ids = pd.read_csv(BASE / "stress_scenario_ids.csv")['scenario_id'].values
    stress_set = set(stress_ids)
    print(f"  Stress 시나리오: {len(stress_set):,}개")

    stress_mask_train = train_df['scenario_id'].isin(stress_set).values
    train_rest_df = train_df[~stress_mask_train].reset_index(drop=True)
    train_stress_df = train_df[stress_mask_train].reset_index(drop=True)
    print(f"  Train rest:   {len(train_rest_df):,}행 ({train_rest_df['scenario_id'].nunique():,}개 시나리오)")
    print(f"  Stress hold:  {len(train_stress_df):,}행 ({train_stress_df['scenario_id'].nunique():,}개 시나리오)")

    # ── 피처 생성 ────────────────────────────────────────────
    print("\n[2] 피처 생성 중 (V15 기준)...")
    # embed_df를 train_rest로만 구성 (stress 미포함)
    embed_df = build_layout_embedding(train_rest_df, layout_df)
    tr_df    = make_features(train_rest_df,  layout_df, embed_df)
    st_df    = make_features(train_stress_df, layout_df, embed_df)
    te_df    = make_features(test_df,         layout_df, embed_df)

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
        tr_df[col] = tr_df[col].fillna(med)
        st_df[col] = st_df[col].fillna(med)
        te_df[col] = te_df[col].fillna(med)

    X_rest   = tr_df[feat_cols].values.astype(np.float32)
    y_rest_r = tr_df["avg_delay_minutes_next_30m"].values.astype(np.float32)
    y_rest_l = np.log1p(y_rest_r)
    X_stress = st_df[feat_cols].values.astype(np.float32)
    y_stress = train_stress_df["avg_delay_minutes_next_30m"].values.astype(np.float32)
    X_te     = te_df[feat_cols].values.astype(np.float32)
    groups_rest = tr_df["scenario_id"].values

    print(f"  Features: {len(feat_cols)}")
    print(f"  Train rest: {X_rest.shape}  Stress: {X_stress.shape}  Test: {X_te.shape}")

    # ── 모델 파라미터 (빠른 실행) ────────────────────────────
    lgb_params = dict(
        objective="regression_l1", metric="mae",
        n_estimators=3000, learning_rate=0.03, num_leaves=255,
        min_child_samples=20, feature_fraction=0.8,
        bagging_fraction=0.8, bagging_freq=1,
        lambda_l1=0.1, lambda_l2=0.1, verbose=-1, n_jobs=6
    )

    def extreme_weights(y, raw=True):
        sw = np.ones(len(y), dtype=np.float32)
        if raw:
            sw[y >= 20]  = 2.0
            sw[y >= 60]  = 6.0
            sw[y >= 100] = 20.0
            sw[y >= 200] = 50.0
        else:  # log space
            sw[y >= np.log1p(20)]  = 1.5
            sw[y >= np.log1p(60)]  = 4.0
            sw[y >= np.log1p(100)] = 10.0
            sw[y >= np.log1p(200)] = 25.0
        return sw

    # ── Phase 1: 5-fold CV on train_rest (overall/hybrid MAE용) ─
    print("\n[3] Phase 1: 5-fold CV on train_rest (overall/hybrid MAE)...")
    N_FOLDS = 5
    gkf = GroupKFold(n_splits=N_FOLDS)
    oof_raw  = np.zeros(len(X_rest))
    oof_log  = np.zeros(len(X_rest))

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X_rest, y_rest_r, groups_rest)):
        print(f"\n  Fold {fold+1}/{N_FOLDS} (rest CV)...")
        Xtr, Xva = X_rest[tr_idx], X_rest[va_idx]
        ytr_r, yva_r = y_rest_r[tr_idx], y_rest_r[va_idx]
        ytr_l = y_rest_l[tr_idx]; yva_l = np.log1p(yva_r)

        sw_r = extreme_weights(ytr_r, raw=True)
        sw_l = extreme_weights(ytr_l, raw=False)

        # Raw MAE
        ds = lgb.Dataset(Xtr, ytr_r, weight=sw_r)
        va = lgb.Dataset(Xva, yva_r, reference=ds)
        m  = lgb.train(lgb_params, ds, valid_sets=[va],
                       callbacks=[lgb.early_stopping(200, verbose=False),
                                  lgb.log_evaluation(500)])
        oof_raw[va_idx] = m.predict(Xva).clip(0)
        fold_mae_r = np.abs(oof_raw[va_idx] - yva_r).mean()

        # Log MAE
        ds_l = lgb.Dataset(Xtr, ytr_l, weight=sw_l)
        va_l = lgb.Dataset(Xva, yva_l, reference=ds_l)
        m_l  = lgb.train(lgb_params, ds_l, valid_sets=[va_l],
                         callbacks=[lgb.early_stopping(200, verbose=False),
                                    lgb.log_evaluation(500)])
        oof_log[va_idx] = np.expm1(m_l.predict(Xva)).clip(0)
        fold_mae_l = np.abs(oof_log[va_idx] - yva_r).mean()

        # Blend: 0.7×log + 0.3×raw (V13 스타일)
        oof_blend = 0.7 * oof_log[va_idx] + 0.3 * oof_raw[va_idx]
        fold_mae_b = np.abs(oof_blend - yva_r).mean()
        print(f"  Fold {fold+1}: raw={fold_mae_r:.4f}  log={fold_mae_l:.4f}  blend={fold_mae_b:.4f}")

    oof_blend_all = 0.7 * oof_log + 0.3 * oof_raw
    overall_mae = np.abs(oof_blend_all - y_rest_r).mean()
    print(f"\n  전체 OOF blend MAE (train_rest): {overall_mae:.4f}")

    # ── Phase 2: final model on ALL train_rest → stress holdout prediction ─
    print("\n[4] Phase 2: Final model on ALL train_rest → stress holdout 예측...")
    sw_r_all = extreme_weights(y_rest_r, raw=True)
    sw_l_all = extreme_weights(y_rest_l, raw=False)

    # Raw
    ds_final = lgb.Dataset(X_rest, y_rest_r, weight=sw_r_all)
    m_final_r = lgb.train({**lgb_params, 'n_estimators': 2000}, ds_final,
                           callbacks=[lgb.log_evaluation(500)])
    stress_pred_raw = m_final_r.predict(X_stress).clip(0)
    test_pred_raw   = m_final_r.predict(X_te).clip(0)

    # Log
    ds_final_l = lgb.Dataset(X_rest, y_rest_l, weight=sw_l_all)
    m_final_l  = lgb.train({**lgb_params, 'n_estimators': 2000}, ds_final_l,
                             callbacks=[lgb.log_evaluation(500)])
    stress_pred_log = np.expm1(m_final_l.predict(X_stress)).clip(0)
    test_pred_log   = np.expm1(m_final_l.predict(X_te)).clip(0)

    # Blend
    stress_pred = 0.7 * stress_pred_log + 0.3 * stress_pred_raw
    test_pred   = 0.7 * test_pred_log   + 0.3 * test_pred_raw

    raw_stress_mae = np.abs(stress_pred - y_stress).mean()
    print(f"  Stress holdout MAE (raw blend): {raw_stress_mae:.4f}")

    # ── OOF 파일 저장 (train_rest만) ────────────────────────
    np.save(OUTPUT_DIR / "oof_v16_rest.npy",     oof_blend_all)
    np.save(OUTPUT_DIR / "stress_pred_v16.npy",  stress_pred)
    np.save(OUTPUT_DIR / "test_v16.npy",         test_pred)

    # ── 공식 지표 평가 (local_validation_metrics.py) ────────
    print("\n[5] local_validation_metrics.py 로 공식 지표 산출...")

    # train_rest 정렬
    tr_df_sorted = tr_df.copy()
    tr_df_sorted['__n2__'] = tr_df_sorted['ID'].str.extract(r'(\d+)', expand=False).astype(int)
    tr_df_sorted = tr_df_sorted.sort_values(['scenario_id','__n2__']).reset_index(drop=True)
    tr_df_sorted['scenario_step'] = tr_df_sorted.groupby('scenario_id').cumcount() + 1
    # OOF도 같은 순서로
    # (make_features 출력이 이미 sorted 이므로 직접 사용)

    # [A] overall/hybrid용: train_rest OOF
    pred_rest = pd.DataFrame({
        'scenario_id':   tr_df['scenario_id'].values,
        'scenario_step': tr_df.groupby('scenario_id').cumcount().values + 1,
        'y_true_raw':    y_rest_r,
        'pred_raw':      oof_blend_all,
    })
    pred_rest_csv = str(TMP_DIR / "pred_v16_rest.csv")
    pred_rest.to_csv(pred_rest_csv, index=False)

    # [B] stress holdout
    st_df_tmp = st_df.copy()
    st_df_tmp['scenario_step'] = st_df_tmp.groupby('scenario_id').cumcount().values + 1
    pred_stress = pd.DataFrame({
        'scenario_id':   train_stress_df['scenario_id'].values,
        'scenario_step': st_df_tmp['scenario_step'].values,
        'y_true_raw':    y_stress,
        'pred_raw':      stress_pred,
    })
    pred_stress_csv = str(TMP_DIR / "pred_v16_stress.csv")
    pred_stress.to_csv(pred_stress_csv, index=False)

    # [C] combined (overall 전체 평가용)
    pred_all = pd.concat([pred_rest, pred_stress], ignore_index=True)
    pred_all_csv = str(TMP_DIR / "pred_v16_all.csv")
    pred_all.to_csv(pred_all_csv, index=False)

    # train_layout, test_layout (이미 생성됨)
    train_layout_csv = str(TMP_DIR / "train_layout.csv")
    test_layout_csv  = str(TMP_DIR / "test_layout.csv")

    # train_layout이 없으면 생성
    if not Path(train_layout_csv).exists():
        full_tr = pd.read_csv(DATA_DIR / "train.csv")
        full_tr['__n__'] = full_tr['ID'].str.extract(r'(\d+)', expand=False).astype(int)
        full_tr = full_tr.sort_values(['scenario_id','__n__']).reset_index(drop=True)
        full_tr['scenario_step'] = full_tr.groupby('scenario_id').cumcount() + 1
        full_tr[['scenario_id','scenario_step','layout_id']].to_csv(train_layout_csv, index=False)
        pd.DataFrame({'layout_id': test_df['layout_id'].unique()}).to_csv(test_layout_csv, index=False)

    def run_script(pred_csv, label):
        cmd = ['python3', str(VAL_SCRIPT),
               '--preds', pred_csv,
               '--stress-scenarios', str(BASE / "stress_scenario_ids.csv"),
               '--train-layout', train_layout_csv,
               '--test-layout',  test_layout_csv]
        ret = subprocess.run(cmd, capture_output=True, text=True)
        if ret.returncode != 0:
            print(f"  ✗ {label}: {ret.stderr.strip()[:100]}")
            return {}
        return json.loads(ret.stdout)

    res_rest   = run_script(pred_rest_csv,   "train_rest OOF")
    res_stress = run_script(pred_stress_csv, "stress holdout")
    res_all    = run_script(pred_all_csv,    "combined all")

    # ── 결과 출력 ────────────────────────────────────────────
    elapsed = (time.time() - t0) / 60
    print()
    print("=" * 65)
    print("  V16 공식 지표 결과 (local_validation_metrics.py)")
    print("=" * 65)
    print(f"  ⚠️  stress holdout: 500 시나리오 학습 완전 제외 ✅")
    print()
    print(f"  {'지표':<25} {'train_rest OOF':>16} {'stress holdout':>16} {'combined':>12}")
    print(f"  {'─'*70}")

    def g(d, k): return d.get(k, float('nan'))

    print(f"  {'overall_mae':<25} {g(res_rest,'overall_mae'):>16.4f} {g(res_stress,'overall_mae'):>16.4f} {g(res_all,'overall_mae'):>12.4f}")
    print(f"  {'stress_mae (P1)':<25} {g(res_rest,'stress_mae'):>16.4f} {g(res_stress,'stress_mae'):>16.4f} {g(res_all,'stress_mae'):>12.4f}")
    print(f"  {'hybrid_mae (P2)':<25} {g(res_rest,'hybrid_mae'):>16.4f}                   {g(res_all,'hybrid_mae'):>12.4f}")
    print(f"  {'seen_mae':<25} {g(res_rest,'seen_mae'):>16.4f}")
    print(f"  {'unseen_mae':<25} {g(res_rest,'unseen_mae'):>16.4f}")
    print(f"  {'q95_mae (P4)':<25} {g(res_rest,'q95_mae'):>16.2f} {g(res_stress,'q95_mae'):>16.2f}")
    print(f"  {'q99_mae (P4)':<25} {g(res_rest,'q99_mae'):>16.2f} {g(res_stress,'q99_mae'):>16.2f}")
    print(f"  {'q95_bias':<25} {g(res_rest,'q95_bias'):>16.2f} {g(res_stress,'q95_bias'):>16.2f}")
    print(f"  {'q99_bias':<25} {g(res_rest,'q99_bias'):>16.2f} {g(res_stress,'q99_bias'):>16.2f}")
    print(f"  {'pred_max (P5)':<25} {g(res_rest,'pred_max'):>16.1f} {g(res_stress,'pred_max'):>16.1f}")
    print(f"  {'pred_p99 (P5)':<25} {g(res_rest,'pred_p99'):>16.1f} {g(res_stress,'pred_p99'):>16.1f}")
    print()

    stress_mae_proper = g(res_stress, 'stress_mae')
    LB_RATIO = 0.9527
    pred_lb = stress_mae_proper * LB_RATIO
    print(f"  ★ stress holdout MAE (proper) = {stress_mae_proper:.4f}")
    print(f"  ★ 예상 LB = {stress_mae_proper:.4f} × {LB_RATIO} = {pred_lb:.4f}")
    print()

    # V13 가이드 기준 비교
    V13_STRESS = 10.6505; V13_HYBRID = 8.4172
    ds = V13_STRESS - stress_mae_proper
    dh = V13_HYBRID - g(res_all, 'hybrid_mae')
    print(f"  vs V13 가이드 기준 (stress=10.6505, hybrid=8.4172):")
    print(f"    stress Δ{ds:+.4f}  ({'✅개선' if ds > 0 else '❌미달'})")
    print(f"    hybrid Δ{dh:+.4f}  ({'✅개선' if dh > 0 else '⚠️악화'})")

    # 제출 파일 생성
    sub = sample.copy()
    # test_df 순서 맞추기
    test_df_s = test_df.copy()
    test_df_s['__n__'] = test_df_s['ID'].str.extract(r'(\d+)', expand=False).astype(int)
    test_df_s = test_df_s.sort_values(['scenario_id','__n__']).reset_index(drop=True)
    id_to_pred = dict(zip(te_df['ID'].values, test_pred))
    sub['avg_delay_minutes_next_30m'] = [max(0, id_to_pred.get(rid, 0)) for rid in sub['ID']]
    sub_path = OUTPUT_DIR / f"submission_v16_lb{pred_lb:.4f}.csv"
    sub.to_csv(sub_path, index=False)

    json.dump({
        'stress_mae_proper': stress_mae_proper, 'pred_lb': pred_lb,
        'overall_mae': g(res_all,'overall_mae'), 'hybrid_mae': g(res_all,'hybrid_mae'),
        'q95_mae': g(res_rest,'q95_mae'), 'q99_mae': g(res_rest,'q99_mae'),
        'pred_max': g(res_rest,'pred_max'), 'elapsed_min': elapsed,
        'features': len(feat_cols), 'stress_scenarios_excluded': len(stress_set),
    }, open(OUTPUT_DIR / "summary.json", "w"), indent=2)

    print(f"\n  저장: {sub_path.name}")
    print(f"  경과: {elapsed:.1f}분")
    print()


if __name__ == "__main__":
    import os; os.chdir(BASE)
    main()
