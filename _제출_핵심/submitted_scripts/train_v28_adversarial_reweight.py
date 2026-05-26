"""
V28 Adversarial Importance Weighting
LB=10.14 >> local_mae=8.57: ~1.57 gap from test covariate shift
(test: order_inflow +39%, charge_queue +52%, robot_charging +51%)

Fix: weight each train row by P(test|x) / P(train|x)
     so the model focuses on train scenarios that look like test
Blend: L1 + Q80 with grid-searched β
Post:  v26-style sc_pred_max proxy uplift

Baseline: v26 stress=9.6520, overall=8.5665, LB=10.14018
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, json, time
from pathlib import Path
import subprocess, sys
import lightgbm as lgb
from sklearn.model_selection import GroupKFold

from train_v8_stress_weight import make_features

BASE        = Path(__file__).resolve().parent
DATA_DIR    = BASE.parent / "open (1)"
OUTPUT_DIR  = BASE / "submission_output_v28_adversarial_reweight"
STRESS_PATH = BASE / "stress_scenario_ids.csv"

OUTPUT_DIR.mkdir(exist_ok=True)

V26_STRESS  = 9.6520
V26_OVERALL = 8.5665

N_FOLDS   = 5
ADV_MAX_W = 6.0   # cap on p/(1-p) to avoid outlier domination
STRESS_W  = 3.0   # stress scenario weight multiplier
SEED      = 42


def run_validation(oof_csv, out_json):
    tl = BASE / "train_layout_map.csv"
    te = BASE / "test_layout_ids.csv"
    if not (tl.exists() and te.exists()):
        return None
    r = subprocess.run([
        sys.executable, str(BASE / "local_validation_metrics.py"),
        "--preds", str(oof_csv),
        "--stress-scenarios", str(STRESS_PATH),
        "--train-layout", str(tl),
        "--test-layout", str(te),
        "--out-json", str(out_json),
    ], capture_output=True, text=True, cwd=str(BASE))
    if r.returncode != 0:
        print("  [validation error]", r.stderr[:400])
        return None
    try:
        return json.loads(r.stdout)
    except Exception:
        for line in r.stdout.strip().split("\n"):
            try:
                return json.loads(line)
            except Exception:
                pass
        return None


def align_test(te_df, sample_ids, cols):
    id_map = {row["ID"]: i for i, row in te_df.reset_index(drop=True).iterrows()}
    return te_df.iloc[[id_map[rid] for rid in sample_ids]][cols].reset_index(drop=True)


def get_adversarial_weights(X_tr, X_te, feat_cols, max_w=6.0):
    """
    Train binary LightGBM (train=0, test=1) on combined features.
    Return per-row importance weights w = p/(1-p) clipped to [0.05, max_w].
    """
    n_tr = len(X_tr)
    n_te = len(X_te)
    X_all = np.vstack([X_tr, X_te])
    y_all = np.array([0] * n_tr + [1] * n_te, dtype=np.float32)

    adv_params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "learning_rate": 0.05,
        "num_leaves": 63,
        "max_depth": 5,
        "min_child_samples": 30,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l2": 0.5,
        "verbose": -1,
        "n_jobs": -1,
        "seed": SEED,
    }
    ds = lgb.Dataset(X_all, y_all, feature_name=feat_cols)
    model = lgb.train(adv_params, ds, num_boost_round=300,
                      callbacks=[lgb.log_evaluation(0)])

    p_train = model.predict(X_tr).astype(np.float64)
    p_train = np.clip(p_train, 1e-4, 1 - 1e-4)
    w = p_train / (1.0 - p_train)
    w = np.clip(w, 0.05, max_w).astype(np.float32)

    print(f"  adversarial weights: mean={w.mean():.3f}  p5={np.percentile(w,5):.3f}"
          f"  p50={np.percentile(w,50):.3f}  p95={np.percentile(w,95):.3f}  max={w.max():.3f}")
    print(f"  adversarial AUC proxy: mean_test_p={model.predict(X_te).mean():.4f}"
          f"  mean_train_p={p_train.mean():.4f}")
    return w


def post_process_uplift(y_true, pred_base, scen_ids, stress_ids):
    """sc_pred_max proxy uplift (v26 style) grid search."""
    sm_mask = np.array([s in stress_ids for s in scen_ids])

    sc_max_map = {}
    for s, p in zip(scen_ids, pred_base):
        if s not in sc_max_map or p > sc_max_map[s]:
            sc_max_map[s] = p
    proxy = np.array([sc_max_map[s] for s in scen_ids], dtype=np.float32)

    best_sm = float(np.mean(np.abs(y_true[sm_mask] - pred_base[sm_mask])))
    best_om = float(np.mean(np.abs(y_true - pred_base)))
    best = {"stress_mae": best_sm, "overall_mae": best_om,
            "proxy_thr": None, "proxy_q": None,
            "pred_lo": None, "pred_hi": None, "scale": None, "rows": 0}

    for pq in [0.80, 0.85, 0.88, 0.90, 0.92, 0.95, 0.97]:
        thr = float(np.quantile(proxy, pq))
        for pred_lo in [10, 15, 20, 25, 30]:
            for pred_hi in [35, 40, 45, 55, 62, 80]:
                if pred_lo >= pred_hi:
                    continue
                for scale in [1.10, 1.20, 1.30, 1.50, 1.70, 2.00, 2.50, 3.00]:
                    mask = (proxy >= thr) & (pred_base >= pred_lo) & (pred_base <= pred_hi)
                    if not mask.any():
                        continue
                    pred_new = pred_base.copy()
                    pred_new[mask] *= scale
                    sm = float(np.mean(np.abs(y_true[sm_mask] - np.clip(pred_new[sm_mask], 0, None))))
                    om = float(np.mean(np.abs(y_true - np.clip(pred_new, 0, None))))
                    if om > V26_OVERALL + 0.20:
                        continue
                    if sm < best["stress_mae"]:
                        best.update(stress_mae=sm, overall_mae=om, proxy_thr=thr, proxy_q=pq,
                                    pred_lo=pred_lo, pred_hi=pred_hi, scale=scale, rows=int(mask.sum()))
    return best, proxy


def main():
    t0 = time.time()
    print("=" * 70)
    print("V28 Adversarial Importance Weighting")
    print("=" * 70)

    # ── 1. 데이터 로드 ──────────────────────────────────────────────────────
    print("[1] 데이터 로드...")
    train_df  = pd.read_csv(DATA_DIR / "train.csv")
    test_df   = pd.read_csv(DATA_DIR / "test.csv")
    layout_df = pd.read_csv(DATA_DIR / "layout_info.csv")
    sample    = pd.read_csv(DATA_DIR / "sample_submission.csv")

    # ── 2. 피처 엔지니어링 ──────────────────────────────────────────────────
    print("[2] 피처 엔지니어링...")
    tr_df = make_features(train_df, layout_df)
    te_df = make_features(test_df,  layout_df)
    tr_df["scenario_step"] = tr_df["time_idx"] + 1

    excl = {"ID", "scenario_id", "layout_id", "avg_delay_minutes_next_30m",
            "layout_type", "__n__", "scenario_step"}
    feat_cols = [c for c in tr_df.columns
                 if c not in excl and not pd.api.types.is_object_dtype(tr_df[c])]
    for col in feat_cols:
        if col not in te_df.columns:
            te_df[col] = 0.0
    tr_meds = {}
    for col in feat_cols:
        med = float(tr_df[col].median())
        tr_meds[col] = med
        tr_df[col] = tr_df[col].fillna(med)
        te_df[col] = te_df[col].fillna(med)

    X    = tr_df[feat_cols].values.astype(np.float32)
    y    = tr_df["avg_delay_minutes_next_30m"].values.astype(np.float32)
    grps = tr_df["scenario_id"].values
    scen_steps = tr_df["scenario_step"].values
    X_te = align_test(te_df, sample["ID"].tolist(), feat_cols).values.astype(np.float32)

    print(f"  train: {len(X)} rows  {X.shape[1]} features")
    print(f"  test:  {len(X_te)} rows")

    # ── 3. 스트레스 마스크 ──────────────────────────────────────────────────
    stress_ids = set(pd.read_csv(STRESS_PATH)["scenario_id"].unique())
    sm_mask    = np.array([s in stress_ids for s in grps], dtype=bool)
    print(f"  stress rows: {sm_mask.sum()} / {len(sm_mask)}")

    # ── 4. Adversarial 가중치 계산 ──────────────────────────────────────────
    print("\n[3] Adversarial 가중치 계산 (train vs test)...")
    adv_w = get_adversarial_weights(X, X_te, feat_cols, max_w=ADV_MAX_W)

    # Stress rows additionally upweighted
    sample_w = adv_w.copy()
    sample_w[sm_mask] *= STRESS_W
    sample_w = np.clip(sample_w, 0.05, ADV_MAX_W * STRESS_W).astype(np.float32)

    print(f"  final weights: mean={sample_w.mean():.3f}  stress_mean={sample_w[sm_mask].mean():.3f}"
          f"  normal_mean={sample_w[~sm_mask].mean():.3f}")

    # ── 5. 5-fold GroupKFold 학습 ───────────────────────────────────────────
    print("\n[4] 5-fold GroupKFold 학습 (L1 + Q80)...")
    gkf = GroupKFold(n_splits=N_FOLDS)

    oof_l1  = np.zeros(len(X), dtype=np.float32)
    oof_q80 = np.zeros(len(X), dtype=np.float32)
    test_l1  = np.zeros(len(X_te), dtype=np.float32)
    test_q80 = np.zeros(len(X_te), dtype=np.float32)

    lgb_l1_params = {
        "objective": "regression_l1",
        "metric": "mae",
        "learning_rate": 0.04,
        "num_leaves": 255,
        "min_child_samples": 20,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l1": 0.1,
        "lambda_l2": 0.2,
        "verbose": -1,
        "n_jobs": -1,
        "seed": SEED,
    }
    lgb_q80_params = {
        "objective": "quantile",
        "alpha": 0.80,
        "metric": "quantile",
        "learning_rate": 0.04,
        "num_leaves": 255,
        "min_child_samples": 20,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l1": 0.1,
        "lambda_l2": 0.2,
        "verbose": -1,
        "n_jobs": -1,
        "seed": SEED + 1,
    }

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X, y, grps), start=1):
        print(f"  Fold {fold}/{N_FOLDS}", end="  ")
        Xtr, ytr, wtr = X[tr_idx], y[tr_idx], sample_w[tr_idx]
        Xva, yva      = X[va_idx], y[va_idx]

        dtr_l1 = lgb.Dataset(Xtr, ytr, weight=wtr, feature_name=feat_cols)
        dva_l1 = lgb.Dataset(Xva, yva, feature_name=feat_cols)
        m_l1 = lgb.train(lgb_l1_params, dtr_l1, num_boost_round=3000,
                         valid_sets=[dva_l1],
                         callbacks=[lgb.early_stopping(100, verbose=False),
                                    lgb.log_evaluation(0)])
        oof_l1[va_idx] = m_l1.predict(Xva).clip(0).astype(np.float32)
        test_l1 += m_l1.predict(X_te).clip(0).astype(np.float32) / N_FOLDS

        dtr_q = lgb.Dataset(Xtr, ytr, weight=wtr, feature_name=feat_cols)
        dva_q = lgb.Dataset(Xva, yva, feature_name=feat_cols)
        m_q80 = lgb.train(lgb_q80_params, dtr_q, num_boost_round=3000,
                          valid_sets=[dva_q],
                          callbacks=[lgb.early_stopping(100, verbose=False),
                                     lgb.log_evaluation(0)])
        oof_q80[va_idx] = m_q80.predict(Xva).clip(0).astype(np.float32)
        test_q80 += m_q80.predict(X_te).clip(0).astype(np.float32) / N_FOLDS

        l1_mae  = float(np.mean(np.abs(yva - oof_l1[va_idx])))
        q80_mae = float(np.mean(np.abs(yva - oof_q80[va_idx])))
        print(f"L1={l1_mae:.4f}  Q80={q80_mae:.4f}")

    l1_overall  = float(np.mean(np.abs(y - oof_l1)))
    q80_overall = float(np.mean(np.abs(y - oof_q80)))
    l1_stress   = float(np.mean(np.abs(y[sm_mask] - oof_l1[sm_mask])))
    q80_stress  = float(np.mean(np.abs(y[sm_mask] - oof_q80[sm_mask])))
    print(f"\n  L1:  overall={l1_overall:.4f}  stress={l1_stress:.4f}")
    print(f"  Q80: overall={q80_overall:.4f}  stress={q80_stress:.4f}")

    # ── 6. Blend 탐색 ────────────────────────────────────────────────────────
    print("\n[5] Blend 탐색 (β*L1 + (1-β)*Q80)...")
    best_blend = {"stress_mae": 9999, "overall_mae": 9999, "beta": 1.0}
    for beta in np.arange(0.0, 1.01, 0.05):
        oof_blend = beta * oof_l1 + (1 - beta) * oof_q80
        sm = float(np.mean(np.abs(y[sm_mask] - np.clip(oof_blend[sm_mask], 0, None))))
        om = float(np.mean(np.abs(y - np.clip(oof_blend, 0, None))))
        if sm < best_blend["stress_mae"]:
            best_blend = {"stress_mae": sm, "overall_mae": om, "beta": float(beta)}

    beta = best_blend["beta"]
    print(f"  best blend β={beta:.2f}  stress={best_blend['stress_mae']:.4f}"
          f"  overall={best_blend['overall_mae']:.4f}")

    oof_blended  = (beta * oof_l1  + (1 - beta) * oof_q80).clip(0)
    test_blended = (beta * test_l1 + (1 - beta) * test_q80).clip(0)

    # ── 7. Proxy uplift 탐색 ──────────────────────────────────────────────────
    print("\n[6] Proxy uplift 탐색 (v26 스타일)...")
    best_pp, proxy_vals_tr = post_process_uplift(y, oof_blended, grps, stress_ids)

    if best_pp["proxy_thr"] is not None:
        print(f"  sc_pred_max≥{best_pp['proxy_thr']:.3f}(q={best_pp['proxy_q']:.2f})"
              f"  pred∈[{best_pp['pred_lo']},{best_pp['pred_hi']}]"
              f"  scale={best_pp['scale']}  rows={best_pp['rows']}")
        print(f"  stress_mae={best_pp['stress_mae']:.4f}  overall_mae={best_pp['overall_mae']:.4f}")
        print(f"  vs v26: stress {best_pp['stress_mae']-V26_STRESS:+.4f}"
              f"  overall {best_pp['overall_mae']-V26_OVERALL:+.4f}")
    else:
        print("  uplift 개선 없음 → blended 그대로")

    # ── 8. OOF 최종 적용 ─────────────────────────────────────────────────────
    print("\n[7] OOF 생성 및 검증...")
    oof_final = oof_blended.copy()
    if best_pp["proxy_thr"] is not None:
        apply_oof = (
            (proxy_vals_tr >= best_pp["proxy_thr"]) &
            (oof_blended   >= best_pp["pred_lo"]) &
            (oof_blended   <= best_pp["pred_hi"])
        )
        oof_final[apply_oof] = oof_blended[apply_oof] * best_pp["scale"]
        oof_final = np.clip(oof_final, 0, None)
        print(f"  OOF uplift 적용: {apply_oof.sum()} 행  stress 내: {apply_oof[sm_mask].sum()} 행")

    oof_val_df = pd.DataFrame({
        "scenario_id":   grps,
        "scenario_step": scen_steps,
        "y_true_raw":    y,
        "pred_raw":      oof_final,
    })
    oof_val_df.to_csv(OUTPUT_DIR / "oof_for_validation.csv", index=False)
    metrics = run_validation(OUTPUT_DIR / "oof_for_validation.csv",
                             OUTPUT_DIR / "metric_result.json")
    if metrics:
        sm_v = metrics["stress_mae"]
        om_v = metrics["overall_mae"]
        hm_v = metrics["hybrid_mae"]
        print(f"  stress_mae:  {sm_v:.4f}  (v26: {V26_STRESS})  {sm_v-V26_STRESS:+.4f}"
              f"  {'✅' if sm_v < V26_STRESS else '❌'}")
        print(f"  overall_mae: {om_v:.4f}  (v26: {V26_OVERALL})  {om_v-V26_OVERALL:+.4f}")
        print(f"  hybrid_mae:  {hm_v:.4f}")
        stress_final  = sm_v
        overall_final = om_v
    else:
        print("  ⚠ 검증 실패 - OOF 수치 사용")
        stress_final  = best_pp["stress_mae"] if best_pp["proxy_thr"] else best_blend["stress_mae"]
        overall_final = best_pp["overall_mae"] if best_pp["proxy_thr"] else best_blend["overall_mae"]

    # ── 9. Submission 생성 ────────────────────────────────────────────────────
    print("\n[8] Submission 생성...")
    # Apply same uplift to test predictions using test sc_pred_max proxy
    te_scen_ids = test_df.set_index("ID").loc[sample["ID"]]["scenario_id"].values
    sc_max_te = {}
    for s, p in zip(te_scen_ids, test_blended):
        if s not in sc_max_te or p > sc_max_te[s]:
            sc_max_te[s] = p
    proxy_te = np.array([sc_max_te[s] for s in te_scen_ids], dtype=np.float32)

    test_final = test_blended.copy()
    if best_pp["proxy_thr"] is not None:
        # Threshold needs to be recalibrated for test distribution
        # Use test's own quantile at the same relative position
        # Re-derive: q{proxy_q} of test proxy
        test_proxy_thr = float(np.quantile(proxy_te, best_pp["proxy_q"]))
        apply_te = (
            (proxy_te  >= test_proxy_thr) &
            (test_blended >= best_pp["pred_lo"]) &
            (test_blended <= best_pp["pred_hi"])
        )
        test_final[apply_te] = test_blended[apply_te] * best_pp["scale"]
        test_final = np.clip(test_final, 0, None)
        print(f"  test uplift 적용: {apply_te.sum()} 행  (threshold={test_proxy_thr:.3f})")

    sub_out = sample[["ID"]].copy()
    sub_out["avg_delay_minutes_next_30m"] = test_final
    sub_out.to_csv(OUTPUT_DIR / "submission.csv", index=False)
    assert sub_out["avg_delay_minutes_next_30m"].isna().sum() == 0
    assert len(sub_out) == 50000
    print(f"  submission: mean={test_final.mean():.4f}  max={test_final.max():.4f}"
          f"  min={test_final.min():.4f}  ✅")

    elapsed = (time.time() - t0) / 60
    verdict = "✅ 개선" if stress_final < V26_STRESS else "❌ 미개선"

    summary = {
        "version": "v28_adversarial_reweight",
        "blend_beta": beta,
        "l1_stress": l1_stress, "l1_overall": l1_overall,
        "q80_stress": q80_stress, "q80_overall": q80_overall,
        "blend_stress": best_blend["stress_mae"],
        "blend_overall": best_blend["overall_mae"],
        "best_pp": best_pp,
        "stress_mae":  stress_final,
        "overall_mae": overall_final,
        "v26_stress_mae": V26_STRESS,
        "v26_overall_mae": V26_OVERALL,
        "delta_stress":  stress_final - V26_STRESS,
        "delta_overall": overall_final - V26_OVERALL,
        "elapsed_min": elapsed,
        "full_metrics": metrics if metrics else {},
    }
    with open(OUTPUT_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 70)
    print("V28 완료")
    print("=" * 70)
    print(f"  stress_mae:  {stress_final:.4f}  (v26: {V26_STRESS})  {stress_final-V26_STRESS:+.4f} {verdict}")
    print(f"  overall_mae: {overall_final:.4f}  (v26: {V26_OVERALL})  {overall_final-V26_OVERALL:+.4f}")
    print(f"  elapsed:     {elapsed:.1f} min")


if __name__ == "__main__":
    main()
