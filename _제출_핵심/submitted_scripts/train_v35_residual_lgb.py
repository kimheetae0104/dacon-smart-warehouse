"""
V35: LightGBM Residual Corrector
pf_sc_frac is NOT in the v26/v11 model's feature set (confirmed from train_v8_stress_weight.py).
This means it's genuinely novel information for residual correction.

Strategy:
1. Load v26 OOF predictions
2. Compute novel features: pack_full_sc_frac, pack_full_max_consec_sc, pack_full_consec (step),
   charge_queue_length (step), order_inflow_15m (step)
3. Target: residual = y_true - pred_v26 (focusing on positive residuals = underestimation)
4. Train a conservative LGB (depth=3, 50 rounds) using GroupKFold on scenario_id
5. Apply correction: pred_final = pred_v26 + α * max(0, resid_pred_oof)
6. Grid search on α ∈ [0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
7. Also apply v32 Rule A first (which we know is optimal post-processing)

The conservative multiplier α prevents overfitting, and max(0, ...) prevents negative corrections
(since the model tends to underpredict, we only add positive adjustments).

Baseline v26: stress=9.6520, overall=8.5665
v32:          stress=9.6343, overall=8.5660
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, json, time
from pathlib import Path
import subprocess, sys

BASE       = Path(__file__).resolve().parent
DATA_DIR   = BASE.parent / "open (1)"
OUTPUT_DIR = BASE / "submission_output_v35_residual_lgb"
STRESS_PATH= BASE / "stress_scenario_ids.csv"

V26_OOF = BASE / "submission_output_v26_temporal_proxy_uplift" / "oof_for_validation.csv"
V26_SUB = BASE / "submission_output_v26_temporal_proxy_uplift" / "submission.csv"

OUTPUT_DIR.mkdir(exist_ok=True)

V26_STRESS  = 9.6520
V26_OVERALL = 8.5665
V32_STRESS  = 9.6343
V32_OVERALL = 8.5660

RULE_A = {"thr_q": 0.97, "pred_lo": 15, "pred_hi": 30, "scale": 1.20}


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


def compute_packfull_step(df):
    """Compute pack_full_consec at step level + scenario-level aggregates."""
    df = df.sort_values(["scenario_id", "scenario_step"]).copy()
    df["pack_full"] = (df["pack_utilization"] >= 0.99).astype(np.float32)
    consec = np.zeros(len(df), dtype=np.float32)
    count = 0
    prev = None
    for i, (sc, pf) in enumerate(zip(df["scenario_id"].values, df["pack_full"].values)):
        if sc != prev:
            count = 0
            prev = sc
        count = (count + 1) * int(pf > 0)
        consec[i] = count
    df["pack_full_consec"] = consec
    g = df.groupby("scenario_id")
    df["pack_full_sc_frac"]      = g["pack_full"].transform("mean")
    df["pack_full_max_consec_sc"] = g["pack_full_consec"].transform("max")
    df["cq_sc_mean"]  = g["charge_queue_length"].transform("mean") if "charge_queue_length" in df.columns else 0.0
    df["oi_sc_mean"]  = g["order_inflow_15m"].transform("mean") if "order_inflow_15m" in df.columns else 0.0
    df["ru_sc_mean"]  = g["robot_utilization"].transform("mean") if "robot_utilization" in df.columns else 0.0
    return df


def main():
    t0 = time.time()
    print("=" * 70)
    print("V35: LightGBM Residual Corrector")
    print("=" * 70)

    try:
        import lightgbm as lgb
        from sklearn.model_selection import GroupKFold
    except ImportError:
        print("  ERROR: lightgbm/sklearn not available")
        return

    # ── 1. 데이터 로드 ────────────────────────────────────────────────────────
    print("[1] 데이터 로드...")
    oof = pd.read_csv(V26_OOF)
    sub = pd.read_csv(V26_SUB)

    LOAD_COLS = ["ID", "scenario_id", "pack_utilization", "charge_queue_length",
                 "order_inflow_15m", "robot_utilization"]
    train_df = pd.read_csv(DATA_DIR / "train.csv", usecols=LOAD_COLS)
    test_df  = pd.read_csv(DATA_DIR / "test.csv",  usecols=LOAD_COLS)
    sample   = pd.read_csv(DATA_DIR / "sample_submission.csv")

    train_df["scenario_step"] = train_df.groupby("scenario_id").cumcount() + 1
    test_df["scenario_step"]  = test_df.groupby("scenario_id").cumcount() + 1

    print(f"  train: {len(train_df)} rows,  test: {len(test_df)} rows")

    # ── 2. Feature 계산 ───────────────────────────────────────────────────────
    print("[2] Feature 계산...")
    train_pf = compute_packfull_step(train_df)
    test_pf  = compute_packfull_step(test_df)

    FEAT_COLS_STEP = ["ID", "scenario_id", "scenario_step",
                      "pack_full", "pack_full_consec",
                      "pack_full_sc_frac", "pack_full_max_consec_sc",
                      "cq_sc_mean", "oi_sc_mean", "ru_sc_mean",
                      "charge_queue_length", "order_inflow_15m"]

    # Only include columns that exist
    FEAT_COLS_STEP = [c for c in FEAT_COLS_STEP if c in train_pf.columns]

    # ── 3. OOF feature merge ──────────────────────────────────────────────────
    print("[3] OOF에 feature 머지...")
    merge_cols = [c for c in FEAT_COLS_STEP if c not in ["ID"]]
    oof_merged = oof.merge(
        train_pf[FEAT_COLS_STEP],
        on=["scenario_id", "scenario_step"], how="left"
    )
    for c in ["pack_full", "pack_full_consec", "pack_full_sc_frac",
              "pack_full_max_consec_sc", "cq_sc_mean", "oi_sc_mean", "ru_sc_mean",
              "charge_queue_length", "order_inflow_15m"]:
        if c in oof_merged.columns:
            oof_merged[c] = oof_merged[c].fillna(0)

    # ── 4. Apply Rule A first ─────────────────────────────────────────────────
    print("[4] Rule A 적용 (v32 고정 규칙)...")
    stress_ids = set(pd.read_csv(STRESS_PATH)["scenario_id"].unique())
    y_true    = oof_merged["y_true_raw"].values
    scen_ids  = oof_merged["scenario_id"].values
    sm_mask   = np.array([s in stress_ids for s in scen_ids])

    pf_sc_frac = oof_merged["pack_full_sc_frac"].values
    pf_thr_a   = float(np.quantile(pf_sc_frac, RULE_A["thr_q"]))
    pred_raw   = oof_merged["pred_raw"].values

    mask_a = (
        (pf_sc_frac >= pf_thr_a) &
        (pred_raw >= RULE_A["pred_lo"]) &
        (pred_raw <= RULE_A["pred_hi"])
    )
    pred_after_a = pred_raw.copy()
    pred_after_a[mask_a] = pred_raw[mask_a] * RULE_A["scale"]
    sm_a = float(np.mean(np.abs(y_true[sm_mask] - pred_after_a[sm_mask].clip(0))))
    om_a = float(np.mean(np.abs(y_true - pred_after_a.clip(0))))
    print(f"  Rule A: pf_sc_frac≥{pf_thr_a:.4f}  scale={RULE_A['scale']}  rows={mask_a.sum()}")
    print(f"  After Rule A: stress={sm_a:.4f}  overall={om_a:.4f}")

    # ── 5. LGB Residual 학습 ──────────────────────────────────────────────────
    print("\n[5] LGB Residual Model 학습...")

    residual = y_true - pred_after_a

    # Feature matrix for LGB
    feat_names = ["pack_full_consec", "pack_full_sc_frac", "pack_full_max_consec_sc",
                  "cq_sc_mean", "oi_sc_mean", "ru_sc_mean",
                  "charge_queue_length", "order_inflow_15m", "pred_raw", "pred_after_a"]
    feat_names = [f for f in feat_names if f in oof_merged.columns]
    print(f"  Features used: {feat_names}")

    X = oof_merged[feat_names].fillna(0).values
    y_resid = residual.copy()  # target = residual after Rule A

    # Focus on rows where the model clearly underestimates (pred > 10)
    train_mask = pred_after_a > 10

    groups = scen_ids[train_mask]
    X_train = X[train_mask]
    y_train = y_resid[train_mask]

    lgb_params = {
        "objective": "regression_l1",  # MAE loss
        "max_depth": 3,
        "num_leaves": 8,
        "learning_rate": 0.05,
        "n_estimators": 100,
        "min_child_samples": 50,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 0.1,
        "random_state": 42,
        "verbose": -1,
        "n_jobs": -1,
    }

    gkf = GroupKFold(n_splits=5)
    resid_oof_pred = np.zeros(len(oof_merged))

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X_train, y_train, groups)):
        X_tr, X_va = X_train[tr_idx], X_train[va_idx]
        y_tr, y_va = y_train[tr_idx], y_train[va_idx]

        model = lgb.LGBMRegressor(**lgb_params)
        model.fit(X_tr, y_tr,
                  eval_set=[(X_va, y_va)],
                  callbacks=[lgb.early_stopping(20, verbose=False), lgb.log_evaluation(-1)])

        oof_indices = np.where(train_mask)[0][va_idx]
        resid_oof_pred[oof_indices] = model.predict(X_va)
        print(f"  Fold {fold+1}: best_iter={model.best_iteration_}, "
              f"val_resid_corr={np.corrcoef(y_va, model.predict(X_va))[0,1]:.4f}")

    # Train final model on all data (for test prediction)
    final_model = lgb.LGBMRegressor(**lgb_params)
    final_model.fit(X_train, y_train, callbacks=[lgb.log_evaluation(-1)])
    print(f"  Feature importances: {dict(zip(feat_names, final_model.feature_importances_))}")

    # ── 6. 보정 계수 탐색 ─────────────────────────────────────────────────────
    print("\n[6] 보정 계수 α 탐색 (최소 stress_mae, dual-improve constraint)...")
    results = []
    for alpha in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.70, 1.0]:
        # Apply correction: only add positive residual prediction
        pos_correction = np.maximum(0, resid_oof_pred)
        pred_final = np.clip(pred_after_a + alpha * pos_correction, 0, None)
        sm = float(np.mean(np.abs(y_true[sm_mask] - pred_final[sm_mask])))
        om = float(np.mean(np.abs(y_true - pred_final)))
        results.append({"alpha": alpha, "stress_mae": sm, "overall_mae": om})
        ds = sm - V32_STRESS; do = om - V32_OVERALL
        dual = "✅✅" if (sm < V32_STRESS and om < V32_OVERALL) else ("✅" if sm < V32_STRESS else "—")
        print(f"  α={alpha:.2f}: stress={sm:.4f}({ds:+.4f})  overall={om:.4f}({do:+.4f})  {dual}")

    # Choose best α: dual-improve first, then min stress
    results_df = pd.DataFrame(results)
    dual_improve = results_df[(results_df["stress_mae"] < V32_STRESS) & (results_df["overall_mae"] < V32_OVERALL)]
    if len(dual_improve) > 0:
        best_row = dual_improve.sort_values("stress_mae").iloc[0]
        print(f"\n  ✅✅ Dual-improve found! α={best_row['alpha']}")
    else:
        stress_improve = results_df[results_df["stress_mae"] < V32_STRESS]
        if len(stress_improve) > 0:
            best_row = stress_improve.sort_values("stress_mae").iloc[0]
            print(f"\n  ✅ Stress-only improve: α={best_row['alpha']}")
        else:
            best_row = results_df.iloc[0]  # α=0.05 (minimal change)
            print(f"\n  — No improvement: using α=0 (= v32)")
            best_row = pd.Series({"alpha": 0.0, "stress_mae": sm_a, "overall_mae": om_a})

    best_alpha = float(best_row["alpha"])
    stress_final = float(best_row["stress_mae"])
    overall_final = float(best_row["overall_mae"])

    # ── 7. 최종 OOF 예측 ──────────────────────────────────────────────────────
    print(f"\n[7] 최종 OOF (α={best_alpha})...")
    pos_correction = np.maximum(0, resid_oof_pred)
    oof_final = np.clip(pred_after_a + best_alpha * pos_correction, 0, None)

    oof_val_df = pd.DataFrame({
        "scenario_id":   scen_ids,
        "scenario_step": oof_merged["scenario_step"].values,
        "y_true_raw":    y_true,
        "pred_raw":      oof_final,
    })
    oof_val_df.to_csv(OUTPUT_DIR / "oof_for_validation.csv", index=False)
    metrics = run_validation(OUTPUT_DIR / "oof_for_validation.csv",
                             OUTPUT_DIR / "metric_result.json")
    if metrics:
        sm_v = metrics["stress_mae"]
        om_v = metrics["overall_mae"]
        hm_v = metrics["hybrid_mae"]
        print(f"  stress_mae:  {sm_v:.4f}  vs v32 {sm_v-V32_STRESS:+.4f}  {'✅' if sm_v < V32_STRESS else '—'}")
        print(f"  overall_mae: {om_v:.4f}  vs v32 {om_v-V32_OVERALL:+.4f}  {'✅' if om_v < V32_OVERALL else '—'}")
        print(f"  hybrid_mae:  {hm_v:.4f}")
        stress_final  = sm_v
        overall_final = om_v
    else:
        print("  ⚠ 검증 실패")

    # ── 8. Submission 생성 ────────────────────────────────────────────────────
    print("\n[8] Submission 생성...")
    sub_pred = sub["avg_delay_minutes_next_30m"].values.copy()

    # Build test feature matrix
    test_pf_sub = test_pf.set_index("ID").loc[sample["ID"]].reset_index()
    sub_te = sub.merge(test_pf[["ID", "pack_full_sc_frac", "pack_full_max_consec_sc",
                                 "cq_sc_mean", "oi_sc_mean", "ru_sc_mean",
                                 "charge_queue_length", "order_inflow_15m"]], on="ID", how="left")
    for c in ["pack_full_sc_frac", "pack_full_max_consec_sc", "cq_sc_mean", "oi_sc_mean",
              "ru_sc_mean", "charge_queue_length", "order_inflow_15m"]:
        if c in sub_te.columns:
            sub_te[c] = sub_te[c].fillna(0)

    # Apply Rule A to test
    sub_pf_frac = sub_te["pack_full_sc_frac"].values.astype(np.float32)
    mask_a_te = (
        (sub_pf_frac >= pf_thr_a) &
        (sub_pred >= RULE_A["pred_lo"]) &
        (sub_pred <= RULE_A["pred_hi"])
    )
    sub_pred[mask_a_te] *= RULE_A["scale"]
    print(f"  Rule A test: {mask_a_te.sum()} 행 수정")

    # Apply LGB residual correction to test
    if best_alpha > 0:
        # Build test X
        X_test_df = sub_te[[f for f in feat_names if f in sub_te.columns]].copy()
        X_test_df["pred_after_a"] = sub_pred  # updated after Rule A
        # Align columns to feat_names
        X_test = X_test_df.reindex(columns=feat_names, fill_value=0).fillna(0).values
        resid_te = final_model.predict(X_test)
        pos_correction_te = np.maximum(0, resid_te)
        sub_pred = sub_pred + best_alpha * pos_correction_te
        corrected = (pos_correction_te > 0).sum()
        print(f"  LGB correction: {corrected} rows with positive correction, "
              f"mean_correction={pos_correction_te[pos_correction_te>0].mean():.2f}")

    sub_pred = np.clip(sub_pred, 0, None)
    sub_out = sample[["ID"]].copy()
    sub_out["avg_delay_minutes_next_30m"] = sub_pred
    sub_out.to_csv(OUTPUT_DIR / "submission.csv", index=False)
    assert sub_out["avg_delay_minutes_next_30m"].isna().sum() == 0
    assert len(sub_out) == 50000
    print(f"  submission: mean={sub_pred.mean():.4f}  max={sub_pred.max():.4f}  ✅")

    elapsed = (time.time() - t0) / 60
    summary = {
        "version": "v35_residual_lgb",
        "rule_a": RULE_A,
        "best_alpha": best_alpha,
        "stress_mae": stress_final, "overall_mae": overall_final,
        "v26_stress": V26_STRESS, "v26_overall": V26_OVERALL,
        "v32_stress": V32_STRESS, "v32_overall": V32_OVERALL,
        "delta_v32_stress": stress_final - V32_STRESS,
        "delta_v32_overall": overall_final - V32_OVERALL,
        "elapsed_min": elapsed,
        "full_metrics": metrics if metrics else {},
    }
    with open(OUTPUT_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 70)
    print("V35 완료")
    print("=" * 70)
    dual = "✅✅ BOTH vs v32" if (stress_final < V32_STRESS and overall_final < V32_OVERALL) else "—"
    print(f"  stress_mae:  {stress_final:.4f}  vs v26 {stress_final-V26_STRESS:+.4f}  vs v32 {stress_final-V32_STRESS:+.4f}")
    print(f"  overall_mae: {overall_final:.4f}  vs v26 {overall_final-V26_OVERALL:+.4f}  vs v32 {overall_final-V32_OVERALL:+.4f}")
    print(f"  verdict: {dual}")
    print(f"  elapsed: {elapsed:.1f} min")


if __name__ == "__main__":
    main()
