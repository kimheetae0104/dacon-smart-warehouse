"""
V36: Test-Distribution Aggressive Scaling (GAMBLE)
---------------------------------------------------
Analysis showed:
- Test scenarios with pf_sc_frac >= 0.92 (= test's q97) are TRULY EXTREME
- These 3% of test scenarios have much higher saturation than anything in training
- Queuing theory: ρ_test ≈ 1.10 × ρ_train → near full saturation → delays spike 2-5×
- V32's Rule A only scales pred∈[15,30], missing pred>30 rows (47% of extreme-sat test rows)

Strategy (test-ONLY, OOF unchanged):
1. Apply Rule A (same as v32): pf_sc_frac≥0.88, pred∈[15,30], scale=1.20  [verified on OOF]
2. Apply Rule B_test (new): pf_sc_frac≥0.92 (test q97), pred∈[30,80], scale=1.25
   - This targets extreme-sat test scenarios the model already predicts high but likely underestimates more
   - NOT verified on OOF (training never saw such extreme scenarios in this pred range with positive bias)

NOTE: OOF metrics unchanged from v32 (stress=9.6343, overall=8.5660).
The test submission has more aggressive scaling. Use this if you want to gamble on LB.

Baseline LB: 10.14018 (v26)
v32 estimated LB improvement: -0.0005 (minimal)
v36 estimated LB improvement: unknown (gamble based on distribution shift theory)

IMPORTANT: This is a high-risk submission. Submit v32 first; submit v36 as experimental.
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, json, time
from pathlib import Path
import subprocess, sys

BASE        = Path(__file__).resolve().parent
DATA_DIR    = BASE.parent / "open (1)"
OUTPUT_DIR  = BASE / "submission_output_v36_test_aggressive"
STRESS_PATH = BASE / "stress_scenario_ids.csv"

V26_OOF = BASE / "submission_output_v26_temporal_proxy_uplift" / "oof_for_validation.csv"
V26_SUB = BASE / "submission_output_v26_temporal_proxy_uplift" / "submission.csv"

OUTPUT_DIR.mkdir(exist_ok=True)

V26_STRESS  = 9.6520
V26_OVERALL = 8.5665
V32_STRESS  = 9.6343
V32_OVERALL = 8.5660

# Rule A: same as v32 (verified, dual-improve)
RULE_A = {"thr_q": 0.97, "pred_lo": 15, "pred_hi": 30, "scale": 1.20}

# Rule B_test: GAMBLE — applied to test ONLY, not OOF-verified
# Targets extreme-saturation test rows with moderate predictions (missed by Rule A)
RULE_B_TEST = {"pf_thr_test_q": 0.97, "pred_lo": 30, "pred_hi": 80, "scale": 1.25}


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


def compute_packfull_features(df):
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
    return df


def main():
    t0 = time.time()
    print("=" * 70)
    print("V36: Test-Distribution Aggressive Scaling (GAMBLE)")
    print("=" * 70)
    print("  ⚠ OOF metrics unchanged from v32 — test-only gamble")
    print()

    print("[1] 데이터 로드...")
    oof = pd.read_csv(V26_OOF)
    sub = pd.read_csv(V26_SUB)
    train_df = pd.read_csv(DATA_DIR / "train.csv", usecols=["ID", "scenario_id", "pack_utilization"])
    test_df  = pd.read_csv(DATA_DIR / "test.csv",  usecols=["ID", "scenario_id", "pack_utilization"])
    sample   = pd.read_csv(DATA_DIR / "sample_submission.csv")

    train_df["scenario_step"] = train_df.groupby("scenario_id").cumcount() + 1
    test_df["scenario_step"]  = test_df.groupby("scenario_id").cumcount() + 1

    train_pf = compute_packfull_features(train_df)
    test_pf  = compute_packfull_features(test_df)

    # Merge OOF features
    pf_cols = ["scenario_id", "scenario_step", "pack_full_sc_frac", "pack_full_max_consec_sc"]
    oof = oof.merge(train_pf[pf_cols], on=["scenario_id", "scenario_step"], how="left")
    for c in ["pack_full_sc_frac", "pack_full_max_consec_sc"]:
        oof[c] = oof[c].fillna(0)

    sub = sub.merge(
        test_pf[["ID", "pack_full_sc_frac", "pack_full_max_consec_sc"]], on="ID", how="left"
    )
    for c in ["pack_full_sc_frac", "pack_full_max_consec_sc"]:
        sub[c] = sub[c].fillna(0)

    # ── OOF: Apply Rule A only (same as v32) ─────────────────────────────────
    print("[2] OOF: Rule A 적용 (v32와 동일)...")
    y_true    = oof["y_true_raw"].values
    pred_base = oof["pred_raw"].values
    pf_sc_frac = oof["pack_full_sc_frac"].values

    stress_ids = set(pd.read_csv(STRESS_PATH)["scenario_id"].unique())
    sm_mask = np.array([s in stress_ids for s in oof["scenario_id"].values])

    # Rule A threshold from training distribution (q97)
    pf_thr_a = float(np.quantile(pf_sc_frac, RULE_A["thr_q"]))
    mask_a = (pf_sc_frac >= pf_thr_a) & (pred_base >= RULE_A["pred_lo"]) & (pred_base <= RULE_A["pred_hi"])
    oof_final = pred_base.copy()
    oof_final[mask_a] = pred_base[mask_a] * RULE_A["scale"]
    oof_final = np.clip(oof_final, 0, None)

    sm_oof = float(np.mean(np.abs(y_true[sm_mask] - oof_final[sm_mask])))
    om_oof = float(np.mean(np.abs(y_true - oof_final)))
    print(f"  OOF stress={sm_oof:.4f}  overall={om_oof:.4f}  (= v32)")

    oof_val_df = pd.DataFrame({
        "scenario_id":   oof["scenario_id"].values,
        "scenario_step": oof["scenario_step"].values,
        "y_true_raw":    y_true,
        "pred_raw":      oof_final,
    })
    oof_val_df.to_csv(OUTPUT_DIR / "oof_for_validation.csv", index=False)
    metrics = run_validation(OUTPUT_DIR / "oof_for_validation.csv",
                             OUTPUT_DIR / "metric_result.json")
    if metrics:
        print(f"  Validated: stress={metrics['stress_mae']:.4f}  overall={metrics['overall_mae']:.4f}")
        stress_final  = metrics["stress_mae"]
        overall_final = metrics["overall_mae"]
    else:
        stress_final  = sm_oof
        overall_final = om_oof

    # ── TEST: Apply Rule A + Rule B_test (GAMBLE) ─────────────────────────────
    print("\n[3] TEST: Rule A + Rule B_test (GAMBLE) 적용...")
    sub_pred = sub["avg_delay_minutes_next_30m"].values.copy()
    sub_pf   = sub["pack_full_sc_frac"].values.astype(np.float32)

    # Rule A on test
    mask_a_te = (sub_pf >= pf_thr_a) & (sub_pred >= RULE_A["pred_lo"]) & (sub_pred <= RULE_A["pred_hi"])
    sub_pred[mask_a_te] *= RULE_A["scale"]
    print(f"  Rule A test: {mask_a_te.sum()} rows (pred∈[15,30], pf≥{pf_thr_a:.4f})")

    # Rule B_test: use TEST distribution threshold (q97 of test pf_sc_frac)
    pf_thr_b_test = float(np.quantile(sub_pf, RULE_B_TEST["pf_thr_test_q"]))
    mask_b_te = (
        (sub_pf >= pf_thr_b_test) &
        (sub_pred >= RULE_B_TEST["pred_lo"]) &
        (sub_pred <= RULE_B_TEST["pred_hi"])
    )
    sub_pred[mask_b_te] *= RULE_B_TEST["scale"]
    print(f"  Rule B_test: {mask_b_te.sum()} rows (pred∈[30,80], pf_test≥{pf_thr_b_test:.4f}={RULE_B_TEST['pf_thr_test_q']:.0%} of test)")

    # Distribution of Rule B test rows
    rb_pred = sub.loc[mask_b_te.astype(bool), "avg_delay_minutes_next_30m"]
    rb_pf   = sub.loc[mask_b_te.astype(bool), "pack_full_sc_frac"]
    print(f"  Rule B_test rows: pred_mean={rb_pred.mean():.1f}  pf_mean={rb_pf.mean():.3f}")

    sub_pred = np.clip(sub_pred, 0, None)
    sub_out = sample[["ID"]].copy()
    sub_out["avg_delay_minutes_next_30m"] = sub_pred
    sub_out.to_csv(OUTPUT_DIR / "submission.csv", index=False)
    assert sub_out["avg_delay_minutes_next_30m"].isna().sum() == 0
    assert len(sub_out) == 50000
    print(f"\n  submission: mean={sub_pred.mean():.4f}  max={sub_pred.max():.4f}  ✅")

    elapsed = (time.time() - t0) / 60
    summary = {
        "version": "v36_test_aggressive",
        "rule_a": RULE_A,
        "rule_b_test": RULE_B_TEST,
        "pf_thr_a_training": pf_thr_a,
        "pf_thr_b_test": pf_thr_b_test,
        "oof_unchanged_from_v32": True,
        "stress_mae": stress_final, "overall_mae": overall_final,
        "v26_stress": V26_STRESS, "v26_overall": V26_OVERALL,
        "v32_stress": V32_STRESS, "v32_overall": V32_OVERALL,
        "delta_v32_stress": stress_final - V32_STRESS,
        "delta_v32_overall": overall_final - V32_OVERALL,
        "test_rule_b_rows": int(mask_b_te.sum()),
        "gamble": True,
        "elapsed_min": elapsed,
        "full_metrics": metrics if metrics else {},
    }
    with open(OUTPUT_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 70)
    print("V36 완료")
    print("=" * 70)
    print(f"  OOF stress:  {stress_final:.4f}  (= v32)")
    print(f"  OOF overall: {overall_final:.4f}  (= v32)")
    print(f"  Test Rule A: {mask_a_te.sum()} rows × scale={RULE_A['scale']}")
    print(f"  Test Rule B: {mask_b_te.sum()} rows × scale={RULE_B_TEST['scale']} (GAMBLE)")
    print(f"  Test pred mean: {sub_pred.mean():.4f} (v32 base mean: {sub['avg_delay_minutes_next_30m'].values.mean():.4f})")
    print(f"  elapsed: {elapsed:.1f} min")
    print()
    print("  ⚠ 제출 전략:")
    print("    1. v32 먼저 제출 (OOF 검증됨, safe)")
    print("    2. 남은 제출 기회 있으면 v36 시도 (gamble, 분포 이동 보정 시도)")


if __name__ == "__main__":
    main()
