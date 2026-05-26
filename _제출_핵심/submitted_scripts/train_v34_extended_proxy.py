"""
V34: Extended Proxy with Dual-Improve Constraint
v32: pf_sc_frac proxy → stress=-0.018, overall=-0.0005 (BOTH improved vs v26)
v33: two-stage rules → stress=-0.131 but overall=+0.054 (hurts overall)

New idea: extend proxy with charge_queue + order_inflow scenario averages.
These features are known to be +39% / +52% higher in test → good at identifying
high-load (distribution-shifted) scenarios.

Rule A: fixed from v32 (pf_sc_frac≥0.88, pred∈[15,30], scale=1.20)
Rule B: grid search with STRICT constraint — must improve BOTH stress AND overall vs v32.
If no dual-improve Rule B found, fall back to Rule A only (= v32).

Extended proxies:
  - charge_queue_sc_mean: scenario-level mean of charge_queue
  - order_inflow_sc_mean: scenario-level mean of order_inflow
  - pf_sc_frac: pack_full_sc_frac (same as v32)
  - combo_all: 0.4*norm(sc_pred_max) + 0.3*norm(pf_sc_frac) + 0.3*norm(cq_mean)

Baseline v26: stress=9.6520, overall=8.5665
v32:          stress=9.6343, overall=8.5660
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, json, time
from pathlib import Path
import subprocess, sys

BASE        = Path(__file__).resolve().parent
DATA_DIR    = BASE.parent / "open (1)"
OUTPUT_DIR  = BASE / "submission_output_v34_extended_proxy"
STRESS_PATH = BASE / "stress_scenario_ids.csv"

V26_OOF = BASE / "submission_output_v26_temporal_proxy_uplift" / "oof_for_validation.csv"
V26_SUB = BASE / "submission_output_v26_temporal_proxy_uplift" / "submission.csv"

OUTPUT_DIR.mkdir(exist_ok=True)

V26_STRESS  = 9.6520
V26_OVERALL = 8.5665
V32_STRESS  = 9.6343
V32_OVERALL = 8.5660

RULE_A = {"proxy": "pf_sc_frac", "thr_q": 0.97, "pred_lo": 15, "pred_hi": 30, "scale": 1.20}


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


def compute_packfull_features(df):
    df = df.sort_values(["scenario_id", "scenario_step"]).copy()
    if "pack_utilization" not in df.columns:
        df["pack_full"] = 0.0
        df["pack_full_consec"] = 0.0
        df["pack_full_sc_frac"] = 0.0
        df["pack_full_max_consec_sc"] = 0.0
        return df
    df["pack_full"] = (df["pack_utilization"] >= 0.99).astype(np.float32)
    consec = np.zeros(len(df), dtype=np.float32)
    count = 0
    prev_scen = None
    for i, (scen, pf) in enumerate(zip(df["scenario_id"].values, df["pack_full"].values)):
        if scen != prev_scen:
            count = 0
            prev_scen = scen
        count = (count + 1) * int(pf > 0)
        consec[i] = count
    df["pack_full_consec"] = consec
    sc_grp = df.groupby("scenario_id")
    df["pack_full_max_consec_sc"] = sc_grp["pack_full_consec"].transform("max")
    df["pack_full_sc_frac"] = sc_grp["pack_full"].transform("mean")
    return df


def add_scenario_load_features(df):
    """Add scenario-level mean of charge_queue_length and order_inflow_15m."""
    sc_grp = df.groupby("scenario_id")
    if "charge_queue_length" in df.columns:
        df["cq_sc_mean"] = sc_grp["charge_queue_length"].transform("mean")
        df["cq_sc_max"]  = sc_grp["charge_queue_length"].transform("max")
    else:
        df["cq_sc_mean"] = 0.0
        df["cq_sc_max"]  = 0.0
    if "order_inflow_15m" in df.columns:
        df["oi_sc_mean"] = sc_grp["order_inflow_15m"].transform("mean")
    else:
        df["oi_sc_mean"] = 0.0
    return df


def normalize(arr, ref=None):
    if ref is None:
        ref = arr
    mn, mx = ref.min(), ref.max()
    return (arr - mn) / max(mx - mn, 1e-6)


def main():
    t0 = time.time()
    print("=" * 70)
    print("V34: Extended Proxy with Dual-Improve Constraint")
    print("=" * 70)

    # ── 1. 데이터 로드 ────────────────────────────────────────────────────────
    print("[1] 데이터 로드...")
    oof = pd.read_csv(V26_OOF)
    sub = pd.read_csv(V26_SUB)

    # Correct column names from train.csv
    LOAD_COLS = ["ID", "scenario_id", "pack_utilization", "charge_queue_length", "order_inflow_15m"]
    train_df = pd.read_csv(DATA_DIR / "train.csv", usecols=LOAD_COLS)
    test_df  = pd.read_csv(DATA_DIR / "test.csv",  usecols=LOAD_COLS)
    sample   = pd.read_csv(DATA_DIR / "sample_submission.csv")

    train_df["scenario_step"] = train_df.groupby("scenario_id").cumcount() + 1
    test_df["scenario_step"]  = test_df.groupby("scenario_id").cumcount() + 1

    print(f"  train: {len(train_df)} rows,  test: {len(test_df)} rows")

    # ── 2. Feature 계산 ───────────────────────────────────────────────────────
    print("[2] Feature 계산...")
    train_pf = compute_packfull_features(train_df)
    test_pf  = compute_packfull_features(test_df)

    train_pf = add_scenario_load_features(train_pf)
    test_pf  = add_scenario_load_features(test_pf)

    # ── 3. OOF merge ─────────────────────────────────────────────────────────
    pf_cols = ["scenario_id", "scenario_step",
               "pack_full_sc_frac", "pack_full_max_consec_sc",
               "cq_sc_mean", "cq_sc_max", "oi_sc_mean"]
    oof = oof.merge(train_pf[pf_cols], on=["scenario_id", "scenario_step"], how="left")
    for c in ["pack_full_sc_frac", "pack_full_max_consec_sc", "cq_sc_mean", "cq_sc_max", "oi_sc_mean"]:
        oof[c] = oof[c].fillna(0)

    sub_pf_cols = ["ID", "pack_full_sc_frac", "pack_full_max_consec_sc",
                   "cq_sc_mean", "cq_sc_max", "oi_sc_mean"]
    sub = sub.merge(test_pf[sub_pf_cols], on="ID", how="left")
    for c in ["pack_full_sc_frac", "pack_full_max_consec_sc", "cq_sc_mean", "cq_sc_max", "oi_sc_mean"]:
        sub[c] = sub[c].fillna(0)

    # ── 4. 기반 변수 계산 ─────────────────────────────────────────────────────
    y_true    = oof["y_true_raw"].values
    pred_base = oof["pred_raw"].values
    scen_ids  = oof["scenario_id"].values

    stress_ids = set(pd.read_csv(STRESS_PATH)["scenario_id"].unique())
    sm_mask    = np.array([s in stress_ids for s in scen_ids])

    pf_sc_frac  = oof["pack_full_sc_frac"].values
    pf_max_sc   = oof["pack_full_max_consec_sc"].values
    cq_sc_mean  = oof["cq_sc_mean"].values
    cq_sc_max   = oof["cq_sc_max"].values
    oi_sc_mean  = oof["oi_sc_mean"].values

    sc_max_map = {}
    for s, p in zip(scen_ids, pred_base):
        if s not in sc_max_map or p > sc_max_map[s]:
            sc_max_map[s] = p
    sc_pred_max = np.array([sc_max_map[s] for s in scen_ids], dtype=np.float32)

    # Normalized proxies
    sc_pred_max_norm = normalize(sc_pred_max)
    pf_sc_frac_norm  = normalize(pf_sc_frac)
    pf_max_sc_norm   = normalize(pf_max_sc)
    cq_mean_norm     = normalize(cq_sc_mean)
    cq_max_norm      = normalize(cq_sc_max)
    oi_mean_norm     = normalize(oi_sc_mean)

    # Composite proxies
    combo_30_70     = 0.3 * sc_pred_max_norm + 0.7 * pf_sc_frac_norm
    combo_all       = 0.3 * sc_pred_max_norm + 0.3 * pf_sc_frac_norm + 0.4 * cq_mean_norm
    combo_cq_pf     = 0.5 * cq_mean_norm + 0.5 * pf_sc_frac_norm
    combo_oi_cq     = 0.5 * oi_mean_norm + 0.5 * cq_mean_norm
    combo_pred_cq   = 0.4 * sc_pred_max_norm + 0.6 * cq_mean_norm

    print(f"  cq_sc_mean: mean={cq_sc_mean.mean():.2f}  p90={np.quantile(cq_sc_mean, 0.9):.2f}  max={cq_sc_mean.max():.2f}")
    print(f"  oi_sc_mean: mean={oi_sc_mean.mean():.2f}  p90={np.quantile(oi_sc_mean, 0.9):.2f}  max={oi_sc_mean.max():.2f}")
    print(f"  pf_sc_frac: mean={pf_sc_frac.mean():.4f}  p90={np.quantile(pf_sc_frac, 0.9):.4f}")

    # ── 5. Rule A 적용 (fixed, from v32) ──────────────────────────────────────
    print("\n[3] Rule A 적용 (v32 고정 규칙)...")
    pf_thr_a = float(np.quantile(pf_sc_frac, RULE_A["thr_q"]))
    mask_a = (
        (pf_sc_frac >= pf_thr_a) &
        (pred_base >= RULE_A["pred_lo"]) &
        (pred_base <= RULE_A["pred_hi"])
    )
    pred_after_a = pred_base.copy()
    pred_after_a[mask_a] = pred_base[mask_a] * RULE_A["scale"]
    print(f"  Rule A: pf_sc_frac≥{pf_thr_a:.4f}  pred∈[{RULE_A['pred_lo']},{RULE_A['pred_hi']}]"
          f"  scale={RULE_A['scale']}  rows={mask_a.sum()}")
    sm_a = float(np.mean(np.abs(y_true[sm_mask] - np.clip(pred_after_a[sm_mask], 0, None))))
    om_a = float(np.mean(np.abs(y_true - np.clip(pred_after_a, 0, None))))
    print(f"  After Rule A: stress={sm_a:.4f}  overall={om_a:.4f}")

    # ── 6. Rule B 탐색 (strict dual-improve: both < v32) ───────────────────────
    print("\n[4] Rule B 탐색 (strict dual-improve constraint — both < v32)...")
    best_b = {"stress_mae": sm_a, "overall_mae": om_a,
              "proxy_name": None, "proxy_thr": None,
              "pred_lo": None, "pred_hi": None, "scale": None, "rows": 0}

    proxy_defs_b = [
        ("combo_30_70",   combo_30_70),
        ("combo_all",     combo_all),
        ("combo_cq_pf",   combo_cq_pf),
        ("combo_pred_cq", combo_pred_cq),
        ("cq_mean",       cq_sc_mean),
        ("cq_max",        cq_sc_max),
        ("pf_sc_frac",    pf_sc_frac),
        ("pf_max_consec", pf_max_sc),
        ("sc_pred_max",   sc_pred_max),
    ]

    results_b = []

    for proxy_name, proxy_vals in proxy_defs_b:
        quantile_list = [0.80, 0.85, 0.88, 0.90, 0.92, 0.93, 0.95, 0.97]
        for pq in quantile_list:
            proxy_thr = float(np.quantile(proxy_vals, pq))
            for pred_lo in [20, 25, 30, 35, 40, 45]:
                for pred_hi in [35, 40, 45, 50, 55, 65]:
                    if pred_lo >= pred_hi:
                        continue
                    for scale in [1.05, 1.10, 1.15, 1.20, 1.25, 1.30, 1.40, 1.50]:
                        mask_b = (
                            (proxy_vals >= proxy_thr) &
                            (pred_after_a >= pred_lo) &
                            (pred_after_a <= pred_hi)
                        )
                        if mask_b.sum() < 10:
                            continue
                        pred_ab = pred_after_a.copy()
                        pred_ab[mask_b] = pred_after_a[mask_b] * scale
                        sm = float(np.mean(np.abs(y_true[sm_mask] - np.clip(pred_ab[sm_mask], 0, None))))
                        om = float(np.mean(np.abs(y_true - np.clip(pred_ab, 0, None))))
                        # STRICT: must improve both vs v32
                        if sm >= V32_STRESS or om >= V32_OVERALL:
                            continue
                        results_b.append({
                            "proxy_name": proxy_name, "proxy_thr": proxy_thr,
                            "proxy_q": pq, "pred_lo": pred_lo, "pred_hi": pred_hi,
                            "scale": scale, "rows": int(mask_b.sum()),
                            "stress_mae": sm, "overall_mae": om,
                            "sum_improve": (V32_STRESS - sm) + (V32_OVERALL - om)
                        })

    results_b_df = pd.DataFrame(results_b) if results_b else pd.DataFrame()

    if len(results_b_df) > 0:
        # Sort by combined improvement (stress weight 2x)
        results_b_df["combined_score"] = (
            2.0 * (V32_STRESS  - results_b_df["stress_mae"]) +
            1.0 * (V32_OVERALL - results_b_df["overall_mae"])
        )
        results_b_df = results_b_df.sort_values("combined_score", ascending=False)

        print(f"\n  [Rule B 상위 15개 (dual-improve only)]")
        print(f"  {'proxy':22s} {'q':5} {'lo':4} {'hi':4} {'sc':5} {'rows':6} {'stress':9} {'overall':9} {'Δs':8} {'Δo':8}")
        for _, row in results_b_df.head(15).iterrows():
            ds = row["stress_mae"] - V32_STRESS
            do = row["overall_mae"] - V32_OVERALL
            print(f"  {row['proxy_name']:22s} {row['proxy_q']:5.2f} {row['pred_lo']:4.0f}"
                  f" {row['pred_hi']:4.0f} {row['scale']:5.2f} {row['rows']:6.0f}"
                  f" {row['stress_mae']:9.4f} {row['overall_mae']:9.4f} {ds:+8.4f} {do:+8.4f}")

        # Choose best: maximize combined score (2×stress + 1×overall)
        top = results_b_df.iloc[0]
        best_b = {
            "stress_mae": float(top["stress_mae"]),
            "overall_mae": float(top["overall_mae"]),
            "proxy_name": top["proxy_name"],
            "proxy_thr": float(top["proxy_thr"]),
            "proxy_q": float(top["proxy_q"]),
            "pred_lo": float(top["pred_lo"]),
            "pred_hi": float(top["pred_hi"]),
            "scale": float(top["scale"]),
            "rows": int(top["rows"])
        }
        print(f"\n  Best Rule B: {best_b['proxy_name']}≥{best_b['proxy_thr']:.4f}(q={best_b['proxy_q']})"
              f"  pred∈[{best_b['pred_lo']},{best_b['pred_hi']}]  scale={best_b['scale']}  rows={best_b['rows']}")
        print(f"  stress={best_b['stress_mae']:.4f}  overall={best_b['overall_mae']:.4f}")
        print(f"  vs v32: stress {best_b['stress_mae']-V32_STRESS:+.4f}  overall {best_b['overall_mae']-V32_OVERALL:+.4f}  ✅✅")
    else:
        print("  Rule B 없음 — dual-improve 조건을 만족하는 규칙이 없음")
        print("  → Rule A만 적용 (= v32와 동일)")

    # ── 7. 최종 OOF 예측 ──────────────────────────────────────────────────────
    print("\n[5] 최종 OOF 생성...")
    if best_b["proxy_name"] is not None:
        proxy_b_map = dict(proxy_defs_b)
        proxy_b_vals = proxy_b_map[best_b["proxy_name"]]
        mask_b_final = (
            (proxy_b_vals >= best_b["proxy_thr"]) &
            (pred_after_a >= best_b["pred_lo"]) &
            (pred_after_a <= best_b["pred_hi"])
        )
        oof_final = pred_after_a.copy()
        oof_final[mask_b_final] = pred_after_a[mask_b_final] * best_b["scale"]
        oof_final = np.clip(oof_final, 0, None)
        stress_final  = best_b["stress_mae"]
        overall_final = best_b["overall_mae"]
        used_rule_b   = True
    else:
        oof_final = np.clip(pred_after_a, 0, None)
        stress_final  = sm_a
        overall_final = om_a
        used_rule_b   = False

    # ── 8. OOF 검증 ──────────────────────────────────────────────────────────
    print("\n[6] OOF 검증...")
    oof_val_df = pd.DataFrame({
        "scenario_id":   scen_ids,
        "scenario_step": oof["scenario_step"].values,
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
        print(f"  stress_mae:  {sm_v:.4f}  vs v26 {sm_v-V26_STRESS:+.4f}  vs v32 {sm_v-V32_STRESS:+.4f}"
              f"  {'✅' if sm_v < V32_STRESS else '—'}")
        print(f"  overall_mae: {om_v:.4f}  vs v26 {om_v-V26_OVERALL:+.4f}  vs v32 {om_v-V32_OVERALL:+.4f}"
              f"  {'✅' if om_v < V32_OVERALL else '—'}")
        print(f"  hybrid_mae:  {hm_v:.4f}")
        stress_final  = sm_v
        overall_final = om_v
    else:
        print("  ⚠ 검증 실패")

    # ── 9. Submission 생성 ────────────────────────────────────────────────────
    print("\n[7] Submission 생성...")
    sub_pred = sub["avg_delay_minutes_next_30m"].values.copy()

    # Apply Rule A to test
    sub_pf_frac_te = sub["pack_full_sc_frac"].values.astype(np.float32)
    apply_a_te = (
        (sub_pf_frac_te >= pf_thr_a) &
        (sub_pred >= RULE_A["pred_lo"]) &
        (sub_pred <= RULE_A["pred_hi"])
    )
    sub_pred[apply_a_te] *= RULE_A["scale"]
    print(f"  Rule A test: {apply_a_te.sum()} 행 수정")

    # Apply Rule B to test (if found)
    if used_rule_b:
        te_scen_ids = test_pf.set_index("ID").loc[sample["ID"]]["scenario_id"].values

        sc_max_te = {}
        for s, p in zip(te_scen_ids, sub_pred):
            if s not in sc_max_te or p > sc_max_te[s]:
                sc_max_te[s] = p
        sc_pred_max_te = np.array([sc_max_te[s] for s in te_scen_ids], dtype=np.float32)

        sub_cq_te = sub.set_index("ID").loc[sample["ID"]]["cq_sc_mean"].values.astype(np.float32)
        sub_pf_te = sub.set_index("ID").loc[sample["ID"]]["pack_full_sc_frac"].values.astype(np.float32)
        sub_pm_te = sub.set_index("ID").loc[sample["ID"]]["pack_full_max_consec_sc"].values.astype(np.float32)
        sub_oi_te = sub.set_index("ID").loc[sample["ID"]]["oi_sc_mean"].values.astype(np.float32)

        sc_pn_te = normalize(sc_pred_max_te, ref=sc_pred_max)
        pf_fn_te = normalize(sub_pf_te, ref=pf_sc_frac)
        cq_mn_te = normalize(sub_cq_te, ref=cq_sc_mean)
        oi_mn_te = normalize(sub_oi_te, ref=oi_sc_mean)

        proxy_b_te_map = {
            "combo_30_70":   0.3 * sc_pn_te + 0.7 * pf_fn_te,
            "combo_all":     0.3 * sc_pn_te + 0.3 * pf_fn_te + 0.4 * cq_mn_te,
            "combo_cq_pf":   0.5 * cq_mn_te + 0.5 * pf_fn_te,
            "combo_pred_cq": 0.4 * sc_pn_te + 0.6 * cq_mn_te,
            "cq_mean":       sub_cq_te,
            "cq_max":        sub.set_index("ID").loc[sample["ID"]]["cq_sc_max"].values.astype(np.float32),
            "pf_sc_frac":    sub_pf_te,
            "pf_max_consec": sub_pm_te,
            "sc_pred_max":   sc_pred_max_te,
        }
        proxy_b_te = proxy_b_te_map.get(best_b["proxy_name"], np.zeros(len(sub_pred)))

        # For combo proxies: use training threshold directly
        # For raw features: use quantile from test distribution (to account for shift)
        if best_b["proxy_name"].startswith("combo"):
            test_thr_b = best_b["proxy_thr"]
        else:
            test_thr_b = float(np.quantile(proxy_b_te, best_b["proxy_q"]))

        apply_b_te = (
            (proxy_b_te >= test_thr_b) &
            (sub_pred >= best_b["pred_lo"]) &
            (sub_pred <= best_b["pred_hi"])
        )
        sub_pred[apply_b_te] *= best_b["scale"]
        print(f"  Rule B test: {apply_b_te.sum()} 행 수정")

    sub_pred = np.clip(sub_pred, 0, None)
    sub_out = sample[["ID"]].copy()
    sub_out["avg_delay_minutes_next_30m"] = sub_pred
    sub_out.to_csv(OUTPUT_DIR / "submission.csv", index=False)
    assert sub_out["avg_delay_minutes_next_30m"].isna().sum() == 0
    assert len(sub_out) == 50000
    print(f"  submission: mean={sub_pred.mean():.4f}  max={sub_pred.max():.4f}  ✅")

    elapsed = (time.time() - t0) / 60

    summary = {
        "version": "v34_extended_proxy",
        "rule_a": RULE_A,
        "rule_b": best_b if used_rule_b else {},
        "used_rule_b": used_rule_b,
        "stress_mae": stress_final, "overall_mae": overall_final,
        "v26_stress": V26_STRESS, "v26_overall": V26_OVERALL,
        "v32_stress": V32_STRESS, "v32_overall": V32_OVERALL,
        "delta_v26_stress": stress_final - V26_STRESS,
        "delta_v26_overall": overall_final - V26_OVERALL,
        "delta_v32_stress": stress_final - V32_STRESS,
        "delta_v32_overall": overall_final - V32_OVERALL,
        "elapsed_min": elapsed,
        "full_metrics": metrics if metrics else {},
    }
    with open(OUTPUT_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 70)
    print("V34 완료")
    print("=" * 70)
    if used_rule_b:
        verdict = "✅✅ BOTH IMPROVED vs v32" if (stress_final < V32_STRESS and overall_final < V32_OVERALL) else "—"
    else:
        verdict = "= v32 (Rule B 없음)"
    print(f"  stress_mae:  {stress_final:.4f}  vs v26 {stress_final-V26_STRESS:+.4f}  vs v32 {stress_final-V32_STRESS:+.4f}")
    print(f"  overall_mae: {overall_final:.4f}  vs v26 {overall_final-V26_OVERALL:+.4f}  vs v32 {overall_final-V32_OVERALL:+.4f}")
    print(f"  verdict: {verdict}")
    print(f"  elapsed: {elapsed:.1f} min")


if __name__ == "__main__":
    main()
