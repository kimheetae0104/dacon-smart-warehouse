"""
V33: Two-Stage Uplift
v32: pf_sc_frac proxy improves stress (-0.018) and overall (-0.0005) — best balanced
v32 targets pred∈[15,30]. Rows with pred∈[30,40] are missed (different range).

New: apply TWO non-overlapping rules sequentially:
  Rule A (v32): pf_sc_frac≥0.88, pred∈[15,30], scale=1.20  (catches low-pred saturated rows)
  Rule B (new): combo_30_70 proxy, pred∈[30,40], scale=1.30  (catches higher-pred stress rows)

The two pred ranges [15,30] and [30,40] are disjoint → minimal overlap.
Grid search over Rule B to maximize stress reduction while keeping overall near v26.

Baseline: v26 stress=9.6520, overall=8.5665
v32:      stress=9.6343, overall=8.5660
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, json, time
from pathlib import Path
import subprocess, sys

BASE        = Path(__file__).resolve().parent
DATA_DIR    = BASE.parent / "open (1)"
OUTPUT_DIR  = BASE / "submission_output_v33_two_stage_uplift"
STRESS_PATH = BASE / "stress_scenario_ids.csv"

V26_OOF = BASE / "submission_output_v26_temporal_proxy_uplift" / "oof_for_validation.csv"
V26_SUB = BASE / "submission_output_v26_temporal_proxy_uplift" / "submission.csv"

OUTPUT_DIR.mkdir(exist_ok=True)

V26_STRESS  = 9.6520
V26_OVERALL = 8.5665
V32_STRESS  = 9.6343
V32_OVERALL = 8.5660

# Fixed Rule A (from v32)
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


def normalize(arr, ref=None):
    if ref is None:
        ref = arr
    mn, mx = ref.min(), ref.max()
    return (arr - mn) / max(mx - mn, 1e-6)


def main():
    t0 = time.time()
    print("=" * 70)
    print("V33: Two-Stage Uplift")
    print("=" * 70)

    # ── 1. 데이터 로드 ──────────────────────────────────────────────────────
    print("[1] v26 OOF / submission 로드...")
    oof = pd.read_csv(V26_OOF)
    sub = pd.read_csv(V26_SUB)

    train_df = pd.read_csv(DATA_DIR / "train.csv",
                           usecols=["ID", "scenario_id", "pack_utilization"])
    test_df  = pd.read_csv(DATA_DIR / "test.csv",
                           usecols=["ID", "scenario_id", "pack_utilization"])
    sample   = pd.read_csv(DATA_DIR / "sample_submission.csv")

    train_df["scenario_step"] = train_df.groupby("scenario_id").cumcount() + 1
    test_df["scenario_step"]  = test_df.groupby("scenario_id").cumcount() + 1

    train_pf = compute_packfull_features(train_df)
    test_pf  = compute_packfull_features(test_df)

    # ── 2. pack features 머지 ──────────────────────────────────────────────
    pf_cols = ["scenario_id", "scenario_step", "pack_full_sc_frac", "pack_full_max_consec_sc"]
    oof = oof.merge(train_pf[pf_cols], on=["scenario_id", "scenario_step"], how="left")
    for c in ["pack_full_sc_frac", "pack_full_max_consec_sc"]:
        oof[c] = oof[c].fillna(0)

    sub = sub.merge(
        test_pf[["ID", "pack_full_sc_frac", "pack_full_max_consec_sc"]], on="ID", how="left"
    )
    for c in ["pack_full_sc_frac", "pack_full_max_consec_sc"]:
        sub[c] = sub[c].fillna(0)

    # ── 3. 기반 변수 계산 ──────────────────────────────────────────────────
    y_true    = oof["y_true_raw"].values
    pred_base = oof["pred_raw"].values
    scen_ids  = oof["scenario_id"].values

    stress_ids = set(pd.read_csv(STRESS_PATH)["scenario_id"].unique())
    sm_mask    = np.array([s in stress_ids for s in scen_ids])

    pf_sc_frac  = oof["pack_full_sc_frac"].values
    pf_max_sc   = oof["pack_full_max_consec_sc"].values

    sc_max_map = {}
    for s, p in zip(scen_ids, pred_base):
        if s not in sc_max_map or p > sc_max_map[s]:
            sc_max_map[s] = p
    sc_pred_max = np.array([sc_max_map[s] for s in scen_ids], dtype=np.float32)

    sc_pred_max_norm = normalize(sc_pred_max)
    pf_sc_frac_norm  = normalize(pf_sc_frac)
    pf_max_sc_norm   = normalize(pf_max_sc)
    combo_30_70      = 0.3 * sc_pred_max_norm + 0.7 * pf_sc_frac_norm

    # ── 4. Rule A 적용 (fixed, from v32) ───────────────────────────────────
    print("[2] Rule A 적용 (v32 고정 규칙)...")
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

    # ── 5. Rule B 탐색 ──────────────────────────────────────────────────────
    print("\n[3] Rule B 탐색 (Rule A 이후 적용)...")
    best_b = {"stress_mae": sm_a, "overall_mae": om_a,
              "proxy_name": None, "proxy_thr": None,
              "pred_lo": None, "pred_hi": None, "scale": None, "rows": 0}

    proxy_defs_b = [
        ("combo_30_70",    combo_30_70),
        ("sc_pred_max",    sc_pred_max),
        ("pf_max_consec",  pf_max_sc),
        ("pf_sc_frac",     pf_sc_frac),
    ]
    results_b = []

    for proxy_name, proxy_vals in proxy_defs_b:
        for pq in [0.80, 0.85, 0.88, 0.90, 0.92, 0.95]:
            proxy_thr = float(np.quantile(proxy_vals, pq))
            for pred_lo in [25, 30, 35, 40]:
                for pred_hi in [40, 45, 55, 62]:
                    if pred_lo >= pred_hi:
                        continue
                    for scale in [1.10, 1.20, 1.30, 1.50, 1.70, 2.00]:
                        # Apply Rule B on top of Rule A predictions
                        mask_b = (
                            (proxy_vals >= proxy_thr) &
                            (pred_after_a >= pred_lo) &
                            (pred_after_a <= pred_hi)
                        )
                        if mask_b.sum() < 10:
                            continue
                        # Avoid double-counting with rule A
                        # (rule A changed pred_after_a, so mask_b uses updated preds)
                        pred_ab = pred_after_a.copy()
                        pred_ab[mask_b] = pred_after_a[mask_b] * scale
                        sm = float(np.mean(np.abs(y_true[sm_mask] - np.clip(pred_ab[sm_mask], 0, None))))
                        om = float(np.mean(np.abs(y_true - np.clip(pred_ab, 0, None))))
                        if om > V26_OVERALL + 0.12:
                            continue
                        results_b.append({
                            "proxy_name": proxy_name, "proxy_thr": proxy_thr,
                            "proxy_q": pq, "pred_lo": pred_lo, "pred_hi": pred_hi,
                            "scale": scale, "rows": int(mask_b.sum()),
                            "stress_mae": sm, "overall_mae": om
                        })
                        if sm < best_b["stress_mae"]:
                            best_b = {
                                "stress_mae": sm, "overall_mae": om,
                                "proxy_name": proxy_name, "proxy_thr": proxy_thr,
                                "proxy_q": pq, "pred_lo": pred_lo, "pred_hi": pred_hi,
                                "scale": scale, "rows": int(mask_b.sum())
                            }

    results_b_df = pd.DataFrame(results_b).sort_values("stress_mae") if results_b else pd.DataFrame()
    print(f"\n  [Rule B 상위 10개 결과]")
    if len(results_b_df) > 0:
        print(f"  {'proxy':22s} {'q':5} {'lo':4} {'hi':4} {'sc':5} {'rows':6} {'stress':9} {'overall':9}")
        for _, row in results_b_df.head(10).iterrows():
            marker = " ← best" if row["stress_mae"] == best_b["stress_mae"] else ""
            print(f"  {row['proxy_name']:22s} {row['proxy_q']:5.2f} {row['pred_lo']:4.0f}"
                  f" {row['pred_hi']:4.0f} {row['scale']:5.2f} {row['rows']:6.0f}"
                  f" {row['stress_mae']:9.4f} {row['overall_mae']:9.4f}{marker}")
    else:
        print("  Rule B 개선 없음")

    # Choose final predictions
    if best_b["proxy_name"] is not None:
        # Apply both rules
        proxy_b_vals_map = dict(proxy_defs_b)
        proxy_b_vals = proxy_b_vals_map[best_b["proxy_name"]]
        mask_b_final = (
            (proxy_b_vals >= best_b["proxy_thr"]) &
            (pred_after_a >= best_b["pred_lo"]) &
            (pred_after_a <= best_b["pred_hi"])
        )
        oof_final = pred_after_a.copy()
        oof_final[mask_b_final] = pred_after_a[mask_b_final] * best_b["scale"]
        oof_final = np.clip(oof_final, 0, None)
        print(f"\n  Rule B 적용: {best_b['proxy_name']}≥{best_b['proxy_thr']:.4f}"
              f"  pred∈[{best_b['pred_lo']},{best_b['pred_hi']}]"
              f"  scale={best_b['scale']}  rows={best_b['rows']}")
        print(f"  최종: stress={best_b['stress_mae']:.4f}  overall={best_b['overall_mae']:.4f}")
        print(f"  vs v26: stress {best_b['stress_mae']-V26_STRESS:+.4f}"
              f"  overall {best_b['overall_mae']-V26_OVERALL:+.4f}")
        print(f"  vs v32: stress {best_b['stress_mae']-V32_STRESS:+.4f}"
              f"  overall {best_b['overall_mae']-V32_OVERALL:+.4f}")
    else:
        print("\n  Rule B 없음 → Rule A만 사용 (= v32)")
        oof_final = pred_after_a.copy()
        best_b["stress_mae"] = sm_a
        best_b["overall_mae"] = om_a

    # ── 6. OOF 검증 ─────────────────────────────────────────────────────────
    print("\n[4] OOF 생성 및 검증...")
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
        print(f"  stress_mae:  {sm_v:.4f}  (v26: {V26_STRESS})  {sm_v-V26_STRESS:+.4f}"
              f"  (v32: {V32_STRESS})  {sm_v-V32_STRESS:+.4f}"
              f"  {'✅' if sm_v < V32_STRESS else '—'}")
        print(f"  overall_mae: {om_v:.4f}  (v26: {V26_OVERALL})  {om_v-V26_OVERALL:+.4f}"
              f"  (v32: {V32_OVERALL})  {om_v-V32_OVERALL:+.4f}"
              f"  {'✅' if om_v < V26_OVERALL else '—'}")
        print(f"  hybrid_mae:  {hm_v:.4f}")
        stress_final  = sm_v
        overall_final = om_v
    else:
        print("  ⚠ 검증 실패")
        stress_final  = best_b["stress_mae"]
        overall_final = best_b["overall_mae"]

    # ── 7. Submission 생성 ────────────────────────────────────────────────────
    print("\n[5] Submission 생성...")
    sub_pred = sub["avg_delay_minutes_next_30m"].values.copy()

    # Apply Rule A to test
    sub_pf_frac = sub["pack_full_sc_frac"].values.astype(np.float32)
    apply_a_te = (sub_pf_frac >= pf_thr_a) & (sub_pred >= RULE_A["pred_lo"]) & (sub_pred <= RULE_A["pred_hi"])
    sub_pred[apply_a_te] *= RULE_A["scale"]
    print(f"  Rule A test: {apply_a_te.sum()} 행 수정")

    # Apply Rule B to test (if exists)
    if best_b["proxy_name"] is not None:
        sub_pf_max = sub["pack_full_max_consec_sc"].values.astype(np.float32)
        te_scen_ids = test_pf.set_index("ID").loc[sample["ID"]]["scenario_id"].values

        sc_max_te = {}
        for s, p in zip(te_scen_ids, sub_pred):
            if s not in sc_max_te or p > sc_max_te[s]:
                sc_max_te[s] = p
        sc_pred_max_te = np.array([sc_max_te[s] for s in te_scen_ids], dtype=np.float32)

        sub_pf_frac_te = sub.set_index("ID").loc[sample["ID"]]["pack_full_sc_frac"].values.astype(np.float32)
        sub_pf_max_te  = sub.set_index("ID").loc[sample["ID"]]["pack_full_max_consec_sc"].values.astype(np.float32)

        sc_pn_te  = normalize(sc_pred_max_te, ref=sc_pred_max)
        pf_fn_te  = normalize(sub_pf_frac_te, ref=pf_sc_frac)
        pf_mn_te  = normalize(sub_pf_max_te,  ref=pf_max_sc)
        combo_te  = 0.3 * sc_pn_te + 0.7 * pf_fn_te

        proxy_b_te_map = {
            "combo_30_70":    combo_te,
            "sc_pred_max":    sc_pred_max_te,
            "pf_max_consec":  sub_pf_max_te,
            "pf_sc_frac":     sub_pf_frac_te,
        }
        proxy_b_te = proxy_b_te_map.get(best_b["proxy_name"], np.zeros(len(sub_pred)))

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
    verdict_v26 = "✅" if stress_final < V26_STRESS else "❌"
    verdict_v32 = "✅" if stress_final < V32_STRESS else "—"

    summary = {
        "version": "v33_two_stage_uplift",
        "rule_a": RULE_A,
        "rule_b": best_b if best_b["proxy_name"] else {},
        "stress_mae": stress_final, "overall_mae": overall_final,
        "v26_stress": V26_STRESS, "v26_overall": V26_OVERALL,
        "v32_stress": V32_STRESS, "v32_overall": V32_OVERALL,
        "delta_v26_stress": stress_final - V26_STRESS,
        "delta_v32_stress": stress_final - V32_STRESS,
        "elapsed_min": elapsed,
        "full_metrics": metrics if metrics else {},
    }
    with open(OUTPUT_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 70)
    print("V33 완료")
    print("=" * 70)
    print(f"  stress_mae:  {stress_final:.4f}  vs v26 {stress_final-V26_STRESS:+.4f} {verdict_v26}"
          f"  vs v32 {stress_final-V32_STRESS:+.4f} {verdict_v32}")
    print(f"  overall_mae: {overall_final:.4f}  vs v26 {overall_final-V26_OVERALL:+.4f}")
    print(f"  elapsed:     {elapsed:.1f} min")


if __name__ == "__main__":
    main()
