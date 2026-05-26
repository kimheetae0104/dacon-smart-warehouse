"""
V32: Dual-Proxy Uplift (pack_full + sc_pred_max combined score)
v26 only uses sc_pred_max → misses scenarios with high pack saturation but moderate pred
v31 uses pack_full_sc_frac → improves stress but hurts overall

New approach: two-stage uplift
  Stage 1 (v26 rule):  sc_pred_max proxy  (already in v26 OOF → skip for OOF, apply to test)
  Stage 2 (new rule):  pack_full_sc_frac OR pack_full_max_consec_sc
    - Find rows NOT covered by stage 1 that have high pack saturation
    - Apply gentler uplift to these rows

OR: single-stage with combined proxy score
  score = 0.5 * norm(sc_pred_max) + 0.5 * norm(pack_full_sc_frac)

Baseline: v26 stress=9.6520, overall=8.5665
v31:      stress=9.6093, overall=8.6059
Target:   improve on v31 by finding a rule that hurts overall less
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, json, time
from pathlib import Path
import subprocess, sys

BASE        = Path(__file__).resolve().parent
DATA_DIR    = BASE.parent / "open (1)"
OUTPUT_DIR  = BASE / "submission_output_v32_dual_proxy"
STRESS_PATH = BASE / "stress_scenario_ids.csv"

V26_OOF = BASE / "submission_output_v26_temporal_proxy_uplift" / "oof_for_validation.csv"
V26_SUB = BASE / "submission_output_v26_temporal_proxy_uplift" / "submission.csv"

OUTPUT_DIR.mkdir(exist_ok=True)

V26_STRESS  = 9.6520
V26_OVERALL = 8.5665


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


def main():
    t0 = time.time()
    print("=" * 70)
    print("V32: Dual-Proxy Uplift (pack_full + sc_pred_max)")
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

    # ── 2. OOF / sub에 pack features 머지 ───────────────────────────────────
    print("[2] pack features 머지...")
    pf_cols = ["scenario_id", "scenario_step",
               "pack_full_sc_frac", "pack_full_max_consec_sc", "pack_full_consec"]
    oof = oof.merge(train_pf[pf_cols], on=["scenario_id", "scenario_step"], how="left")
    for c in ["pack_full_sc_frac", "pack_full_max_consec_sc", "pack_full_consec"]:
        oof[c] = oof[c].fillna(0)

    sub = sub.merge(
        test_pf[["ID", "pack_full_sc_frac", "pack_full_max_consec_sc", "pack_full_consec"]],
        on="ID", how="left"
    )
    for c in ["pack_full_sc_frac", "pack_full_max_consec_sc", "pack_full_consec"]:
        sub[c] = sub[c].fillna(0)

    # ── 3. 프록시 구성 ────────────────────────────────────────────────────────
    print("[3] 프록시 구성...")
    y_true    = oof["y_true_raw"].values
    pred_base = oof["pred_raw"].values
    scen_ids  = oof["scenario_id"].values

    stress_ids = set(pd.read_csv(STRESS_PATH)["scenario_id"].unique())
    sm_mask    = np.array([s in stress_ids for s in scen_ids])

    sc_max_map = {}
    for s, p in zip(scen_ids, pred_base):
        if s not in sc_max_map or p > sc_max_map[s]:
            sc_max_map[s] = p
    sc_pred_max = np.array([sc_max_map[s] for s in scen_ids], dtype=np.float32)

    pf_sc_frac = oof["pack_full_sc_frac"].values
    pf_max_sc  = oof["pack_full_max_consec_sc"].values

    # Normalize proxies to [0, 1] for combination
    def normalize(arr):
        mn, mx = arr.min(), arr.max()
        return (arr - mn) / max(mx - mn, 1e-6)

    sc_pred_max_norm = normalize(sc_pred_max)
    pf_sc_frac_norm  = normalize(pf_sc_frac)
    pf_max_sc_norm   = normalize(pf_max_sc)

    proxy_defs = [
        ("sc_pred_max",         sc_pred_max),
        ("pf_sc_frac",          pf_sc_frac),
        ("pf_max_consec_sc",    pf_max_sc),
        # Combined proxies
        ("combo_50_50",   0.5 * sc_pred_max_norm + 0.5 * pf_sc_frac_norm),
        ("combo_30_70",   0.3 * sc_pred_max_norm + 0.7 * pf_sc_frac_norm),
        ("combo_70_30",   0.7 * sc_pred_max_norm + 0.3 * pf_sc_frac_norm),
        ("combo_50_25_25", 0.5*sc_pred_max_norm + 0.25*pf_sc_frac_norm + 0.25*pf_max_sc_norm),
    ]

    best = {"stress_mae": V26_STRESS, "overall_mae": V26_OVERALL,
            "proxy_name": None, "proxy_thr": None,
            "pred_lo": None, "pred_hi": None, "scale": None, "rows": 0}
    results = []

    for proxy_name, proxy_vals in proxy_defs:
        for pq in [0.80, 0.85, 0.88, 0.90, 0.92, 0.95, 0.97]:
            proxy_thr = float(np.quantile(proxy_vals, pq))
            for pred_lo in [5, 10, 15, 20, 25, 30]:
                for pred_hi in [30, 35, 40, 45, 55, 62]:
                    if pred_lo >= pred_hi:
                        continue
                    for scale in [1.10, 1.20, 1.30, 1.50, 1.70, 2.00, 2.50]:
                        mask = (
                            (proxy_vals >= proxy_thr) &
                            (pred_base >= pred_lo) &
                            (pred_base <= pred_hi)
                        )
                        n_rows = int(mask.sum())
                        if n_rows < 10:
                            continue
                        pred_new = pred_base.copy()
                        pred_new[mask] = pred_base[mask] * scale
                        sm = float(np.mean(np.abs(y_true[sm_mask] - np.clip(pred_new[sm_mask], 0, None))))
                        om = float(np.mean(np.abs(y_true - np.clip(pred_new, 0, None))))
                        if om > V26_OVERALL + 0.12:
                            continue
                        results.append({
                            "proxy_name": proxy_name, "proxy_thr": proxy_thr,
                            "proxy_q": pq, "pred_lo": pred_lo, "pred_hi": pred_hi,
                            "scale": scale, "rows": n_rows,
                            "stress_mae": sm, "overall_mae": om
                        })
                        if sm < best["stress_mae"]:
                            best = {
                                "stress_mae": sm, "overall_mae": om,
                                "proxy_name": proxy_name, "proxy_thr": proxy_thr,
                                "proxy_q": pq, "pred_lo": pred_lo, "pred_hi": pred_hi,
                                "scale": scale, "rows": n_rows
                            }

    results_df = pd.DataFrame(results).sort_values("stress_mae") if results else pd.DataFrame()
    print(f"\n  [상위 15개 결과]")
    if len(results_df) > 0:
        print(f"  {'proxy':28s} {'q':5} {'lo':4} {'hi':4} {'sc':5} {'rows':6} {'stress':9} {'overall':9}")
        for _, row in results_df.head(15).iterrows():
            marker = " ← best" if row["stress_mae"] == best["stress_mae"] else ""
            print(f"  {row['proxy_name']:28s} {row['proxy_q']:5.2f} {row['pred_lo']:4.0f}"
                  f" {row['pred_hi']:4.0f} {row['scale']:5.2f} {row['rows']:6.0f}"
                  f" {row['stress_mae']:9.4f} {row['overall_mae']:9.4f}{marker}")

    # Also find best considering both stress and overall improvement
    print(f"\n  [stress+overall 동시 개선 규칙 (overall < {V26_OVERALL:.4f})]")
    dual_improve = results_df[
        (results_df["stress_mae"] < V26_STRESS) &
        (results_df["overall_mae"] < V26_OVERALL)
    ].head(10)
    if len(dual_improve) > 0:
        print(f"  {'proxy':28s} {'q':5} {'lo':4} {'hi':4} {'sc':5} {'rows':6} {'stress':9} {'overall':9}")
        for _, row in dual_improve.iterrows():
            print(f"  {row['proxy_name']:28s} {row['proxy_q']:5.2f} {row['pred_lo']:4.0f}"
                  f" {row['pred_hi']:4.0f} {row['scale']:5.2f} {row['rows']:6.0f}"
                  f" {row['stress_mae']:9.4f} {row['overall_mae']:9.4f}")
        # Use best dual-improve rule if it exists
        best_dual = dual_improve.iloc[0]
        print(f"\n  ★ 양쪽 동시 개선 발견!")
        best = {
            "stress_mae": best_dual["stress_mae"],
            "overall_mae": best_dual["overall_mae"],
            "proxy_name": best_dual["proxy_name"],
            "proxy_thr": best_dual["proxy_thr"],
            "proxy_q": best_dual["proxy_q"],
            "pred_lo": int(best_dual["pred_lo"]),
            "pred_hi": int(best_dual["pred_hi"]),
            "scale": best_dual["scale"],
            "rows": int(best_dual["rows"])
        }
    else:
        print("  없음 - stress_mae 최적 규칙 사용")

    if best["proxy_name"] is None:
        print("\n  ⚠ v26 대비 개선 없음")
        import shutil
        shutil.copy(V26_OOF, OUTPUT_DIR / "oof_for_validation.csv")
        shutil.copy(V26_SUB, OUTPUT_DIR / "submission.csv")
        return

    print(f"\n  최적: {best['proxy_name']}≥{best['proxy_thr']:.4f}(q={best['proxy_q']:.2f})"
          f"  pred∈[{best['pred_lo']},{best['pred_hi']}]  scale={best['scale']}  rows={best['rows']}")
    print(f"        stress={best['stress_mae']:.4f}  overall={best['overall_mae']:.4f}")
    print(f"        vs v26: stress {best['stress_mae']-V26_STRESS:+.4f}"
          f"  overall {best['overall_mae']-V26_OVERALL:+.4f}")

    # ── 4. OOF 생성 및 검증 ─────────────────────────────────────────────────
    print("\n[4] OOF 생성 및 검증...")
    proxy_lookup = dict(proxy_defs)
    proxy_vals_oof = proxy_lookup[best["proxy_name"]]
    apply_oof = (
        (proxy_vals_oof >= best["proxy_thr"]) &
        (pred_base >= best["pred_lo"]) &
        (pred_base <= best["pred_hi"])
    )
    oof_final = pred_base.copy()
    oof_final[apply_oof] = pred_base[apply_oof] * best["scale"]
    oof_final = np.clip(oof_final, 0, None)

    oof_val_df = pd.DataFrame({
        "scenario_id": scen_ids,
        "scenario_step": oof["scenario_step"].values,
        "y_true_raw": y_true,
        "pred_raw": oof_final,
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
        print(f"  overall_mae: {om_v:.4f}  (v26: {V26_OVERALL})  {om_v-V26_OVERALL:+.4f}"
              f"  {'✅' if om_v < V26_OVERALL else '—'}")
        print(f"  hybrid_mae:  {hm_v:.4f}")
        stress_final  = sm_v
        overall_final = om_v
    else:
        print("  ⚠ 검증 실패")
        stress_final  = best["stress_mae"]
        overall_final = best["overall_mae"]

    # ── 5. Submission 생성 ────────────────────────────────────────────────────
    print("\n[5] Submission 생성...")
    sub_pred = sub["avg_delay_minutes_next_30m"].values.copy()

    # Compute proxy for test
    sc_max_te = {}
    te_scen_ids = test_pf.set_index("ID").loc[sample["ID"]]["scenario_id"].values
    for s, p in zip(te_scen_ids, sub_pred):
        if s not in sc_max_te or p > sc_max_te[s]:
            sc_max_te[s] = p
    sc_pred_max_te = np.array([sc_max_te[s] for s in te_scen_ids], dtype=np.float32)

    sub_pf_frac   = sub.set_index("ID").loc[sample["ID"]]["pack_full_sc_frac"].values.astype(np.float32)
    sub_pf_max_sc = sub.set_index("ID").loc[sample["ID"]]["pack_full_max_consec_sc"].values.astype(np.float32)

    sc_pred_max_te_norm = (sc_pred_max_te - sc_pred_max.min()) / max(sc_pred_max.max() - sc_pred_max.min(), 1e-6)
    pf_frac_te_norm     = (sub_pf_frac - pf_sc_frac.min()) / max(pf_sc_frac.max() - pf_sc_frac.min(), 1e-6)
    pf_max_te_norm      = (sub_pf_max_sc - pf_max_sc.min()) / max(pf_max_sc.max() - pf_max_sc.min(), 1e-6)

    proxy_te_map = {
        "sc_pred_max":      sc_pred_max_te,
        "pf_sc_frac":       sub_pf_frac,
        "pf_max_consec_sc": sub_pf_max_sc,
        "combo_50_50":      0.5*sc_pred_max_te_norm + 0.5*pf_frac_te_norm,
        "combo_30_70":      0.3*sc_pred_max_te_norm + 0.7*pf_frac_te_norm,
        "combo_70_30":      0.7*sc_pred_max_te_norm + 0.3*pf_frac_te_norm,
        "combo_50_25_25":   0.5*sc_pred_max_te_norm + 0.25*pf_frac_te_norm + 0.25*pf_max_te_norm,
    }
    proxy_te_vals = proxy_te_map[best["proxy_name"]]

    # For combined proxies: use the same threshold (normalized space)
    # For raw proxies: use test's own quantile at best["proxy_q"]
    if best["proxy_name"].startswith("combo_"):
        test_proxy_thr = best["proxy_thr"]  # same normalized threshold
    else:
        test_proxy_thr = float(np.quantile(proxy_te_vals, best["proxy_q"]))

    apply_sub = (
        (proxy_te_vals >= test_proxy_thr) &
        (sub_pred >= best["pred_lo"]) &
        (sub_pred <= best["pred_hi"])
    )
    sub_pred[apply_sub] *= best["scale"]
    sub_pred = np.clip(sub_pred, 0, None)

    sub_out = sample[["ID"]].copy()
    sub_out["avg_delay_minutes_next_30m"] = sub_pred
    sub_out.to_csv(OUTPUT_DIR / "submission.csv", index=False)
    assert sub_out["avg_delay_minutes_next_30m"].isna().sum() == 0
    assert len(sub_out) == 50000
    print(f"  submission: mean={sub_pred.mean():.4f}  max={sub_pred.max():.4f}"
          f"  modified={apply_sub.sum()} rows  ✅")

    elapsed = (time.time() - t0) / 60
    verdict = "✅ 개선" if stress_final < V26_STRESS else "❌ 미개선"

    summary = {
        "version": "v32_dual_proxy",
        "best_rule": best,
        "stress_mae": stress_final, "overall_mae": overall_final,
        "v26_stress": V26_STRESS, "v26_overall": V26_OVERALL,
        "delta_stress": stress_final - V26_STRESS,
        "delta_overall": overall_final - V26_OVERALL,
        "elapsed_min": elapsed,
        "full_metrics": metrics if metrics else {},
    }
    with open(OUTPUT_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 70)
    print("V32 완료")
    print("=" * 70)
    print(f"  stress_mae:  {stress_final:.4f}  (v26: {V26_STRESS})  {stress_final-V26_STRESS:+.4f} {verdict}")
    print(f"  overall_mae: {overall_final:.4f}  (v26: {V26_OVERALL})  {overall_final-V26_OVERALL:+.4f}")
    print(f"  elapsed:     {elapsed:.1f} min")


if __name__ == "__main__":
    main()
