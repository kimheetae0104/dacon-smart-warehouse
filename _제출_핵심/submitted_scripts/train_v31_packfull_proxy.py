"""
V31: pack_full_consec Raw-Feature Proxy Uplift
v26 used sc_pred_max (prediction proxy) → catches scenarios where pred is already high
New proxy: pack_full_consec = consecutive steps with pack_util ≥ 0.99
  - At consec ≥ 7, 34% of rows have y > 50 (verified in analysis)
  - Model systematically underpredicts sustained saturation (captures mean of y | x)
  - Raw-feature proxy is independent of prediction proxy → complementary uplift

Approach:
  1. Compute pack_full_consec from raw train.csv features
  2. Merge with v26 OOF via scenario_id + scenario_step
  3. Grid search: proxy = pack_full_consec (or combo with sc_pred_max)
  4. Apply same to test.csv predictions

Baseline: v26 stress=9.6520, overall=8.5665
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, json, time
from pathlib import Path
import subprocess, sys

BASE        = Path(__file__).resolve().parent
DATA_DIR    = BASE.parent / "open (1)"
OUTPUT_DIR  = BASE / "submission_output_v31_packfull_proxy"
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
    """Compute pack_full_consec and related features per row."""
    df = df.sort_values(["scenario_id", "scenario_step"]).copy()
    if "pack_utilization" not in df.columns:
        df["pack_full"] = 0.0
        df["pack_full_consec"] = 0.0
        df["pack_full_cumsum"] = 0.0
        df["pack_full_max_consec_sc"] = 0.0
        return df

    df["pack_full"] = (df["pack_utilization"] >= 0.99).astype(np.float32)

    # Consecutive full steps within scenario
    consec = np.zeros(len(df), dtype=np.float32)
    count = 0
    prev_scen = None
    for i, (scen, pf) in enumerate(zip(df["scenario_id"].values, df["pack_full"].values)):
        if scen != prev_scen:
            count = 0
            prev_scen = scen
        if pf > 0:
            count += 1
        else:
            count = 0
        consec[i] = count
    df["pack_full_consec"] = consec

    # Cumulative full steps in scenario
    df["pack_full_cumsum"] = df.groupby("scenario_id")["pack_full"].cumsum()

    # Scenario-level: max consecutive, total count, fraction
    sc_grp = df.groupby("scenario_id")
    df["pack_full_max_consec_sc"] = sc_grp["pack_full_consec"].transform("max")
    df["pack_full_sc_count"] = sc_grp["pack_full"].transform("sum")
    df["pack_full_sc_frac"] = sc_grp["pack_full"].transform("mean")

    return df


def main():
    t0 = time.time()
    print("=" * 70)
    print("V31: pack_full_consec Raw-Feature Proxy Uplift")
    print("=" * 70)

    # ── 1. v26 OOF / submission 로드 ─────────────────────────────────────
    print("[1] v26 OOF / submission 로드...")
    oof = pd.read_csv(V26_OOF)
    sub = pd.read_csv(V26_SUB)
    print(f"  OOF: {len(oof)} 행  Sub: {len(sub)} 행")

    # ── 2. 원시 피처에서 pack_full_consec 계산 ────────────────────────────
    print("[2] 원시 피처에서 pack_full_consec 계산...")
    train_df = pd.read_csv(DATA_DIR / "train.csv",
                           usecols=["ID", "scenario_id", "pack_utilization"])
    test_df  = pd.read_csv(DATA_DIR / "test.csv",
                           usecols=["ID", "scenario_id", "pack_utilization"])

    # scenario_step 추가 (정렬 순서로 1-indexed)
    train_df["scenario_step"] = train_df.groupby("scenario_id").cumcount() + 1
    test_df["scenario_step"]  = test_df.groupby("scenario_id").cumcount() + 1

    train_pf = compute_packfull_features(train_df)
    test_pf  = compute_packfull_features(test_df)

    # pack_full_consec 기본 통계
    stress_ids = set(pd.read_csv(STRESS_PATH)["scenario_id"].unique())
    sm_tr = train_pf["scenario_id"].isin(stress_ids)
    print(f"\n  train pack_full 통계:")
    for col in ["pack_full", "pack_full_consec", "pack_full_max_consec_sc"]:
        sv = train_pf.loc[sm_tr, col].mean()
        nv = train_pf.loc[~sm_tr, col].mean()
        print(f"  {col:30s}  stress={sv:.4f}  normal={nv:.4f}  ratio={sv/max(nv,1e-6):.2f}x")

    # ── 3. OOF에 pack_full_consec 머지 ────────────────────────────────────
    print("\n[3] OOF에 pack_full_consec 머지...")
    pf_cols = ["scenario_id", "scenario_step", "pack_full_consec",
               "pack_full_max_consec_sc", "pack_full_sc_frac", "pack_full_cumsum"]
    oof = oof.merge(train_pf[pf_cols], on=["scenario_id", "scenario_step"], how="left")
    missing = oof["pack_full_consec"].isna().sum()
    if missing > 0:
        print(f"  ⚠ pack_full_consec 머지 미스: {missing} 행 → 0으로 채움")
        oof[pf_cols[2:]] = oof[pf_cols[2:]].fillna(0)

    # Sub에도 머지 (test_pf에서 ID 기준으로 직접 조인)
    sample = pd.read_csv(DATA_DIR / "sample_submission.csv")
    pf_sub_cols = ["ID", "scenario_id", "pack_full_consec",
                   "pack_full_max_consec_sc", "pack_full_sc_frac"]
    sub = sub.merge(test_pf[pf_sub_cols], on="ID", how="left")
    sub[["pack_full_consec", "pack_full_max_consec_sc", "pack_full_sc_frac"]] = (
        sub[["pack_full_consec", "pack_full_max_consec_sc", "pack_full_sc_frac"]].fillna(0)
    )

    print(f"  OOF pack_full_consec 통계: mean={oof['pack_full_consec'].mean():.3f}"
          f"  max={oof['pack_full_consec'].max():.1f}"
          f"  >7: {(oof['pack_full_consec']>=7).mean():.3f}")
    print(f"  Test pack_full_consec 통계: mean={sub['pack_full_consec'].mean():.3f}"
          f"  max={sub['pack_full_consec'].max():.1f}"
          f"  >7: {(sub['pack_full_consec']>=7).mean():.3f}")

    # ── 4. y>50와 pack_full_consec 상관 분석 (OOF) ────────────────────────
    print("\n[4] OOF 분석: pack_full_consec vs y>50...")
    for thr in [3, 5, 7, 10]:
        mask = oof["pack_full_consec"] >= thr
        if mask.sum() > 0:
            frac_y50 = (oof.loc[mask, "y_true_raw"] > 50).mean()
            pred_mean = oof.loc[mask, "pred_raw"].mean()
            y_mean = oof.loc[mask, "y_true_raw"].mean()
            print(f"  consec≥{thr}: n={mask.sum()}  y>50_frac={frac_y50:.3f}"
                  f"  y_mean={y_mean:.2f}  pred_mean={pred_mean:.2f}"
                  f"  bias={pred_mean-y_mean:.2f}")

    # ── 5. 그리드 탐색 ────────────────────────────────────────────────────
    print("\n[5] 그리드 탐색...")
    y_true    = oof["y_true_raw"].values
    pred_base = oof["pred_raw"].values
    scen_ids  = oof["scenario_id"].values
    sm_mask   = np.array([s in stress_ids for s in scen_ids])

    # Proxy 후보
    pf_consec    = oof["pack_full_consec"].values
    pf_max_sc    = oof["pack_full_max_consec_sc"].values
    pf_sc_frac   = oof["pack_full_sc_frac"].values

    # sc_pred_max (v26 proxy) 재계산
    sc_max_map = {}
    for s, p in zip(scen_ids, pred_base):
        if s not in sc_max_map or p > sc_max_map[s]:
            sc_max_map[s] = p
    sc_pred_max = np.array([sc_max_map[s] for s in scen_ids], dtype=np.float32)

    proxy_defs = [
        ("pack_full_consec",     pf_consec),
        ("pack_full_max_consec_sc", pf_max_sc),
        ("pack_full_sc_frac",    pf_sc_frac),
        ("sc_pred_max",          sc_pred_max),
        # AND combos
        ("pf_consec_AND_scmax",  np.minimum(pf_consec / 10.0, sc_pred_max / 50.0)),
    ]

    best = {"stress_mae": V26_STRESS, "overall_mae": V26_OVERALL,
            "proxy_name": None, "proxy_thr": None,
            "pred_lo": None, "pred_hi": None, "scale": None, "rows": 0}
    results = []

    for proxy_name, proxy_vals in proxy_defs:
        for pq in [0.75, 0.80, 0.85, 0.88, 0.90, 0.92, 0.95, 0.97]:
            proxy_thr = float(np.quantile(proxy_vals, pq))
            for pred_lo in [5, 10, 15, 20, 25, 30]:
                for pred_hi in [30, 35, 40, 45, 55, 62, 80]:
                    if pred_lo >= pred_hi:
                        continue
                    for scale in [1.10, 1.20, 1.30, 1.50, 1.70, 2.00, 2.50, 3.00, 4.00]:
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
                        if om > V26_OVERALL + 0.15:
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
    else:
        print("  결과 없음")

    if best["proxy_name"] is None:
        print(f"\n  ⚠ v26 대비 개선 없음 → v26 그대로 복사")
        import shutil
        shutil.copy(V26_OOF, OUTPUT_DIR / "oof_for_validation.csv")
        shutil.copy(V26_SUB, OUTPUT_DIR / "submission.csv")
        elapsed = (time.time() - t0) / 60
        print(f"  elapsed: {elapsed:.1f} min")
        return

    print(f"\n  최적: {best['proxy_name']}≥{best['proxy_thr']:.3f}(q={best['proxy_q']:.2f})"
          f"  pred∈[{best['pred_lo']},{best['pred_hi']}]  scale={best['scale']}  rows={best['rows']}")
    print(f"        stress_mae={best['stress_mae']:.4f}  overall_mae={best['overall_mae']:.4f}")
    print(f"        vs v26: stress {best['stress_mae']-V26_STRESS:+.4f}"
          f"  overall {best['overall_mae']-V26_OVERALL:+.4f}")

    # ── 6. OOF 최종 생성 및 검증 ─────────────────────────────────────────
    print("\n[6] OOF 생성 및 검증...")
    proxy_lookup = dict(proxy_defs)
    proxy_vals_oof = proxy_lookup[best["proxy_name"]]
    apply_oof = (
        (proxy_vals_oof >= best["proxy_thr"]) &
        (pred_base >= best["pred_lo"]) &
        (pred_base <= best["pred_hi"])
    )
    oof_final = pred_base.copy()
    oof_final[apply_oof] = pred_base[apply_oof] * best["scale"]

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
              f"  {'✅' if sm_v < V26_STRESS else '❌'}")
        print(f"  overall_mae: {om_v:.4f}  (v26: {V26_OVERALL})  {om_v-V26_OVERALL:+.4f}")
        print(f"  hybrid_mae:  {hm_v:.4f}")
        stress_final  = sm_v
        overall_final = om_v
    else:
        print("  ⚠ 검증 실패")
        stress_final  = best["stress_mae"]
        overall_final = best["overall_mae"]

    # ── 7. Submission 생성 ────────────────────────────────────────────────
    print("\n[7] Submission 생성...")
    # Test proxy 계산
    if best["proxy_name"] == "sc_pred_max":
        sub_pred = sub["avg_delay_minutes_next_30m"].values.copy()
        sc_max_te = {}
        for s, p in zip(sub["scenario_id"].values, sub_pred):
            if s not in sc_max_te or p > sc_max_te[s]:
                sc_max_te[s] = p
        proxy_te = np.array([sc_max_te[s] for s in sub["scenario_id"].values], dtype=np.float32)
        test_proxy_thr = float(np.quantile(proxy_te, best["proxy_q"]))
    elif best["proxy_name"] == "pack_full_consec":
        proxy_te = sub["pack_full_consec"].values.astype(np.float32)
        test_proxy_thr = best["proxy_thr"]
    elif best["proxy_name"] == "pack_full_max_consec_sc":
        proxy_te = sub["pack_full_max_consec_sc"].values.astype(np.float32)
        test_proxy_thr = best["proxy_thr"]
    elif best["proxy_name"] == "pack_full_sc_frac":
        proxy_te = sub["pack_full_sc_frac"].values.astype(np.float32)
        test_proxy_thr = best["proxy_thr"]
    elif best["proxy_name"] == "pf_consec_AND_scmax":
        sub_pred = sub["avg_delay_minutes_next_30m"].values.copy()
        sc_max_te2 = {}
        for s, p in zip(sub["scenario_id"].values, sub_pred):
            if s not in sc_max_te2 or p > sc_max_te2[s]:
                sc_max_te2[s] = p
        sc_pred_max_te = np.array([sc_max_te2[s] for s in sub["scenario_id"].values], dtype=np.float32)
        proxy_te = np.minimum(
            sub["pack_full_consec"].values.astype(np.float32) / 10.0,
            sc_pred_max_te / 50.0
        )
        test_proxy_thr = best["proxy_thr"]
    else:
        proxy_te = np.zeros(len(sub), dtype=np.float32)
        test_proxy_thr = best["proxy_thr"]

    sub_pred = sub["avg_delay_minutes_next_30m"].values.copy()
    apply_sub = (
        (proxy_te  >= test_proxy_thr) &
        (sub_pred  >= best["pred_lo"]) &
        (sub_pred  <= best["pred_hi"])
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
        "version": "v31_packfull_proxy",
        "best_rule": best,
        "stress_mae": stress_final,
        "overall_mae": overall_final,
        "v26_stress": V26_STRESS, "v26_overall": V26_OVERALL,
        "delta_stress": stress_final - V26_STRESS,
        "delta_overall": overall_final - V26_OVERALL,
        "elapsed_min": elapsed,
        "full_metrics": metrics if metrics else {},
    }
    with open(OUTPUT_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 70)
    print("V31 완료")
    print("=" * 70)
    print(f"  stress_mae:  {stress_final:.4f}  (v26: {V26_STRESS})  {stress_final-V26_STRESS:+.4f} {verdict}")
    print(f"  overall_mae: {overall_final:.4f}  (v26: {V26_OVERALL})  {overall_final-V26_OVERALL:+.4f}")
    print(f"  elapsed:     {elapsed:.1f} min")


if __name__ == "__main__":
    main()
