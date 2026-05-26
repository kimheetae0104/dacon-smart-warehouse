"""
V26 Temporal Window Proxy Uplift
v25: scenario-level sc_pred_max proxy → stress -0.036, overall +0.052
새 접근: row-level temporal window proxy
  - 각 row의 ±2step 이웃 중 max pred → window_max_proxy
  - y>50인 stress rows의 90.8%가 window_max > 30
  - scenario-level보다 더 정밀한 row 선택 가능
  - 두 proxy(temporal + scenario)의 AND 조건도 탐색
baseline: v23 stress=9.6891, overall=8.5272
v25:     stress=9.6532, overall=8.5791
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, json, time
from pathlib import Path
import subprocess, sys

BASE        = Path(__file__).resolve().parent
DATA_DIR    = BASE.parent / "open (1)"
OUTPUT_DIR  = BASE / "submission_output_v26_temporal_proxy_uplift"
STRESS_PATH = BASE / "stress_scenario_ids.csv"

V23_OOF = BASE / "submission_output_v23_clean_actual_uplift" / "oof_for_validation.csv"
V23_SUB = BASE / "submission_output_v23_clean_actual_uplift" / "submission.csv"

OUTPUT_DIR.mkdir(exist_ok=True)

V23_STRESS  = 9.6891
V23_OVERALL = 8.5272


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


def add_temporal_proxy(df, pred_col, step_col="scenario_step", group_col="scenario_id"):
    """±2step 내 max pred를 temporal proxy로 추가"""
    df = df.sort_values([group_col, step_col]).copy()
    grp = df.groupby(group_col)[pred_col]
    df["tp_next1"] = grp.shift(-1)
    df["tp_next2"] = grp.shift(-2)
    df["tp_prev1"] = grp.shift(1)
    df["tp_prev2"] = grp.shift(2)
    df["window_max"] = df[[pred_col, "tp_next1", "tp_next2", "tp_prev1", "tp_prev2"]].max(axis=1)
    df["window_mean"] = df[[pred_col, "tp_next1", "tp_next2", "tp_prev1", "tp_prev2"]].mean(axis=1)
    # scenario-level도 유지
    df["sc_pred_max"] = grp.transform("max")
    df["sc_pred_mean"] = grp.transform("mean")
    df["sc_pred_frac_gt30"] = grp.transform(lambda x: (x > 30).mean())
    return df


def main():
    t0 = time.time()
    print("=" * 70)
    print("V26 Temporal Window Proxy Uplift")
    print("=" * 70)

    # ── 1. v23 OOF / submission 로드 ─────────────────────────────────────
    print("[1] v23 파일 로드...")
    oof = pd.read_csv(V23_OOF)
    sub = pd.read_csv(V23_SUB)

    test_df = pd.read_csv(DATA_DIR / "test.csv", usecols=["ID", "scenario_id"])
    id2scen = dict(zip(test_df["ID"], test_df["scenario_id"]))
    sub["scenario_id"] = sub["ID"].map(id2scen)
    # test에는 scenario_step 없음 → ID 기반 pseudo-step (순서 유지)
    sub["scenario_step"] = sub.groupby("scenario_id").cumcount()

    print(f"  OOF: {len(oof)} 행  Sub: {len(sub)} 행")

    # ── 2. temporal proxy 계산 ────────────────────────────────────────────
    print("[2] temporal proxy 계산...")
    oof = add_temporal_proxy(oof, "pred_raw", step_col="scenario_step")
    sub = add_temporal_proxy(sub, "avg_delay_minutes_next_30m", step_col="scenario_step")

    # proxy 비교 (OOF)
    stress_ids = set(pd.read_csv(STRESS_PATH)["scenario_id"].unique())
    sm_mask_oof = oof["scenario_id"].isin(stress_ids)
    print(f"\n  temporal proxy 비교 (OOF):")
    print(f"  {'피처':25s} {'스트레스':>12} {'일반':>12} {'비율':>8}")
    for col in ["window_max", "window_mean", "sc_pred_max", "sc_pred_frac_gt30"]:
        sv = oof.loc[sm_mask_oof, col].mean()
        nv = oof.loc[~sm_mask_oof, col].mean()
        ratio = sv / nv if nv > 0 else 0
        print(f"  {col:25s} {sv:12.4f} {nv:12.4f} {ratio:8.2f}x")

    # ── 3. 그리드 탐색 ────────────────────────────────────────────────────
    print("\n[3] 파라미터 탐색...")
    y_true    = oof["y_true_raw"].values
    pred_base = oof["pred_raw"].values
    scen_ids  = oof["scenario_id"].values
    sm_mask   = np.array([s in stress_ids for s in scen_ids])

    # proxy 후보: temporal window + scenario-level 조합
    proxy_defs = [
        # (name, values)
        ("window_max",      oof["window_max"].values),
        ("window_mean",     oof["window_mean"].values),
        ("sc_pred_max",     oof["sc_pred_max"].values),
        ("sc_pred_frac_gt30", oof["sc_pred_frac_gt30"].values),
        # AND 조합
        ("wmax_AND_scmax",  np.minimum(oof["window_max"].values, oof["sc_pred_max"].values)),
    ]

    best = {"stress_mae": V23_STRESS, "overall_mae": V23_OVERALL,
            "proxy_name": None, "proxy_thr": None,
            "pred_lo": None, "pred_hi": None, "scale": None, "rows": 0}

    results = []
    for proxy_name, proxy_vals in proxy_defs:
        for pq in [0.80, 0.85, 0.88, 0.90, 0.92, 0.95, 0.97]:
            proxy_thr = float(np.quantile(proxy_vals, pq))
            for pred_lo in [10, 15, 20, 25, 30]:
                for pred_hi in [40, 45, 55, 62, 80]:
                    if pred_lo >= pred_hi:
                        continue
                    for scale in [1.10, 1.20, 1.30, 1.50, 1.70, 2.00, 2.50, 3.00]:
                        apply_mask = (
                            (proxy_vals >= proxy_thr) &
                            (pred_base >= pred_lo) &
                            (pred_base <= pred_hi)
                        )
                        n_rows = int(apply_mask.sum())
                        if n_rows == 0:
                            continue

                        pred_new = pred_base.copy()
                        pred_new[apply_mask] = pred_base[apply_mask] * scale

                        sm = float(np.mean(np.abs(y_true[sm_mask] - np.clip(pred_new[sm_mask], 0, None))))
                        om = float(np.mean(np.abs(y_true - np.clip(pred_new, 0, None))))

                        if om > V23_OVERALL + 0.12:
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
        print(f"  {'proxy':22s} {'q':5} {'lo':4} {'hi':4} {'sc':5} {'rows':6} {'stress':9} {'overall':9}")
        for _, row in results_df.head(15).iterrows():
            marker = " ← best" if row["stress_mae"] == best["stress_mae"] else ""
            print(f"  {row['proxy_name']:22s} {row['proxy_q']:5.2f} {row['pred_lo']:4.0f} "
                  f"{row['pred_hi']:4.0f} {row['scale']:5.2f} {row['rows']:6.0f} "
                  f"{row['stress_mae']:9.4f} {row['overall_mae']:9.4f}{marker}")
    else:
        print("  결과 없음")

    if best["proxy_name"] is None:
        print(f"\n  ⚠ 개선 없음 → v23 그대로")
        import shutil
        shutil.copy(V23_OOF, OUTPUT_DIR / "oof_for_validation.csv")
        shutil.copy(V23_SUB, OUTPUT_DIR / "submission.csv")
        elapsed = (time.time() - t0) / 60
        print(f"  elapsed: {elapsed:.1f} min")
        return

    print(f"\n  최적: {best['proxy_name']}≥{best['proxy_thr']:.3f}(q={best['proxy_q']:.2f})"
          f"  pred∈[{best['pred_lo']},{best['pred_hi']}]  scale={best['scale']}  rows={best['rows']}")
    print(f"        stress_mae={best['stress_mae']:.4f}  overall_mae={best['overall_mae']:.4f}")
    print(f"        vs v23: stress {best['stress_mae']-V23_STRESS:+.4f}  overall {best['overall_mae']-V23_OVERALL:+.4f}")

    # ── 4. OOF 생성 및 검증 ───────────────────────────────────────────────
    print("\n[4] OOF 생성 및 검증...")
    proxy_vals_oof = dict(proxy_defs)[best["proxy_name"]]
    apply_oof = (
        (proxy_vals_oof >= best["proxy_thr"]) &
        (pred_base >= best["pred_lo"]) &
        (pred_base <= best["pred_hi"])
    )
    oof_final = pred_base.copy()
    oof_final[apply_oof] = pred_base[apply_oof] * best["scale"]

    print(f"  OOF 적용: {apply_oof.sum()} 행  stress 내: {apply_oof[sm_mask].sum()} 행")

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
        print(f"  stress_mae:  {sm_v:.4f}  (v23: {V23_STRESS})  {sm_v-V23_STRESS:+.4f} {'✅' if sm_v<V23_STRESS else '❌'}")
        print(f"  overall_mae: {om_v:.4f}  (v23: {V23_OVERALL})  {om_v-V23_OVERALL:+.4f}")
        print(f"  hybrid_mae:  {hm_v:.4f}")
        stress_final = sm_v
    else:
        print("  ⚠ 검증 실패 - OOF 수치 사용")
        stress_final = best["stress_mae"]
        metrics = None

    # ── 5. submission 생성 ───────────────────────────────────────────────
    print("\n[5] Submission 생성...")
    # sub proxy 계산 시 proxy_name에 따라 컬럼 선택
    proxy_col_map = {
        "window_max":      "window_max",
        "window_mean":     "window_mean",
        "sc_pred_max":     "sc_pred_max",
        "sc_pred_frac_gt30": "sc_pred_frac_gt30",
        "wmax_AND_scmax":  None,  # special case
    }
    if best["proxy_name"] == "wmax_AND_scmax":
        proxy_vals_sub = np.minimum(sub["window_max"].values, sub["sc_pred_max"].values)
    else:
        proxy_vals_sub = sub[proxy_col_map[best["proxy_name"]]].values

    sub_pred = sub["avg_delay_minutes_next_30m"].values.copy()
    apply_sub = (
        (proxy_vals_sub >= best["proxy_thr"]) &
        (sub_pred >= best["pred_lo"]) &
        (sub_pred <= best["pred_hi"])
    )
    sub_pred[apply_sub] *= best["scale"]
    sub_pred = np.clip(sub_pred, 0, None)

    sub_out = sub[["ID"]].copy()
    sub_out["avg_delay_minutes_next_30m"] = sub_pred
    sub_out.to_csv(OUTPUT_DIR / "submission.csv", index=False)
    assert sub_out["avg_delay_minutes_next_30m"].isna().sum() == 0
    assert len(sub_out) == 50000
    print(f"  submission: mean={sub_pred.mean():.4f}  max={sub_pred.max():.4f}  modified={apply_sub.sum()} rows  ✅")

    elapsed = (time.time() - t0) / 60
    verdict = "✅ 개선" if stress_final < V23_STRESS else "❌ 미개선"
    vs_v25 = "✅" if stress_final < 9.6532 else "❌"

    summary = {
        "version": "v26_temporal_proxy_uplift",
        "best_rule": {
            "proxy_name": best["proxy_name"], "proxy_q": best["proxy_q"],
            "proxy_thr": best["proxy_thr"], "pred_lo": best["pred_lo"],
            "pred_hi": best["pred_hi"], "scale": best["scale"],
            "rows_oof": int(apply_oof.sum()), "rows_sub": int(apply_sub.sum())
        },
        "stress_mae": stress_final,
        "v23_stress_mae": V23_STRESS,
        "v25_stress_mae": 9.6532,
        "delta_v23": stress_final - V23_STRESS,
        "delta_v25": stress_final - 9.6532,
        "elapsed_min": elapsed,
        "full_metrics": metrics,
    }
    with open(OUTPUT_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 70)
    print("V26 완료")
    print("=" * 70)
    print(f"  stress_mae:  {stress_final:.4f}  (v23: {V23_STRESS}) {stress_final-V23_STRESS:+.4f} {verdict}")
    print(f"  vs v25:      {stress_final-9.6532:+.4f} {vs_v25}")
    print(f"  elapsed:     {elapsed:.1f} min")


if __name__ == "__main__":
    main()
