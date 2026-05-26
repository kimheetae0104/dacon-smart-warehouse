"""
V25 Prediction-Proxy Uplift
v24 실패 원인: AUC=0.59 (외부 피처로 stress 시나리오 구분 불가)
새 접근: 모델 예측값 자체가 스트레스 프록시
  - 시나리오별 mean(pred), max(pred), fraction(pred>thr) 계산
  - 예측값 기반 스트레스 프록시가 높은 시나리오의 중간 예측(pred 15-62) 업리프트
  - OOF/test 동일한 방법으로 프록시 계산 (분포 정합)
baseline: v23 stress_mae=9.6891, overall_mae=8.5272
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, json, time
from pathlib import Path
import subprocess, sys

BASE        = Path(__file__).resolve().parent
DATA_DIR    = BASE.parent / "open (1)"
OUTPUT_DIR  = BASE / "submission_output_v25_pred_proxy_uplift"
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
        print("  [validation error]", r.stderr[:300])
        return None
    try:
        return json.loads(r.stdout)
    except Exception:
        # stdout에 다른 내용이 섞이면 json만 추출
        for line in r.stdout.strip().split("\n"):
            try:
                return json.loads(line)
            except Exception:
                pass
        return None


def add_scenario_proxy(df, pred_col, proxy_thresholds=(20, 30, 40)):
    """시나리오별 예측 기반 스트레스 프록시 추가"""
    grp = df.groupby("scenario_id")[pred_col]
    df["sc_pred_mean"] = grp.transform("mean")
    df["sc_pred_max"]  = grp.transform("max")
    df["sc_pred_p90"]  = grp.transform(lambda x: x.quantile(0.90))
    for thr in proxy_thresholds:
        df[f"sc_pred_frac_gt{thr}"] = grp.transform(lambda x: (x > thr).mean())
    return df


def main():
    t0 = time.time()
    print("=" * 70)
    print("V25 Prediction-Proxy Uplift")
    print("=" * 70)

    # ── 1. v23 OOF / submission 로드 ─────────────────────────────────────
    print("[1] v23 파일 로드...")
    oof = pd.read_csv(V23_OOF)
    sub = pd.read_csv(V23_SUB)

    # test_df에서 ID → scenario_id 매핑 (submission에 scenario_id 없음)
    test_df = pd.read_csv(DATA_DIR / "test.csv", usecols=["ID", "scenario_id"])
    id2scen = dict(zip(test_df["ID"], test_df["scenario_id"]))
    sub["scenario_id"] = sub["ID"].map(id2scen)

    print(f"  OOF: {len(oof)} 행  Sub: {len(sub)} 행")
    print(f"  OOF pred 분포: mean={oof['pred_raw'].mean():.2f}  p90={oof['pred_raw'].quantile(0.9):.2f}  max={oof['pred_raw'].max():.2f}")
    print(f"  Sub pred 분포: mean={sub['avg_delay_minutes_next_30m'].mean():.2f}  p90={sub['avg_delay_minutes_next_30m'].quantile(0.9):.2f}  max={sub['avg_delay_minutes_next_30m'].max():.2f}")

    # ── 2. 시나리오별 예측 프록시 계산 ─────────────────────────────────
    print("[2] 시나리오별 예측 프록시 계산...")
    oof = add_scenario_proxy(oof, "pred_raw", proxy_thresholds=(20, 30, 40))
    sub = add_scenario_proxy(sub, "avg_delay_minutes_next_30m", proxy_thresholds=(20, 30, 40))

    # 스트레스 시나리오 vs 일반 시나리오 프록시 비교 (OOF)
    stress_ids = set(pd.read_csv(STRESS_PATH)["scenario_id"].unique())
    sm_mask_oof = oof["scenario_id"].isin(stress_ids)
    print(f"\n  프록시 비교 (OOF):")
    print(f"  {'피처':30s} {'스트레스':>12} {'일반':>12} {'비율':>8}")
    for col in ["sc_pred_mean","sc_pred_max","sc_pred_p90","sc_pred_frac_gt20","sc_pred_frac_gt30","sc_pred_frac_gt40"]:
        sv = oof.loc[sm_mask_oof, col].mean()
        nv = oof.loc[~sm_mask_oof, col].mean()
        ratio = sv / nv if nv > 0 else 0
        print(f"  {col:30s} {sv:12.4f} {nv:12.4f} {ratio:8.2f}x")

    # ── 3. 그리드 탐색 ────────────────────────────────────────────────────
    print("\n[3] 파라미터 탐색...")
    y_true    = oof["y_true_raw"].values
    pred_base = oof["pred_raw"].values
    scen_ids  = oof["scenario_id"].values
    sm_mask   = np.array([s in stress_ids for s in scen_ids])

    # 프록시 후보들
    proxy_cols = ["sc_pred_mean", "sc_pred_max", "sc_pred_p90",
                  "sc_pred_frac_gt20", "sc_pred_frac_gt30", "sc_pred_frac_gt40"]

    best = {"stress_mae": V23_STRESS, "overall_mae": V23_OVERALL,
            "proxy_col": None, "proxy_thr": None,
            "pred_lo": None, "pred_hi": None, "scale": None, "rows": 0}

    results = []
    for proxy_col in proxy_cols:
        proxy_vals = oof[proxy_col].values
        proxy_quantiles = [0.85, 0.88, 0.90, 0.92, 0.95]
        for pq in proxy_quantiles:
            proxy_thr = float(np.quantile(proxy_vals, pq))
            for pred_lo in [15, 20, 25]:
                for pred_hi in [45, 55, 62]:
                    if pred_lo >= pred_hi:
                        continue
                    for scale in [1.10, 1.20, 1.30, 1.50, 1.70, 2.00]:
                        apply_mask = (
                            (proxy_vals >= proxy_thr) &
                            (pred_base >= pred_lo) &
                            (pred_base <= pred_hi)
                        )
                        pred_new = pred_base.copy()
                        pred_new[apply_mask] = pred_base[apply_mask] * scale

                        sm = float(np.mean(np.abs(y_true[sm_mask] - np.clip(pred_new[sm_mask], 0, None))))
                        om = float(np.mean(np.abs(y_true - np.clip(pred_new, 0, None))))

                        if om > V23_OVERALL + 0.08:
                            continue

                        results.append({
                            "proxy_col": proxy_col, "proxy_thr": proxy_thr,
                            "proxy_q": pq, "pred_lo": pred_lo, "pred_hi": pred_hi,
                            "scale": scale, "rows": int(apply_mask.sum()),
                            "stress_mae": sm, "overall_mae": om
                        })

                        if sm < best["stress_mae"]:
                            best = {
                                "stress_mae": sm, "overall_mae": om,
                                "proxy_col": proxy_col, "proxy_thr": proxy_thr,
                                "proxy_q": pq, "pred_lo": pred_lo, "pred_hi": pred_hi,
                                "scale": scale, "rows": int(apply_mask.sum())
                            }

    results_df = pd.DataFrame(results).sort_values("stress_mae") if results else pd.DataFrame()
    print(f"\n  [상위 10개 결과]")
    if len(results_df) > 0:
        print(f"  {'proxy':25s} {'q':5s} {'lo':4} {'hi':4} {'sc':5} {'rows':6} {'stress':9} {'overall':9}")
        for _, row in results_df.head(10).iterrows():
            marker = " ← best" if row["stress_mae"] == best["stress_mae"] else ""
            print(f"  {row['proxy_col']:25s} {row['proxy_q']:5.2f} {row['pred_lo']:4.0f} "
                  f"{row['pred_hi']:4.0f} {row['scale']:5.2f} {row['rows']:6.0f} "
                  f"{row['stress_mae']:9.4f} {row['overall_mae']:9.4f}{marker}")
    else:
        print("  결과 없음 (전부 overall_mae 기준 필터됨)")

    if best["proxy_col"] is None:
        print(f"\n  ⚠ 개선 없음 → v23 그대로 유지")
        # v23 제출 복사
        import shutil
        shutil.copy(V23_OOF, OUTPUT_DIR / "oof_for_validation.csv")
        shutil.copy(V23_SUB, OUTPUT_DIR / "submission.csv")
        elapsed = (time.time() - t0) / 60
        print(f"\n  stress_mae:  {V23_STRESS} (개선 없음)")
        print(f"  elapsed:     {elapsed:.1f} min")
        return

    print(f"\n  최적: {best['proxy_col']}≥{best['proxy_thr']:.3f}(q={best['proxy_q']:.2f})"
          f"  pred∈[{best['pred_lo']},{best['pred_hi']}]  scale={best['scale']}  rows={best['rows']}")
    print(f"        stress_mae={best['stress_mae']:.4f}  overall_mae={best['overall_mae']:.4f}")
    print(f"        vs v23: stress {best['stress_mae']-V23_STRESS:+.4f}  overall {best['overall_mae']-V23_OVERALL:+.4f}")

    # ── 4. OOF 최종 생성 및 검증 ─────────────────────────────────────────
    print("\n[4] OOF 최종 생성 및 지표 검증...")
    proxy_vals_oof = oof[best["proxy_col"]].values
    apply_oof = (
        (proxy_vals_oof >= best["proxy_thr"]) &
        (pred_base >= best["pred_lo"]) &
        (pred_base <= best["pred_hi"])
    )
    oof_final = pred_base.copy()
    oof_final[apply_oof] = pred_base[apply_oof] * best["scale"]

    # stress 구간별 변화 확인
    print(f"  OOF 적용: {apply_oof.sum()} 행  stress 시나리오 내: {apply_oof[sm_mask].sum()} 행")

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
        sm = metrics["stress_mae"]
        om = metrics["overall_mae"]
        hm = metrics["hybrid_mae"]
        print(f"  stress_mae:  {sm:.4f}  (v23: {V23_STRESS})  {sm-V23_STRESS:+.4f} {'✅' if sm<V23_STRESS else '❌'}")
        print(f"  overall_mae: {om:.4f}  (v23: {V23_OVERALL})  {om-V23_OVERALL:+.4f}")
        print(f"  hybrid_mae:  {hm:.4f}")
        print(f"  pred_max:    {metrics.get('pred_max','N/A')}")
    else:
        print("  ⚠ 지표 검증 실패 - OOF 수치로 대체:")
        sm = best["stress_mae"]
        om = best["overall_mae"]
        print(f"  stress_mae:  {sm:.4f}  (v23: {V23_STRESS})  {sm-V23_STRESS:+.4f}")
        print(f"  overall_mae: {om:.4f}  (v23: {V23_OVERALL})  {om-V23_OVERALL:+.4f}")
        metrics = None

    # ── 5. submission 생성 ───────────────────────────────────────────────
    print("\n[5] Submission 생성...")
    proxy_vals_sub = sub[best["proxy_col"]].values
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
    sm_val  = metrics["stress_mae"] if metrics else sm
    verdict = "✅ 개선" if sm_val < V23_STRESS else "❌ 미개선"

    summary = {
        "version": "v25_pred_proxy_uplift",
        "best_rule": {
            "proxy_col": best["proxy_col"], "proxy_q": best["proxy_q"],
            "proxy_thr": best["proxy_thr"], "pred_lo": best["pred_lo"],
            "pred_hi": best["pred_hi"], "scale": best["scale"],
            "rows_oof": int(apply_oof.sum()), "rows_sub": int(apply_sub.sum())
        },
        "stress_mae": sm_val,
        "v23_stress_mae": V23_STRESS,
        "delta": sm_val - V23_STRESS,
        "elapsed_min": elapsed,
        "full_metrics": metrics,
    }
    with open(OUTPUT_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 70)
    print("V25 완료")
    print("=" * 70)
    print(f"  stress_mae:  {sm_val:.4f}  (v23: {V23_STRESS}) {sm_val-V23_STRESS:+.4f} {verdict}")
    print(f"  elapsed:     {elapsed:.1f} min")


if __name__ == "__main__":
    main()
