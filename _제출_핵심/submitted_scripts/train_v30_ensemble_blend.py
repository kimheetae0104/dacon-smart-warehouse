"""
V30 Ensemble Blend: combine best available base model OOFs
Candidates:
  - v26: post-processing on v11 LightGBM (stress=9.6520, overall=8.5665)
  - v28: adversarial reweight LightGBM L1+Q80
  - v29: queue-theory features + adversarial reweight LightGBM L1+Q80+Q90
Grid search over blend weights to minimize stress_mae with overall_mae constraint.
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, json, time
from pathlib import Path
import subprocess, sys

BASE        = Path(__file__).resolve().parent
DATA_DIR    = BASE.parent / "open (1)"
OUTPUT_DIR  = BASE / "submission_output_v30_ensemble_blend"
STRESS_PATH = BASE / "stress_scenario_ids.csv"

OUTPUT_DIR.mkdir(exist_ok=True)

# All candidate OOF / submission paths (add more as they become available)
CANDIDATES = [
    {
        "name": "v26",
        "oof": BASE / "submission_output_v26_temporal_proxy_uplift" / "oof_for_validation.csv",
        "sub": BASE / "submission_output_v26_temporal_proxy_uplift" / "submission.csv",
    },
    {
        "name": "v28",
        "oof": BASE / "submission_output_v28_adversarial_reweight" / "oof_for_validation.csv",
        "sub": BASE / "submission_output_v28_adversarial_reweight" / "submission.csv",
    },
    {
        "name": "v29",
        "oof": BASE / "submission_output_v29_queue_theory" / "oof_for_validation.csv",
        "sub": BASE / "submission_output_v29_queue_theory" / "submission.csv",
    },
]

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


def main():
    t0 = time.time()
    print("=" * 70)
    print("V30 Ensemble Blend")
    print("=" * 70)

    # ── 1. 사용 가능한 후보 로드 ────────────────────────────────────────────
    print("[1] 후보 OOF 로드...")
    available = []
    for cand in CANDIDATES:
        if cand["oof"].exists() and cand["sub"].exists():
            oof = pd.read_csv(cand["oof"])
            sub = pd.read_csv(cand["sub"])
            available.append({"name": cand["name"], "oof": oof, "sub": sub})
            print(f"  ✅ {cand['name']}: OOF={len(oof)}행  Sub={len(sub)}행"
                  f"  pred_mean={oof['pred_raw'].mean():.3f}")
        else:
            print(f"  ⏭ {cand['name']}: 파일 없음 (skip)")

    if len(available) < 2:
        print("  ⚠ 후보 2개 미만 → 종료")
        return

    # ── 2. OOF 정렬 (scenario_id + scenario_step 기준) ────────────────────
    print("\n[2] OOF 정렬 및 정합성 검증...")
    ref_oof = available[0]["oof"].sort_values(["scenario_id", "scenario_step"]).reset_index(drop=True)
    y_true  = ref_oof["y_true_raw"].values

    stress_ids = set(pd.read_csv(STRESS_PATH)["scenario_id"].unique())
    sm_mask    = ref_oof["scenario_id"].isin(stress_ids).values

    oof_preds = []
    for cand in available:
        oof_sorted = (cand["oof"]
                      .sort_values(["scenario_id", "scenario_step"])
                      .reset_index(drop=True))
        assert len(oof_sorted) == len(ref_oof), f"{cand['name']} OOF length mismatch"
        assert (oof_sorted["scenario_id"] == ref_oof["scenario_id"]).all(), \
            f"{cand['name']} scenario_id mismatch"
        oof_preds.append(oof_sorted["pred_raw"].values.astype(np.float32))

    # Individual MAEs
    print(f"  {'name':8s}  {'stress':8s}  {'overall':8s}")
    for cand, pred in zip(available, oof_preds):
        sm = float(np.mean(np.abs(y_true[sm_mask] - np.clip(pred[sm_mask], 0, None))))
        om = float(np.mean(np.abs(y_true - np.clip(pred, 0, None))))
        print(f"  {cand['name']:8s}  {sm:.4f}    {om:.4f}")

    # ── 3. 블렌드 탐색 ────────────────────────────────────────────────────────
    print("\n[3] 블렌드 가중치 탐색...")
    n = len(available)
    step = 0.05
    best = {"stress_mae": 9999, "overall_mae": 9999, "weights": None}
    results = []

    if n == 2:
        weights_list = [(a, 1-a) for a in np.arange(0.0, 1.01, step)]
    elif n == 3:
        weights_list = [
            (a, b, round(1-a-b, 8))
            for a in np.arange(0.0, 1.01, step)
            for b in np.arange(0.0, 1.01-a, step)
            if round(1-a-b, 8) >= -1e-6
        ]
        weights_list = [(a, b, max(c, 0.0)) for a, b, c in weights_list]
    else:
        # Fall back to equal weights
        weights_list = [tuple(1.0/n for _ in range(n))]

    for ws in weights_list:
        if abs(sum(ws) - 1.0) > 1e-6:
            continue
        blend = sum(w * p for w, p in zip(ws, oof_preds))
        blend = np.clip(blend, 0, None)
        sm = float(np.mean(np.abs(y_true[sm_mask] - blend[sm_mask])))
        om = float(np.mean(np.abs(y_true - blend)))
        results.append({"weights": ws, "stress_mae": sm, "overall_mae": om})
        if sm < best["stress_mae"]:
            best = {"stress_mae": sm, "overall_mae": om, "weights": ws}

    results_df = pd.DataFrame(results).sort_values("stress_mae")
    print(f"\n  [상위 10개 결과]")
    print(f"  {'weights':30s}  {'stress':8s}  {'overall':8s}")
    for _, row in results_df.head(10).iterrows():
        wstr = " + ".join(f"{w:.2f}*{n}" for w, n in zip(row["weights"], [c["name"] for c in available]))
        marker = " ← best" if row["stress_mae"] == best["stress_mae"] else ""
        print(f"  {wstr:30s}  {row['stress_mae']:.4f}    {row['overall_mae']:.4f}{marker}")

    ws_best = best["weights"]
    print(f"\n  최적: {ws_best}  stress={best['stress_mae']:.4f}  overall={best['overall_mae']:.4f}")
    print(f"  vs v26: stress {best['stress_mae']-V26_STRESS:+.4f}  overall {best['overall_mae']-V26_OVERALL:+.4f}")

    # ── 4. OOF 최종 생성 및 검증 ─────────────────────────────────────────────
    print("\n[4] OOF 생성 및 검증...")
    oof_final_pred = sum(w * p for w, p in zip(ws_best, oof_preds))
    oof_final_pred = np.clip(oof_final_pred, 0, None).astype(np.float32)

    oof_val_df = ref_oof[["scenario_id", "scenario_step", "y_true_raw"]].copy()
    oof_val_df["pred_raw"] = oof_final_pred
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

    # ── 5. Submission 생성 ────────────────────────────────────────────────────
    print("\n[5] Submission 생성...")
    ref_sub = available[0]["sub"].sort_values("ID").reset_index(drop=True)
    sub_preds = []
    for cand in available:
        sub_sorted = cand["sub"].sort_values("ID").reset_index(drop=True)
        assert (sub_sorted["ID"] == ref_sub["ID"]).all(), f"{cand['name']} submission ID mismatch"
        sub_preds.append(sub_sorted["avg_delay_minutes_next_30m"].values.astype(np.float32))

    sub_final = sum(w * p for w, p in zip(ws_best, sub_preds))
    sub_final = np.clip(sub_final, 0, None).astype(np.float32)

    sub_out = ref_sub[["ID"]].copy()
    sub_out["avg_delay_minutes_next_30m"] = sub_final
    sub_out.to_csv(OUTPUT_DIR / "submission.csv", index=False)
    assert sub_out["avg_delay_minutes_next_30m"].isna().sum() == 0
    assert len(sub_out) == 50000
    print(f"  submission: mean={sub_final.mean():.4f}  max={sub_final.max():.4f}  ✅")

    elapsed = (time.time() - t0) / 60
    verdict = "✅ 개선" if stress_final < V26_STRESS else "❌ 미개선"

    summary = {
        "version": "v30_ensemble_blend",
        "candidates": [c["name"] for c in available],
        "best_weights": {c["name"]: float(w) for c, w in zip(available, ws_best)},
        "stress_mae": stress_final,
        "overall_mae": overall_final,
        "v26_stress": V26_STRESS,
        "v26_overall": V26_OVERALL,
        "delta_stress": stress_final - V26_STRESS,
        "delta_overall": overall_final - V26_OVERALL,
        "elapsed_min": elapsed,
        "full_metrics": metrics if metrics else {},
    }
    with open(OUTPUT_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 70)
    print("V30 완료")
    print("=" * 70)
    print(f"  stress_mae:  {stress_final:.4f}  (v26: {V26_STRESS})  {stress_final-V26_STRESS:+.4f} {verdict}")
    print(f"  overall_mae: {overall_final:.4f}  (v26: {V26_OVERALL})  {overall_final-V26_OVERALL:+.4f}")
    print(f"  elapsed:     {elapsed:.1f} min")


if __name__ == "__main__":
    main()
