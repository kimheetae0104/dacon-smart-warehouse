"""
V24 Stress Classifier + Targeted Uplift
분석(v23 OOF): 스트레스 시나리오의 y=[50,100) 구간 bias=-29.27 (8.7%행, 오류의 27%)
접근:
  1. 시나리오 레벨 피처 (pack_full, order_inflow 등) → LGB binary classifier
     P(stress scenario) OOF prediction (누출 없음)
  2. v23 OOF/submission을 베이스로 사용
  3. P(stress) 높은 시나리오에서 pred∈[pred_lo, pred_hi] 구간에 scale 적용
     (v23 이미 수정한 pred>64 영역과 겹치지 않도록 구간 제한)
  4. (thr_cls, pred_lo, pred_hi, scale) 그리드 탐색 → stress_mae 최소화
  5. local_validation_metrics.py 검증
baseline: v23 stress_mae=9.6891, overall_mae=8.5272
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, json, time
from pathlib import Path
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import subprocess, sys

BASE        = Path(__file__).resolve().parent
DATA_DIR    = BASE.parent / "open (1)"
OUTPUT_DIR  = BASE / "submission_output_v24_stress_clf_uplift"
STRESS_PATH = BASE / "stress_scenario_ids.csv"

# v23 베이스 파일
V23_OOF = BASE / "submission_output_v23_clean_actual_uplift" / "oof_for_validation.csv"
V23_SUB = BASE / "submission_output_v23_clean_actual_uplift" / "submission.csv"

OUTPUT_DIR.mkdir(exist_ok=True)

V23_STRESS  = 9.6891
V23_OVERALL = 8.5272


def compute_scenario_features(df):
    """시나리오 레벨 스트레스 지표 피처 계산 (타겟 누출 없음 - X만 사용)"""
    grp = df.groupby("scenario_id")

    # pack_utilization 기반
    pack_full = (df["pack_utilization"] >= 0.99).astype(float)
    df["_pack_full"] = pack_full

    def max_consec(x):
        vals = x.values
        best = cur = 0
        for v in vals:
            cur = cur + 1 if v >= 0.99 else 0
            best = max(best, cur)
        return float(best)

    sc = pd.DataFrame({
        "pack_util_max":         grp["pack_utilization"].max(),
        "pack_util_mean":        grp["pack_utilization"].mean(),
        "pack_util_p90":         grp["pack_utilization"].quantile(0.90),
        "pack_full_count":       grp["_pack_full"].sum(),
        "pack_full_mean":        grp["_pack_full"].mean(),
        "pack_full_max_consec":  grp["pack_utilization"].apply(max_consec),
        "order_inflow_max":      grp["order_inflow_15m"].max(),
        "order_inflow_mean":     grp["order_inflow_15m"].mean(),
        "order_inflow_p90":      grp["order_inflow_15m"].quantile(0.90),
        "charge_queue_max":      grp["charge_queue_length"].max(),
        "charge_queue_mean":     grp["charge_queue_length"].mean(),
        "congestion_max":        grp["congestion_score"].max(),
        "congestion_mean":       grp["congestion_score"].mean(),
        "robot_active_mean":     grp["robot_active"].mean(),
        "robot_active_max":      grp["robot_active"].max(),
        "low_battery_mean":      grp["low_battery_ratio"].mean() if "low_battery_ratio" in df.columns else 0,
        "fault_count_mean":      grp["fault_count_15m"].mean() if "fault_count_15m" in df.columns else 0,
        "blocked_path_mean":     grp["blocked_path_15m"].mean() if "blocked_path_15m" in df.columns else 0,
    }).reset_index()

    df.drop(columns=["_pack_full"], inplace=True)
    return sc


def stress_mae_fn(scenario_ids, y_true, pred, stress_path):
    if not stress_path.exists():
        return None
    ids = set(pd.read_csv(stress_path)["scenario_id"].unique())
    m = np.array([s in ids for s in scenario_ids])
    return float(np.mean(np.abs(y_true[m] - np.clip(pred[m], 0, None)))) if m.sum() else None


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
    ], capture_output=True, text=True)
    if r.returncode != 0:
        print("  [validation error]", r.stderr[:300])
        return None
    return json.loads(r.stdout)


def main():
    t0 = time.time()
    print("=" * 70)
    print("V24 Stress Classifier + Targeted Uplift")
    print("=" * 70)

    # ── 1. 데이터 로드 ────────────────────────────────────────────────────
    print("[1] 데이터 로드...")
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df  = pd.read_csv(DATA_DIR / "test.csv")

    # 스트레스 시나리오 레이블
    stress_ids_train = set(pd.read_csv(STRESS_PATH)["scenario_id"].unique())
    all_train_scens  = train_df["scenario_id"].unique()
    is_stress_map    = {sc: int(sc in stress_ids_train) for sc in all_train_scens}
    print(f"  훈련 시나리오: {len(all_train_scens)}  스트레스: {len(stress_ids_train)}  ({len(stress_ids_train)/len(all_train_scens)*100:.1f}%)")

    # ── 2. 시나리오 레벨 피처 계산 ──────────────────────────────────────
    print("[2] 시나리오 레벨 피처 계산...")
    sc_train = compute_scenario_features(train_df)
    sc_test  = compute_scenario_features(test_df)

    sc_train["is_stress"] = sc_train["scenario_id"].map(is_stress_map).fillna(0).astype(int)
    feat_cols = [c for c in sc_train.columns if c not in {"scenario_id", "is_stress"}]
    print(f"  피처 수: {len(feat_cols)}")
    print(f"  스트레스 비율 (train sc): {sc_train['is_stress'].mean():.3f}")

    X_tr = sc_train[feat_cols].values.astype(np.float32)
    y_tr = sc_train["is_stress"].values
    X_te = sc_test[feat_cols].fillna(0).values.astype(np.float32)

    # ── 3. LGB 이진 분류기 (5-fold StratifiedKFold) ──────────────────────
    print("[3] 스트레스 분류기 학습...")
    clf_params = {
        "objective": "binary",
        "metric": "auc",
        "n_estimators": 500,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_child_samples": 10,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l1": 0.1,
        "lambda_l2": 0.1,
        "verbose": -1,
        "n_jobs": 4,
    }
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_prob  = np.zeros(len(X_tr))
    test_prob = np.zeros(len(X_te))

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_tr, y_tr)):
        Xtr, ytr = X_tr[tr_idx], y_tr[tr_idx]
        Xva, yva = X_tr[va_idx], y_tr[va_idx]
        dtrain = lgb.Dataset(Xtr, ytr, feature_name=feat_cols)
        dval   = lgb.Dataset(Xva, yva, reference=dtrain)
        m = lgb.train(clf_params, dtrain, valid_sets=[dval],
                      callbacks=[lgb.early_stopping(30, verbose=False),
                                 lgb.log_evaluation(9999)])
        oof_prob[va_idx]  = m.predict(Xva)
        test_prob        += m.predict(X_te) / 5

    sc_train["stress_prob"]  = oof_prob
    sc_test["stress_prob"]   = test_prob

    # 분류 성능 확인
    auc = roc_auc_score(y_tr, oof_prob)
    print(f"  OOF AUC: {auc:.4f}")
    print(f"  stress_prob 분포 (실제 스트레스): mean={oof_prob[y_tr==1].mean():.3f}  p90={np.percentile(oof_prob[y_tr==1],90):.3f}")
    print(f"  stress_prob 분포 (일반):          mean={oof_prob[y_tr==0].mean():.3f}  p90={np.percentile(oof_prob[y_tr==0],90):.3f}")

    # ── 4. v23 OOF / submission 로드 ─────────────────────────────────────
    print("[4] v23 OOF 및 submission 로드...")
    oof_base = pd.read_csv(V23_OOF)
    sub_base = pd.read_csv(V23_SUB)
    print(f"  OOF: {len(oof_base)} 행  sub: {len(sub_base)} 행")

    # 각 OOF 행에 stress_prob 매핑
    sc_train_prob_map  = dict(zip(sc_train["scenario_id"], sc_train["stress_prob"]))
    oof_base["stress_prob"] = oof_base["scenario_id"].map(sc_train_prob_map)

    # test 행 → scenario_id → stress_prob 매핑
    id2scen = dict(zip(test_df["ID"], test_df["scenario_id"]))
    sc_test_prob_map = dict(zip(sc_test["scenario_id"], sc_test["stress_prob"]))
    sub_base["stress_prob"] = sub_base["ID"].apply(
        lambda x: sc_test_prob_map.get(id2scen.get(x, ""), 0.0)
    )

    print(f"  OOF stress_prob: mean={oof_base['stress_prob'].mean():.3f}  max={oof_base['stress_prob'].max():.3f}")
    print(f"  Test stress_prob: mean={sub_base['stress_prob'].mean():.3f}  max={sub_base['stress_prob'].max():.3f}")

    # ── 5. 그리드 탐색: 최적 업리프트 파라미터 ──────────────────────────
    print("[5] 파라미터 탐색...")
    y_true = oof_base["y_true_raw"].values
    pred_base = oof_base["pred_raw"].values
    scen_ids  = oof_base["scenario_id"].values
    s_prob    = oof_base["stress_prob"].values

    # v23가 이미 수정한 영역: pred > 64 → 겹치지 않도록 pred_hi <= 62
    # 새로 타겟팅: P(stress) 높은 시나리오의 pred ∈ [pred_lo, pred_hi] 구간

    best = {"stress_mae": V23_STRESS, "overall_mae": V23_OVERALL,
            "thr_cls": None, "pred_lo": None, "pred_hi": None, "scale": None, "rows": 0}

    stress_ids_set = set(pd.read_csv(STRESS_PATH)["scenario_id"].unique())
    sm_mask = np.array([s in stress_ids_set for s in scen_ids])

    results = []
    for thr_cls in [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50]:
        for pred_lo in [15, 20, 25, 30]:
            for pred_hi in [45, 55, 62]:
                if pred_lo >= pred_hi:
                    continue
                for scale in [1.15, 1.25, 1.35, 1.50, 1.65, 1.80, 2.00]:
                    apply_mask = (s_prob >= thr_cls) & (pred_base >= pred_lo) & (pred_base <= pred_hi)
                    pred_new = pred_base.copy()
                    pred_new[apply_mask] = pred_base[apply_mask] * scale

                    sm = float(np.mean(np.abs(y_true[sm_mask] - np.clip(pred_new[sm_mask], 0, None))))
                    om = float(np.mean(np.abs(y_true - np.clip(pred_new, 0, None))))

                    results.append({
                        "thr_cls": thr_cls, "pred_lo": pred_lo, "pred_hi": pred_hi,
                        "scale": scale, "rows": int(apply_mask.sum()),
                        "stress_mae": sm, "overall_mae": om
                    })

                    if sm < best["stress_mae"] and om < V23_OVERALL + 0.05:
                        best = {"stress_mae": sm, "overall_mae": om,
                                "thr_cls": thr_cls, "pred_lo": pred_lo, "pred_hi": pred_hi,
                                "scale": scale, "rows": int(apply_mask.sum())}

    # 상위 10개 결과
    results_df = pd.DataFrame(results).sort_values("stress_mae")
    print("\n  [상위 10개 파라미터]")
    print(f"  {'thr_cls':>8} {'pred_lo':>8} {'pred_hi':>8} {'scale':>6} {'rows':>6} {'stress':>9} {'overall':>9}")
    for _, row in results_df.head(10).iterrows():
        marker = " ← best" if row["stress_mae"] < V23_STRESS else ""
        print(f"  {row['thr_cls']:8.2f} {row['pred_lo']:8.0f} {row['pred_hi']:8.0f} "
              f"{row['scale']:6.2f} {row['rows']:6.0f} {row['stress_mae']:9.4f} {row['overall_mae']:9.4f}{marker}")

    print(f"\n  최적: thr_cls={best['thr_cls']}  pred_lo={best['pred_lo']}  pred_hi={best['pred_hi']}")
    print(f"        scale={best['scale']}  rows={best['rows']}")
    print(f"        stress_mae={best['stress_mae']:.4f} (v23: {V23_STRESS})  overall_mae={best['overall_mae']:.4f}")

    if best["thr_cls"] is None:
        print("\n  ⚠ 개선 없음 → v23 그대로 사용")
        apply_thr_cls = 999
        apply_pred_lo = 999
        apply_pred_hi = 9999
        apply_scale   = 1.0
    else:
        apply_thr_cls = best["thr_cls"]
        apply_pred_lo = best["pred_lo"]
        apply_pred_hi = best["pred_hi"]
        apply_scale   = best["scale"]

    # ── 6. OOF 최종 생성 및 검증 ─────────────────────────────────────────
    print("\n[6] OOF 최종 생성 및 지표 검증...")
    oof_final = pred_base.copy()
    oof_apply = (s_prob >= apply_thr_cls) & (pred_base >= apply_pred_lo) & (pred_base <= apply_pred_hi)
    oof_final[oof_apply] = pred_base[oof_apply] * apply_scale

    oof_val_df = pd.DataFrame({
        "scenario_id":   scen_ids,
        "scenario_step": oof_base["scenario_step"].values,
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
        sm_d = sm - V23_STRESS
        om_d = om - V23_OVERALL
        print(f"  stress_mae:  {sm:.4f}  (v23: {V23_STRESS})  {sm_d:+.4f} {'✅' if sm_d<0 else '❌'}")
        print(f"  overall_mae: {om:.4f}  (v23: {V23_OVERALL})  {om_d:+.4f}")
        print(f"  hybrid_mae:  {hm:.4f}")
        print(f"  pred_max:    {metrics.get('pred_max','N/A')}")

    # ── 7. submission 생성 ───────────────────────────────────────────────
    print("\n[7] Submission 생성...")
    sub_sp = sub_base["stress_prob"].values
    sub_pred = sub_base["avg_delay_minutes_next_30m"].values.copy()
    sub_apply = (sub_sp >= apply_thr_cls) & (sub_pred >= apply_pred_lo) & (sub_pred <= apply_pred_hi)
    sub_pred[sub_apply] *= apply_scale
    sub_pred = np.clip(sub_pred, 0, None)

    sub_out = sub_base[["ID"]].copy()
    sub_out["avg_delay_minutes_next_30m"] = sub_pred
    sub_out.to_csv(OUTPUT_DIR / "submission.csv", index=False)
    assert sub_out["avg_delay_minutes_next_30m"].isna().sum() == 0
    print(f"  submission: mean={sub_pred.mean():.4f}  max={sub_pred.max():.4f}  modified={sub_apply.sum()} rows  ✅")

    elapsed = (time.time() - t0) / 60
    sm_val  = metrics["stress_mae"] if metrics else float("nan")
    verdict = "✅ 개선" if sm_val < V23_STRESS else "❌ 미개선"

    summary = {
        "version": "v24_stress_clf_uplift",
        "classifier_auc": float(auc),
        "best_rule": {"thr_cls": apply_thr_cls, "pred_lo": apply_pred_lo,
                      "pred_hi": apply_pred_hi, "scale": apply_scale,
                      "rows_modified": int(oof_apply.sum())},
        "stress_mae": sm_val,
        "v23_stress_mae": V23_STRESS,
        "delta": sm_val - V23_STRESS,
        "elapsed_min": elapsed,
        "full_metrics": metrics,
    }
    with open(OUTPUT_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 70)
    print("V24 완료")
    print("=" * 70)
    print(f"  분류기 AUC:  {auc:.4f}")
    print(f"  stress_mae:  {sm_val:.4f}  (v23: {V23_STRESS}) {sm_val-V23_STRESS:+.4f} {verdict}")
    print(f"  elapsed:     {elapsed:.1f} min")


if __name__ == "__main__":
    main()
