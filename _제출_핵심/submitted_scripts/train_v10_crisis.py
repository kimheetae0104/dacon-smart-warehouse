"""
V10 Crisis Features
- 베이스: v5_raw (L1, raw target, 407 features)
- [NEW] crisis 상호작용 피처:
    crisis_score = charge_queue × congestion × (1 + fault_count)
    데이터 분석 결과: y<=10 → 0.091, y>50 → 233.6 (2566배 차이)
- 목표: y>50 구간 MAE 개선 → stress_mae < 8.38 → LB < 8.0
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, json, time
from pathlib import Path
from sklearn.model_selection import GroupKFold
import lightgbm as lgb
import xgboost as xgb
import catboost as cb
import subprocess, sys

BASE        = Path(__file__).resolve().parent
DATA_DIR    = BASE / "open (1)"
OUTPUT_DIR  = BASE / "submission_output_v10_crisis"
STRESS_PATH = BASE / "internal_stress_scenario_ids.csv"
if not STRESS_PATH.exists():
    STRESS_PATH = BASE / "stress_scenario_ids.csv"
if not STRESS_PATH.exists():
    STRESS_PATH = BASE.parent / "stress_scenario_ids.csv"

OUTPUT_DIR.mkdir(exist_ok=True)

SEQ_COLS = [
    "order_inflow_15m","unique_sku_15m","robot_active","robot_idle",
    "robot_charging","battery_mean","battery_std","low_battery_ratio",
    "charge_queue_length","avg_charge_wait","congestion_score",
    "max_zone_density","blocked_path_15m","near_collision_15m",
    "fault_count_15m","avg_recovery_time","task_reassign_15m",
    "replenishment_overlap","pack_utilization","loading_dock_util",
    "staging_area_util","label_print_queue",
]
EXP_COLS = [
    "order_inflow_15m","pack_utilization","congestion_score",
    "robot_active","battery_mean","charge_queue_length",
    "fault_count_15m","robot_charging",
]


def make_features(df, layout_df):
    df = df.copy()
    df["__n__"] = df["ID"].str.extract(r"(\d+)", expand=False).fillna("0").astype(int)
    df = df.sort_values(["scenario_id","__n__"]).reset_index(drop=True)
    df = df.merge(layout_df, on="layout_id", how="left")
    df["time_idx"]       = df.groupby("scenario_id").cumcount()
    df["time_frac"]      = df["time_idx"] / 24.0
    df["time_remaining"] = 24 - df["time_idx"]

    orig_num = [c for c in df.select_dtypes(include="number").columns
                if c not in {"avg_delay_minutes_next_30m","__n__","time_idx","time_frac","time_remaining"}]
    missing_flags = []
    for c in orig_num:
        if df[c].isna().any():
            flag = f"{c}__is_missing"
            df[flag] = df[c].isna().astype(np.float32)
            missing_flags.append(flag)
    if missing_flags:
        df["missing_ratio"] = df[missing_flags].mean(axis=1)
        df["sc_missing_ratio"] = df.groupby("scenario_id")["missing_ratio"].transform("mean")

    num_cols = [c for c in df.select_dtypes(include="number").columns
                if c not in {"avg_delay_minutes_next_30m","__n__"}]
    for c in num_cols:
        if df[c].isna().any():
            df[c] = df[c].fillna(df[c].median())

    grp = df.groupby("scenario_id")

    for col in SEQ_COLS:
        if col not in df.columns: continue
        g = grp[col]
        lag1 = g.shift(1).fillna(0)
        lag2 = g.shift(2).fillna(0)
        df[f"{col}__lag1"]  = lag1
        df[f"{col}__lag2"]  = lag2
        df[f"{col}__diff1"] = df[col] - lag1
        df[f"{col}__lead1"] = g.shift(-1).fillna(0)
        df[f"{col}__lead2"] = g.shift(-2).fillna(0)

    for col in ["order_inflow_15m","robot_active","congestion_score",
                "charge_queue_length","fault_count_15m","pack_utilization",
                "robot_charging","battery_mean"]:
        if col not in df.columns: continue
        lag_vals = grp[col].shift(1)
        df[f"{col}__roll3"]    = lag_vals.transform(lambda x: x.rolling(3, min_periods=1).mean())
        df[f"{col}__rollmax3"] = lag_vals.transform(lambda x: x.rolling(3, min_periods=1).max())
        df[f"{col}__rollstd3"] = lag_vals.transform(lambda x: x.rolling(3, min_periods=1).std().fillna(0))
        df[f"{col}__roll5"]    = lag_vals.transform(lambda x: x.rolling(5, min_periods=1).mean())
        df[f"{col}__rollmax5"] = lag_vals.transform(lambda x: x.rolling(5, min_periods=1).max())

    for col in EXP_COLS:
        if col not in df.columns: continue
        df[f"{col}__expmean"]       = (grp[col].shift(1).fillna(0)
                                       .transform(lambda x: x.ewm(alpha=0.3, adjust=False).mean()))
        df[f"{col}__delta_expmean"] = df[col] - df[f"{col}__expmean"]

    if "order_inflow_15m" in df.columns:
        g_order = grp["order_inflow_15m"]
        df["order_inflow__cummax"] = g_order.shift(1).transform(lambda x: x.expanding().max())
        df["order_inflow__spike"]  = (df["order_inflow_15m"] -
            g_order.shift(1).transform(lambda x: x.rolling(5, min_periods=1).mean())).clip(lower=0)

    if "charger_count" in df.columns:
        df["charger_util"]       = df["robot_charging"] / df["charger_count"].clip(lower=1)
        df["charge_queue_ratio"] = df["charge_queue_length"] / df["charger_count"].clip(lower=1)
        df["charger_excess"]     = (df["charge_queue_length"] - df["charger_count"]).clip(lower=0)

    if "robot_total" in df.columns:
        df["robot_util"]       = df["robot_active"] / df["robot_total"].clip(lower=1)
        df["robot_idle_ratio"] = df["robot_idle"] / df["robot_total"].clip(lower=1)
        df["area_per_robot"]   = df["floor_area_sqm"] / df["robot_total"].clip(lower=1)

    if "pack_station_count" in df.columns:
        df["order_per_station"] = df["order_inflow_15m"] / df["pack_station_count"].clip(lower=1)

    if "order_inflow_15m" in df.columns and "robot_active" in df.columns:
        eff = df["robot_active"] * (1 - df["congestion_score"].clip(0,100)/100)
        df["eff_cap"]   = eff
        df["cum_in"]    = grp["order_inflow_15m"].cumsum()
        df["cum_cap"]   = grp["eff_cap"].cumsum()
        df["queue_est"] = (df["cum_in"] - df["cum_cap"]).clip(lower=0)
        df["load_rt"]   = df["order_inflow_15m"] / eff.clip(lower=0.1)
        if "robot_total" in df.columns:
            df["capacity_stress"] = df["order_inflow_15m"] / eff.clip(lower=0.1)
            df["queue_per_robot"] = df["queue_est"] / df["robot_total"].clip(lower=1)

    if "battery_mean" in df.columns:
        df["battery_below_44"] = (44.0 - df["battery_mean"]).clip(lower=0)
        if "charger_count" in df.columns:
            df["robot_crisis"] = df["battery_below_44"] * df["charge_queue_ratio"].fillna(0)

    if "fault_count_15m" in df.columns and "order_inflow_15m" in df.columns:
        df["fault_order_interact"] = df["fault_count_15m"] * df["order_inflow_15m"]

    for col in ["order_inflow_15m","congestion_score","fault_count_15m",
                "charger_util","charge_queue_ratio","robot_util","capacity_stress"]:
        if col not in df.columns: continue
        df[f"{col}__sc_mean"] = grp[col].transform("mean")
        df[f"{col}__sc_max"]  = grp[col].transform("max")
        df[f"{col}__sc_std"]  = grp[col].transform("std").fillna(0)

    if "pack_utilization" in df.columns:
        pu = df["pack_utilization"].clip(0, 0.99)
        df["pack_saturation"] = 1.0 / (1.0 - pu).clip(lower=0.01)
        if "order_per_station" in df.columns:
            df["pack_sat_x_order"] = df["pack_saturation"] * df["order_per_station"]
        df["pack_saturation__expmean"] = (grp["pack_saturation"].shift(1).fillna(1.0)
                                           .transform(lambda x: x.ewm(alpha=0.3, adjust=False).mean()))

    # ── [NEW] Crisis 상호작용 피처 ──────────────────────────────────────────
    # 데이터 분석: y<=10 crisis=0.091, y>50 crisis=233.6 (2566배 차이)
    _has_crisis = all(c in df.columns for c in
                      ["charge_queue_length","congestion_score","fault_count_15m"])
    if _has_crisis:
        cq = df["charge_queue_length"].clip(lower=0)
        cg = df["congestion_score"].clip(lower=0)
        fc = df["fault_count_15m"].clip(lower=0)

        df["crisis_score"]      = cq * cg * (1.0 + fc)      # 3-way (핵심)
        df["crisis_cq_x_cong"]  = cq * cg                   # 2-way
        df["crisis_cq_x_fault"] = cq * (1.0 + fc)           # 2-way
        df["crisis_cong_x_fault"]= cg * (1.0 + fc)          # 2-way
        df["crisis_cq_sq"]      = cq ** 2                   # 비선형
        df["crisis_cong_sq"]    = cg ** 2                   # 비선형

        # 시간 누적 (shift(1)로 leakage 방지)
        lag_cr = grp["crisis_score"].shift(1).fillna(0)
        df["crisis__roll3_max"] = lag_cr.transform(
            lambda x: x.rolling(3, min_periods=1).max())
        df["crisis__roll5_max"] = lag_cr.transform(
            lambda x: x.rolling(5, min_periods=1).max())
        df["crisis__cummax"]    = lag_cr.transform(
            lambda x: x.expanding().max())
        df["crisis__expmean"]   = lag_cr.transform(
            lambda x: x.ewm(alpha=0.3, adjust=False).mean())

        # 시나리오 레벨 통계 (시나리오 고정 환경 특성 반영)
        df["crisis__sc_max"]    = grp["crisis_score"].transform("max")
        df["crisis__sc_mean"]   = grp["crisis_score"].transform("mean")
        df["crisis__sc_p90"]    = grp["crisis_score"].transform(
            lambda x: x.quantile(0.9))

    if "layout_type" in df.columns:
        cats = sorted(layout_df["layout_type"].dropna().astype(str).unique())
        dum  = pd.get_dummies(
            pd.Categorical(df["layout_type"].astype(str), categories=cats),
            prefix="lt", dummy_na=False).astype(np.float32)
        df = pd.concat([df, dum], axis=1)

    return df


def compute_stress_mae(scenario_ids, y_true, pred, stress_path):
    if not stress_path.exists(): return None
    ids = set(pd.read_csv(stress_path)["scenario_id"].unique())
    m   = np.array([s in ids for s in scenario_ids])
    return float(np.mean(np.abs(y_true[m] - np.clip(pred[m], 0, None)))) if m.sum() else None


def run_validation(oof_csv, out_json):
    tl = BASE / "train_layout_map.csv"
    te = BASE / "test_layout_ids.csv"
    if not (tl.exists() and te.exists()):
        print("  [skip] layout map 없음"); return None
    r = subprocess.run([
        sys.executable, str(BASE / "local_validation_metrics.py"),
        "--preds", str(oof_csv),
        "--stress-scenarios", str(STRESS_PATH),
        "--train-layout", str(tl),
        "--test-layout", str(te),
        "--out-json", str(out_json),
    ], capture_output=True, text=True)
    if r.returncode == 0:
        return json.loads(r.stdout)
    print(f"  validation error: {r.stderr[:300]}")
    return None


def main():
    t0 = time.time()
    print("=" * 70)
    print("V10 Crisis Features")
    print("=" * 70)

    print("\n[1] Loading...")
    train_df  = pd.read_csv(DATA_DIR / "train.csv")
    test_df   = pd.read_csv(DATA_DIR / "test.csv")
    layout_df = pd.read_csv(DATA_DIR / "layout_info.csv")
    sample    = pd.read_csv(DATA_DIR / "sample_submission.csv")

    print("[2] Feature engineering...")
    tr_df = make_features(train_df, layout_df)
    te_df = make_features(test_df,  layout_df)

    excl = {"ID","scenario_id","layout_id","avg_delay_minutes_next_30m","layout_type","__n__"}
    feat_cols = [c for c in tr_df.columns
                 if c not in excl and not pd.api.types.is_object_dtype(tr_df[c])]
    for col in feat_cols:
        if col not in te_df.columns: te_df[col] = 0.0
    for col in feat_cols:
        tr_df[col] = tr_df[col].fillna(tr_df[col].median())
        te_df[col] = te_df[col].fillna(tr_df[col].median())

    X      = tr_df[feat_cols].values.astype(np.float32)
    y_raw  = tr_df["avg_delay_minutes_next_30m"].values.astype(np.float32)
    X_te   = te_df[feat_cols].values.astype(np.float32)
    groups = tr_df["scenario_id"].values
    print(f"  features: {len(feat_cols)}  (v5_raw: 407)")

    # crisis 피처 존재 확인
    crisis_feats = [c for c in feat_cols if "crisis" in c]
    print(f"  crisis features 추가: {len(crisis_feats)}개")
    for f in crisis_feats:
        print(f"    {f}")

    N_FOLDS = 5
    gkf     = GroupKFold(n_splits=N_FOLDS)

    oof_lgb  = np.zeros(len(X))
    oof_xgb  = np.zeros(len(X))
    oof_cat  = np.zeros(len(X))
    test_lgb = np.zeros(len(X_te))
    test_xgb = np.zeros(len(X_te))
    test_cat = np.zeros(len(X_te))
    cv_maes  = []

    lgb_params = {
        "objective": "regression_l1", "metric": "mae",
        "n_estimators": 3000, "learning_rate": 0.04,
        "num_leaves": 255, "min_child_samples": 20,
        "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1,
        "lambda_l1": 0.1, "lambda_l2": 0.1,
        "verbose": -1, "n_jobs": 4,
    }
    xgb_params = {
        "objective": "reg:absoluteerror", "n_estimators": 3000,
        "learning_rate": 0.04, "max_depth": 7,
        "subsample": 0.8, "colsample_bytree": 0.8,
        "reg_alpha": 0.1, "reg_lambda": 0.1,
        "tree_method": "hist", "n_jobs": 4, "verbosity": 0,
    }

    print("\n[3] Training (L1, raw target)...")
    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X, y_raw, groups)):
        print(f"  Fold {fold+1}/{N_FOLDS}", end="  ")
        Xtr, ytr = X[tr_idx], y_raw[tr_idx]
        Xva, yva = X[va_idx], y_raw[va_idx]

        dtrain = lgb.Dataset(Xtr, ytr, feature_name=feat_cols)
        dval   = lgb.Dataset(Xva, yva, feature_name=feat_cols, reference=dtrain)
        m_lgb  = lgb.train(lgb_params, dtrain, valid_sets=[dval],
                           callbacks=[lgb.early_stopping(100, verbose=False),
                                      lgb.log_evaluation(9999)])
        oof_lgb[va_idx]  = m_lgb.predict(Xva).clip(0)
        test_lgb        += m_lgb.predict(X_te).clip(0) / N_FOLDS

        m_xgb = xgb.XGBRegressor(**xgb_params, early_stopping_rounds=100)
        m_xgb.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
        oof_xgb[va_idx]  = m_xgb.predict(Xva).clip(0)
        test_xgb        += m_xgb.predict(X_te).clip(0) / N_FOLDS

        m_cat = cb.CatBoostRegressor(
            loss_function="MAE", eval_metric="MAE",
            iterations=3000, learning_rate=0.04, depth=7, l2_leaf_reg=3,
            early_stopping_rounds=100, verbose=0, thread_count=4,
        )
        m_cat.fit(Xtr, ytr, eval_set=(Xva, yva))
        oof_cat[va_idx]  = m_cat.predict(Xva).clip(0)
        test_cat        += m_cat.predict(X_te).clip(0) / N_FOLDS

        blend_f = (oof_lgb[va_idx] + oof_xgb[va_idx] + oof_cat[va_idx]) / 3
        mae_f   = float(np.mean(np.abs(blend_f - yva)))
        sm_f    = compute_stress_mae(groups[va_idx], yva, blend_f, STRESS_PATH)
        sm_str  = f"{sm_f:.4f}" if sm_f else "N/A"
        cv_maes.append(mae_f)
        print(f"cv={mae_f:.4f}  stress={sm_str}  max={blend_f.max():.1f}")

    oof_blend = (oof_lgb + oof_xgb + oof_cat) / 3
    test_pred = (test_lgb + test_xgb + test_cat) / 3

    overall_stress = compute_stress_mae(groups, y_raw, oof_blend, STRESS_PATH)
    stress_str = f"{overall_stress:.4f}" if overall_stress else "N/A"
    print(f"\n  CV: {np.mean(cv_maes):.4f}  stress: {stress_str}")
    print(f"  pred: mean={oof_blend.mean():.2f}  p95={np.percentile(oof_blend,95):.1f}  max={oof_blend.max():.1f}")

    # OOF 구간별 오차 (v5_raw와 비교용)
    print("\n  [OOF 구간별 MAE vs v5_raw]")
    for lo, hi, v5_mae in [(0,10,2.88),(10,30,7.72),(30,50,8.18),(50,100,33.11),(100,200,99.91),(200,500,238.65)]:
        m = (y_raw >= lo) & (y_raw < hi)
        if m.sum() == 0: continue
        e = np.abs(y_raw[m] - oof_blend[m]).mean()
        bias = (oof_blend[m] - y_raw[m]).mean()
        delta = e - v5_mae
        marker = "✅" if delta < 0 else "❌"
        print(f"  y=[{lo:4d},{hi:4d}): MAE={e:7.2f}  bias={bias:+.2f}  vs_v5raw={delta:+.2f} {marker}")

    # [4] 지표 검증
    print("\n[4] 지표 검증 (local_validation_metrics.py)...")
    oof_df = pd.DataFrame({
        "scenario_id":   groups,
        "scenario_step": tr_df["time_idx"].values,
        "y_true_raw":    y_raw,
        "pred_raw":      oof_blend,
    })
    oof_df.to_csv(OUTPUT_DIR / "oof_for_validation.csv", index=False)
    metrics = run_validation(OUTPUT_DIR / "oof_for_validation.csv",
                             OUTPUT_DIR / "metric_result.json")
    if metrics:
        print(f"  stress_mae:  {metrics['stress_mae']:.4f}  (v5_raw: 10.1688)")
        print(f"  hybrid_mae:  {metrics['hybrid_mae']:.4f}  (v5_raw:  9.0697)")
        print(f"  overall_mae: {metrics['overall_mae']:.4f}  (v5_raw:  8.7276)")
        print(f"  q99_bias:    {metrics.get('q99_bias','N/A')}")
        print(f"  pred_max:    {metrics.get('pred_max','N/A')}")

    # [5] 제출 파일
    print("\n[5] Submission...")
    te_df_reset = te_df.reset_index(drop=True)
    id_map = {row["ID"]: idx for idx, row in te_df_reset.iterrows()}
    test_ordered = np.array([test_pred[id_map[rid]] for rid in sample["ID"]])

    sub = sample.copy()
    sub["avg_delay_minutes_next_30m"] = test_ordered.clip(0)
    sub.to_csv(OUTPUT_DIR / "submission.csv", index=False)
    assert sub["avg_delay_minutes_next_30m"].isna().sum() == 0
    assert len(sub) == len(sample)
    print(f"  submission: mean={test_ordered.mean():.4f}  max={test_ordered.max():.4f}  ✅")

    elapsed = (time.time() - t0) / 60
    summary = {
        "version": "v10_crisis",
        "n_features": len(feat_cols),
        "n_crisis_features": len(crisis_feats),
        "stress_mae": overall_stress,
        "cv_mae": float(np.mean(cv_maes)),
        "elapsed_min": elapsed,
        "v5_raw_stress_mae": 10.1688,
        "v5_raw_overall_mae": 8.7276,
        "full_metrics": metrics,
    }
    with open(OUTPUT_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 70)
    print("V10 완료")
    print("=" * 70)
    print(f"  features:    {len(feat_cols)}  (crisis 추가: {len(crisis_feats)}개)")
    if overall_stress:
        delta = overall_stress - 10.1688
        verdict = "✅ 개선" if delta < 0 else f"❌ 미개선 ({delta:+.4f})"
        print(f"  stress_mae:  {overall_stress:.4f}  (v5_raw: 10.1688) {verdict}")
    print(f"  elapsed:     {elapsed:.1f} min")


if __name__ == "__main__":
    main()
