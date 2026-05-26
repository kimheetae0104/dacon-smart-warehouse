"""
V8 Stress Weight + Quantile Blend
- 베이스: v5_raw (L1, raw target, 407 features)
- [NEW] stress rows에 직접 weight=5 부여 (adversarial 없이)
- [NEW] LightGBM quantile(α=0.75) 트랙 추가 → 꼬리 예측 향상
- 블렌드: β × L1_blend + (1-β) × Q75 → OOF stress_mae 최소화
- 목표: 내부 stress_mae 개선
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, json, time
from pathlib import Path
from sklearn.model_selection import GroupKFold
import lightgbm as lgb
import xgboost as xgb
import catboost as cb
import subprocess, sys

BASE       = Path(__file__).resolve().parent   # submitted_scripts/
DATA_DIR   = BASE / "open (1)"
OUTPUT_DIR = BASE / "submission_output_v8_stress_weight"
STRESS_PATH = BASE / "internal_stress_scenario_ids.csv"

OUTPUT_DIR.mkdir(exist_ok=True)

STRESS_WEIGHT = 5.0   # stress 행 가중치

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

    if "layout_type" in df.columns:
        cats = sorted(layout_df["layout_type"].dropna().astype(str).unique())
        dum  = pd.get_dummies(
            pd.Categorical(df["layout_type"].astype(str), categories=cats),
            prefix="lt", dummy_na=False).astype(np.float32)
        df = pd.concat([df, dum], axis=1)

    return df


def compute_stress_mae(scenario_ids, y_true, pred, stress_path):
    if not stress_path.exists():
        return None
    stress_ids = set(pd.read_csv(stress_path)["scenario_id"].unique())
    mask = np.array([s in stress_ids for s in scenario_ids])
    if mask.sum() == 0:
        return None
    return float(np.mean(np.abs(y_true[mask] - np.clip(pred[mask], 0, None))))


def run_validation(oof_csv, out_json):
    tl = BASE / "train_layout_map.csv"
    te = BASE / "test_layout_ids.csv"
    if not (tl.exists() and te.exists()):
        print("  [skip] train_layout_map.csv or test_layout_ids.csv missing")
        return None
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
    print("V8: Stress Upweighting + Quantile Blend")
    print("=" * 70)

    print("\n[1] Loading data...")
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
    print(f"  features: {len(feat_cols)}")

    # stress 업웨이팅
    stress_ids = set()
    if STRESS_PATH.exists():
        stress_ids = set(pd.read_csv(STRESS_PATH)["scenario_id"].unique())
    is_stress = np.array([s in stress_ids for s in groups], dtype=np.float32)
    sample_w  = np.where(is_stress, STRESS_WEIGHT, 1.0).astype(np.float32)
    print(f"  stress rows: {is_stress.sum():.0f} / {len(is_stress)}  weight={STRESS_WEIGHT}")

    N_FOLDS = 5
    gkf = GroupKFold(n_splits=N_FOLDS)

    # ── L1 track ──────────────────────────────────────────────────────────
    oof_lgb  = np.zeros(len(X))
    oof_xgb  = np.zeros(len(X))
    oof_cat  = np.zeros(len(X))
    test_lgb = np.zeros(len(X_te))
    test_xgb = np.zeros(len(X_te))
    test_cat = np.zeros(len(X_te))

    lgb_l1_params = {
        "objective": "regression_l1",
        "metric": "mae",
        "n_estimators": 3000,
        "learning_rate": 0.04,
        "num_leaves": 255,
        "min_child_samples": 20,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l1": 0.1,
        "lambda_l2": 0.1,
        "verbose": -1,
        "n_jobs": 4,
    }
    xgb_params = {
        "objective": "reg:absoluteerror",
        "n_estimators": 3000,
        "learning_rate": 0.04,
        "max_depth": 7,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 0.1,
        "tree_method": "hist",
        "n_jobs": 4,
        "verbosity": 0,
    }

    cv_l1 = []
    print("\n[3] L1 track (stress weight=5)...")
    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X, y_raw, groups)):
        print(f"  Fold {fold+1}/{N_FOLDS}", end="  ")
        Xtr, ytr = X[tr_idx], y_raw[tr_idx]
        Xva, yva = X[va_idx], y_raw[va_idx]
        wtr = sample_w[tr_idx]

        dtrain = lgb.Dataset(Xtr, ytr, weight=wtr, feature_name=feat_cols)
        dval   = lgb.Dataset(Xva, yva, feature_name=feat_cols, reference=dtrain)
        m_lgb  = lgb.train(lgb_l1_params, dtrain, valid_sets=[dval],
                           callbacks=[lgb.early_stopping(100, verbose=False),
                                      lgb.log_evaluation(9999)])
        oof_lgb[va_idx]  = m_lgb.predict(Xva).clip(0)
        test_lgb        += m_lgb.predict(X_te).clip(0) / N_FOLDS

        m_xgb = xgb.XGBRegressor(**xgb_params, early_stopping_rounds=100)
        m_xgb.fit(Xtr, ytr, sample_weight=wtr, eval_set=[(Xva, yva)], verbose=False)
        oof_xgb[va_idx]  = m_xgb.predict(Xva).clip(0)
        test_xgb        += m_xgb.predict(X_te).clip(0) / N_FOLDS

        m_cat = cb.CatBoostRegressor(
            loss_function="MAE", eval_metric="MAE",
            iterations=3000, learning_rate=0.04,
            depth=7, l2_leaf_reg=3,
            early_stopping_rounds=100, verbose=0, thread_count=4,
        )
        m_cat.fit(Xtr, ytr, sample_weight=wtr, eval_set=(Xva, yva))
        oof_cat[va_idx]  = m_cat.predict(Xva).clip(0)
        test_cat        += m_cat.predict(X_te).clip(0) / N_FOLDS

        blend_f = (oof_lgb[va_idx] + oof_xgb[va_idx] + oof_cat[va_idx]) / 3
        mae_f = float(np.mean(np.abs(blend_f - yva)))
        cv_l1.append(mae_f)
        print(f"blend={mae_f:.4f}")

    oof_l1   = (oof_lgb + oof_xgb + oof_cat) / 3
    test_l1  = (test_lgb + test_xgb + test_cat) / 3
    l1_stress = compute_stress_mae(groups, y_raw, oof_l1, STRESS_PATH)
    l1_stress_txt = "N/A" if l1_stress is None else f"{l1_stress:.4f}"
    print(f"  L1 track: cv={np.mean(cv_l1):.4f}  stress={l1_stress_txt}")

    # ── Quantile track (α=0.75) ───────────────────────────────────────────
    oof_q75  = np.zeros(len(X))
    test_q75 = np.zeros(len(X_te))

    lgb_q75_params = {
        "objective": "quantile",
        "alpha": 0.75,
        "metric": "quantile",
        "n_estimators": 3000,
        "learning_rate": 0.04,
        "num_leaves": 255,
        "min_child_samples": 20,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l1": 0.1,
        "lambda_l2": 0.1,
        "verbose": -1,
        "n_jobs": 4,
    }

    print("\n[4] Quantile(α=0.75) track (stress weight=5)...")
    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X, y_raw, groups)):
        print(f"  Fold {fold+1}/{N_FOLDS}", end="  ")
        Xtr, ytr = X[tr_idx], y_raw[tr_idx]
        Xva, yva = X[va_idx], y_raw[va_idx]
        wtr = sample_w[tr_idx]

        dtrain = lgb.Dataset(Xtr, ytr, weight=wtr, feature_name=feat_cols)
        dval   = lgb.Dataset(Xva, yva, feature_name=feat_cols, reference=dtrain)
        m_q75  = lgb.train(lgb_q75_params, dtrain, valid_sets=[dval],
                           callbacks=[lgb.early_stopping(100, verbose=False),
                                      lgb.log_evaluation(9999)])
        oof_q75[va_idx]  = m_q75.predict(Xva).clip(0)
        test_q75        += m_q75.predict(X_te).clip(0) / N_FOLDS

        mae_f = float(np.mean(np.abs(oof_q75[va_idx] - yva)))
        print(f"mae={mae_f:.4f}")

    q75_stress = compute_stress_mae(groups, y_raw, oof_q75, STRESS_PATH)
    q75_stress_txt = "N/A" if q75_stress is None else f"{q75_stress:.4f}"
    print(f"  Q75 track: stress={q75_stress_txt}")

    # ── 블렌드 탐색 (L1 × β + Q75 × (1-β)) ───────────────────────────────
    print("\n[5] β 탐색 (L1 × β + Q75 × (1-β))...")
    print(f"  {'beta':>5}  stress_mae  overall_mae")
    best_beta, best_sm, best_oof_blend = 1.0, float("inf"), oof_l1.copy()
    for beta in np.arange(0.0, 1.01, 0.1):
        oof_blend = beta * oof_l1 + (1 - beta) * oof_q75
        sm = compute_stress_mae(groups, y_raw, oof_blend, STRESS_PATH)
        om = float(np.mean(np.abs(oof_blend - y_raw)))
        if sm is None:
            print(f"  {beta:.1f}    N/A         {om:.4f}")
            if best_sm == float("inf"):
                best_beta = beta; best_oof_blend = oof_blend.copy()
        else:
            marker = " ★" if sm < best_sm else ""
            print(f"  {beta:.1f}    {sm:.4f}      {om:.4f}{marker}")
            if sm < best_sm:
                best_sm = sm; best_beta = beta; best_oof_blend = oof_blend.copy()

    print(f"\n  Best β={best_beta:.1f}  stress_mae={best_sm:.4f}")

    # ── 지표 검증 ──────────────────────────────────────────────────────────
    print("\n[6] 지표 검증...")
    oof_df = pd.DataFrame({
        "scenario_id":   groups,
        "scenario_step": tr_df["time_idx"].values,
        "y_true_raw":    y_raw,
        "pred_raw":      best_oof_blend,
    })
    oof_df.to_csv(OUTPUT_DIR / "oof_for_validation.csv", index=False)
    metrics = run_validation(OUTPUT_DIR / "oof_for_validation.csv",
                             OUTPUT_DIR / "metric_result.json")
    if metrics:
        print(f"  stress_mae:  {metrics['stress_mae']:.4f}  (internal best: 12.2585)")
        print(f"  hybrid_mae:  {metrics['hybrid_mae']:.4f}  (internal best:  9.0621)")
        print(f"  overall_mae: {metrics['overall_mae']:.4f}  (internal best:  8.7199)")
        print(f"  q99_bias:    {metrics.get('q99_bias','N/A')}")
        print(f"  pred_max:    {metrics.get('pred_max','N/A')}")

    # ── 제출 파일 ──────────────────────────────────────────────────────────
    print("\n[7] Submission...")
    te_df_reset = te_df.reset_index(drop=True)
    id_map = {row["ID"]: idx for idx, row in te_df_reset.iterrows()}
    test_l1_ord  = np.array([test_l1[id_map[rid]]  for rid in sample["ID"]])
    test_q75_ord = np.array([test_q75[id_map[rid]] for rid in sample["ID"]])
    test_blend   = best_beta * test_l1_ord + (1 - best_beta) * test_q75_ord

    sub = sample.copy()
    sub["avg_delay_minutes_next_30m"] = test_blend.clip(0)
    sub.to_csv(OUTPUT_DIR / "submission.csv", index=False)
    assert sub["avg_delay_minutes_next_30m"].isna().sum() == 0
    assert len(sub) == len(sample)
    print(f"  submission: mean={test_blend.mean():.4f}  max={test_blend.max():.4f}  ✅")

    elapsed = (time.time() - t0) / 60
    summary = {
        "version": "v8",
        "stress_weight": STRESS_WEIGHT,
        "best_beta": float(best_beta),
        "l1_stress_mae": l1_stress,
        "q75_stress_mae": q75_stress,
        "blend_stress_mae": None if best_sm == float("inf") else best_sm,
        "n_features": len(feat_cols),
        "elapsed_min": elapsed,
        "internal_best_stress_mae": 12.258472101290236,
        "internal_best_hybrid_mae": 9.062095712312988,
        "internal_best_overall_mae": 8.719863326028621,
        "full_metrics": metrics,
    }
    with open(OUTPUT_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 70)
    print("V8 완료")
    print("=" * 70)
    print(f"  stress weight: {STRESS_WEIGHT}")
    print(f"  best beta:     {best_beta:.1f}  (L1×β + Q75×(1-β))")
    if best_sm < float("inf"):
        print(f"  stress_mae:    {best_sm:.4f}  (internal best: 12.2585)")
        delta = best_sm - 12.258472101290236
        verdict = "✅ 개선" if delta < 0 else f"⚠️ 미개선 ({delta:+.4f})"
        print(f"  v5_raw 대비:   {delta:+.4f} → {verdict}")
    print(f"  elapsed:       {elapsed:.1f} min")


if __name__ == "__main__":
    main()
