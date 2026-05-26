"""
V5 Raw Tree: v15 피처셋으로 raw track 재학습
- 타깃: 원본 y (log 변환 없음)
- v4 raw track(구버전)을 v15 피처로 교체
- 학습 후 v15 log track과 alpha 탐색
- 목표: blend stress MAE < v15 단독(10.2081)
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, json, time
from pathlib import Path
from sklearn.model_selection import GroupKFold
import lightgbm as lgb
import xgboost as xgb
import catboost as cb
import subprocess, sys

def resolve_base():
    here = Path(__file__).resolve().parent
    candidates = [here, here.parent]
    scored = []
    for base in candidates:
        score = sum([
            (base / "open (1)" / "train.csv").exists(),
            (base / "stress_scenario_ids.csv").exists(),
            (base / "submission_output_v4_tree" / "submission.csv").exists(),
        ])
        if score:
            scored.append((score, base))
    if scored:
        return max(scored, key=lambda x: x[0])[1]
    raise FileNotFoundError("Could not find project base containing open (1)/train.csv")


BASE        = resolve_base()
DATA_DIR    = BASE / "open (1)"
OUTPUT_DIR  = Path(__file__).parent / "submission_output_v5_raw_tree"
STRESS_PATH = BASE / "stress_scenario_ids.csv"
LOG_OOF_PATH = Path(__file__).parent / "submission_output_v5_log_tree" / "oof_for_validation.csv"
LOG_SUB_PATH = Path(__file__).parent / "submission_output_v5_log_tree" / "submission_log_only.csv"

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
    """v15와 동일"""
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


def stress_mae(scenario_ids, y_true, pred, stress_path):
    if not stress_path.exists(): return None
    ids = set(pd.read_csv(stress_path)["scenario_id"].unique())
    m = np.array([s in ids for s in scenario_ids])
    return float(np.mean(np.abs(y_true[m] - np.clip(pred[m], 0, None)))) if m.sum() else None


def run_validation(oof_csv, out_json):
    tl = Path(__file__).parent / "train_layout_map.csv"
    te = Path(__file__).parent / "test_layout_ids.csv"
    if not (tl.exists() and te.exists()): return None
    r = subprocess.run([
        sys.executable, str(Path(__file__).parent / "local_validation_metrics.py"),
        "--preds", str(oof_csv),
        "--stress-scenarios", str(STRESS_PATH),
        "--train-layout", str(tl), "--test-layout", str(te),
        "--out-json", str(out_json),
    ], capture_output=True, text=True)
    return json.loads(r.stdout) if r.returncode == 0 else None


def main():
    t0 = time.time()
    print("=" * 70)
    print("V5 Raw Tree: v15 피처 + raw target")
    print("=" * 70)

    train_df  = pd.read_csv(DATA_DIR / "train.csv")
    test_df   = pd.read_csv(DATA_DIR / "test.csv")
    layout_df = pd.read_csv(DATA_DIR / "layout_info.csv")
    sample    = pd.read_csv(DATA_DIR / "sample_submission.csv")

    print("[1] Feature engineering...")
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

    N_FOLDS = 5
    gkf = GroupKFold(n_splits=N_FOLDS)

    oof_lgb  = np.zeros(len(X))
    oof_xgb  = np.zeros(len(X))
    oof_cat  = np.zeros(len(X))
    test_lgb = np.zeros(len(X_te))
    test_xgb = np.zeros(len(X_te))
    test_cat = np.zeros(len(X_te))
    cv_maes  = []

    lgb_params = {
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

    print("[2] Training (raw target, L1 loss)...")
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
            iterations=3000, learning_rate=0.04,
            depth=7, l2_leaf_reg=3,
            early_stopping_rounds=100, verbose=0, thread_count=4,
        )
        m_cat.fit(Xtr, ytr, eval_set=(Xva, yva))
        oof_cat[va_idx]  = m_cat.predict(Xva).clip(0)
        test_cat        += m_cat.predict(X_te).clip(0) / N_FOLDS

        blend = (oof_lgb[va_idx] + oof_xgb[va_idx] + oof_cat[va_idx]) / 3
        mae_f = float(np.mean(np.abs(blend - yva)))
        cv_maes.append(mae_f)
        print(f"blend={mae_f:.4f}")

    oof_raw  = (oof_lgb + oof_xgb + oof_cat) / 3
    test_raw = (test_lgb + test_xgb + test_cat) / 3
    raw_stress = stress_mae(groups, y_raw, oof_raw, STRESS_PATH)
    print(f"\n  Raw track CV: {np.mean(cv_maes):.4f}  stress: {raw_stress:.4f}")

    # ID 정렬
    te_df_reset = te_df.reset_index(drop=True)
    id_map = {row["ID"]: idx for idx, row in te_df_reset.iterrows()}
    test_raw_ordered = np.array([test_raw[id_map[rid]] for rid in sample["ID"]])

    # v15 log track OOF 로드
    log_oof_df = pd.read_csv(LOG_OOF_PATH)
    oof_log = log_oof_df["pred_raw"].values   # 이미 scenario 순서 맞음

    # v15 log track test 로드
    log_sub = pd.read_csv(LOG_SUB_PATH)
    test_log_ordered = log_sub["avg_delay_minutes_next_30m"].values

    print("\n[3] Alpha 탐색 (log×(1-α) + raw×α)...")
    print(f"  {'alpha':>6}  stress_mae  cv_note")
    best_alpha, best_stress_val, best_blend_oof = None, float("inf"), None
    sc_ids = tr_df["scenario_id"].values

    for alpha in np.arange(0.05, 0.51, 0.05):
        blend_oof = (1 - alpha) * oof_log + alpha * oof_raw
        sm = stress_mae(sc_ids, y_raw, blend_oof, STRESS_PATH)
        if sm is None:
            print(f"  {alpha:.2f}    N/A (stress_scenario_ids.csv 없음)")
            if best_alpha is None:
                best_alpha = alpha
                best_blend_oof = blend_oof.copy()
            continue
        marker = " ★" if sm < best_stress_val else ""
        print(f"  {alpha:.2f}    {sm:.4f}{marker}")
        if sm < best_stress_val:
            best_stress_val = sm
            best_alpha = alpha
            best_blend_oof = blend_oof.copy()

    if best_alpha is None:
        raise RuntimeError("Failed to select alpha for raw/log blend")

    if best_stress_val < float("inf"):
        print(f"\n  Best alpha={best_alpha:.2f}  stress MAE={best_stress_val:.4f}  (v15 log-only: 10.2081)")
    else:
        print(f"\n  Best alpha={best_alpha:.2f}  stress MAE=N/A (stress_scenario_ids.csv 없음)")

    # best blend OOF 저장 + 검증
    oof_val_df = pd.DataFrame({
        "scenario_id":   sc_ids,
        "scenario_step": tr_df["time_idx"].values,
        "y_true_raw":    y_raw,
        "pred_raw":      best_blend_oof,
    })
    oof_val_df.to_csv(OUTPUT_DIR / "oof_blend_for_validation.csv", index=False)
    metrics = run_validation(OUTPUT_DIR / "oof_blend_for_validation.csv",
                             OUTPUT_DIR / "metric_result.json")
    if metrics:
        print(f"\n  [local_validation_metrics]")
        print(f"  stress_mae:  {metrics['stress_mae']:.4f}  (v15: 10.2081)")
        print(f"  hybrid_mae:  {metrics['hybrid_mae']:.4f}  (v15: 9.0572)")
        print(f"  q99_bias:    {metrics.get('q99_bias','N/A')}")

    # 제출 파일
    blend_test = (1 - best_alpha) * test_log_ordered + best_alpha * test_raw_ordered
    sub = sample.copy()
    sub["avg_delay_minutes_next_30m"] = blend_test.clip(0)
    sub.to_csv(OUTPUT_DIR / "submission.csv", index=False)
    assert sub["avg_delay_minutes_next_30m"].isna().sum() == 0
    assert len(sub) == len(sample)
    print(f"\n  submission: mean={blend_test.mean():.4f}  max={blend_test.max():.4f}  ✅")

    elapsed = (time.time() - t0) / 60
    summary = {
        "version": "v5_raw+v5_log_blend",
        "best_alpha": float(best_alpha),
        "stress_mae_blend": None if best_stress_val == float("inf") else best_stress_val,
        "raw_track_stress": raw_stress,
        "raw_track_cv": float(np.mean(cv_maes)),
        "n_features": len(feat_cols),
        "elapsed_min": elapsed,
        "v15_log_stress": 10.2081,
        "full_metrics": metrics,
    }
    with open(OUTPUT_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 70)
    if best_stress_val < float("inf"):
        delta = best_stress_val - 10.2081
        verdict = "✅ 개선 → 제출 후보" if delta < 0 else f"⚠️ 미개선 ({delta:+.4f})"
        print(f"  최종 blend stress MAE: {best_stress_val:.4f}  {verdict}")
    else:
        print("  최종 blend stress MAE: N/A (stress_scenario_ids.csv 없음)")
    print(f"  alpha={best_alpha:.2f}  elapsed={elapsed:.1f}min")
    print("=" * 70)


if __name__ == "__main__":
    main()
