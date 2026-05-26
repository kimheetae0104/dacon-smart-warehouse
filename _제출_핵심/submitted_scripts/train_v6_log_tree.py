"""
V6 Log Tree (v16):
- v15 피처셋 전체 유지 (pack_saturation + 결측 indicator)
- 추가1: Sample Reweighting (stress ×3, unseen layout ×2, 나머지 ×1)
- 추가2: Huber loss (delta=15) — tail 과소예측 완화
- 목표: stress MAE < 9.5 (v15: 10.2081)
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, json, time
from pathlib import Path
from sklearn.model_selection import GroupKFold
import lightgbm as lgb
import xgboost as xgb
import catboost as cb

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
OUTPUT_DIR  = Path(__file__).parent / "submission_output_v6_log_tree"
STRESS_PATH = BASE / "stress_scenario_ids.csv"
V4_RAW_PATH = BASE / "submission_output_v4_tree" / "submission.csv"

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
    """v15와 동일한 피처 엔지니어링"""
    df = df.copy()
    df["__n__"] = df["ID"].str.extract(r"(\d+)", expand=False).fillna("0").astype(int)
    df = df.sort_values(["scenario_id","__n__"]).reset_index(drop=True)
    df = df.merge(layout_df, on="layout_id", how="left")
    df["time_idx"]       = df.groupby("scenario_id").cumcount()
    df["time_frac"]      = df["time_idx"] / 24.0
    df["time_remaining"] = 24 - df["time_idx"]

    # 결측 indicator (fillna 전)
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

    # pack saturation (v15)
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


def build_sample_weights(tr_df, stress_ids, test_layout_ids):
    """stress 시나리오 ×3, unseen layout 시나리오 ×2, 나머지 ×1"""
    n = len(tr_df)
    w = np.ones(n, dtype=np.float32)

    # unseen layout: test에 있는 layout ID
    unseen_mask = tr_df["layout_id"].isin(test_layout_ids)
    w[unseen_mask] = 2.0

    # stress 시나리오
    stress_mask = tr_df["scenario_id"].isin(stress_ids)
    w[stress_mask] = 3.0

    return w


def compute_stress_mae(oof_df, stress_path):
    if not stress_path.exists():
        return None
    stress_ids = set(pd.read_csv(stress_path)["scenario_id"].unique())
    mask = oof_df["scenario_id"].isin(stress_ids)
    if mask.sum() == 0:
        return None
    sub = oof_df[mask]
    return float(np.mean(np.abs(sub["y_true"].values - np.clip(sub["pred"].values, 0, None))))


def main():
    t0 = time.time()
    print("=" * 70)
    print("V6 Log Tree (v16): sample reweighting + Huber loss")
    print("=" * 70)

    print("\n[1/5] Loading data...")
    train_df  = pd.read_csv(DATA_DIR / "train.csv")
    test_df   = pd.read_csv(DATA_DIR / "test.csv")
    layout_df = pd.read_csv(DATA_DIR / "layout_info.csv")
    sample    = pd.read_csv(DATA_DIR / "sample_submission.csv")

    stress_ids     = set(pd.read_csv(STRESS_PATH)["scenario_id"].unique()) if STRESS_PATH.exists() else set()
    test_layout_ids = set(test_df["layout_id"].unique())

    print("[2/5] Feature engineering (v15 피처셋 동일)...")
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
    y_log  = np.log1p(y_raw)
    X_te   = te_df[feat_cols].values.astype(np.float32)
    groups = tr_df["scenario_id"].values

    # sample weights
    sample_w = build_sample_weights(tr_df, stress_ids, test_layout_ids)
    stress_count   = (tr_df["scenario_id"].isin(stress_ids)).sum()
    unseen_count   = tr_df["layout_id"].isin(test_layout_ids).sum()
    print(f"  features: {len(feat_cols)}")
    print(f"  stress rows: {stress_count}  unseen layout rows: {unseen_count}")
    print(f"  weight dist: mean={sample_w.mean():.3f}  max={sample_w.max():.1f}")

    N_FOLDS = 5
    gkf = GroupKFold(n_splits=N_FOLDS)

    oof_lgb  = np.zeros(len(X))
    oof_xgb  = np.zeros(len(X))
    oof_cat  = np.zeros(len(X))
    test_lgb = np.zeros(len(X_te))
    test_xgb = np.zeros(len(X_te))
    test_cat = np.zeros(len(X_te))
    cv_maes  = []

    # Huber delta=15: L1 수준이지만 tail에 더 유연
    lgb_params = {
        "objective": "huber",
        "alpha": 0.9,          # quantile-like Huber parameter
        "metric": "huber",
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
        "objective": "reg:pseudohubererror",   # XGBoost Huber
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

    print("\n[3/5] Training (sample reweighting + Huber loss)...")
    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X, y_raw, groups)):
        print(f"\n  === Fold {fold+1}/{N_FOLDS} ===")
        Xtr, ytr_log = X[tr_idx], y_log[tr_idx]
        Xva, yva_raw = X[va_idx], y_raw[va_idx]
        wtr = sample_w[tr_idx]

        # LightGBM with weights
        dtrain = lgb.Dataset(Xtr, ytr_log, weight=wtr, feature_name=feat_cols)
        dval   = lgb.Dataset(Xva, np.log1p(yva_raw), feature_name=feat_cols, reference=dtrain)
        m_lgb  = lgb.train(lgb_params, dtrain, valid_sets=[dval],
                           callbacks=[lgb.early_stopping(100, verbose=False),
                                      lgb.log_evaluation(500)])
        oof_lgb[va_idx]  = np.expm1(m_lgb.predict(Xva)).clip(0)
        test_lgb        += np.expm1(m_lgb.predict(X_te)).clip(0) / N_FOLDS

        # XGBoost with weights
        m_xgb = xgb.XGBRegressor(**xgb_params, early_stopping_rounds=100)
        m_xgb.fit(Xtr, ytr_log, sample_weight=wtr,
                  eval_set=[(Xva, np.log1p(yva_raw))], verbose=False)
        oof_xgb[va_idx]  = np.expm1(m_xgb.predict(Xva)).clip(0)
        test_xgb        += np.expm1(m_xgb.predict(X_te)).clip(0) / N_FOLDS

        # CatBoost with weights
        m_cat = cb.CatBoostRegressor(
            loss_function="Huber:delta=15",
            eval_metric="MAE",
            iterations=3000, learning_rate=0.04,
            depth=7, l2_leaf_reg=3,
            early_stopping_rounds=100, verbose=0, thread_count=4,
        )
        m_cat.fit(Xtr, ytr_log, sample_weight=wtr, eval_set=(Xva, np.log1p(yva_raw)))
        oof_cat[va_idx]  = np.expm1(m_cat.predict(Xva)).clip(0)
        test_cat        += np.expm1(m_cat.predict(X_te)).clip(0) / N_FOLDS

        fold_blend = (oof_lgb[va_idx] + oof_xgb[va_idx] + oof_cat[va_idx]) / 3
        mae_f = float(np.mean(np.abs(fold_blend - yva_raw)))
        cv_maes.append(mae_f)
        print(f"  LGB={np.mean(np.abs(oof_lgb[va_idx]-yva_raw)):.4f}  "
              f"XGB={np.mean(np.abs(oof_xgb[va_idx]-yva_raw)):.4f}  "
              f"CAT={np.mean(np.abs(oof_cat[va_idx]-yva_raw)):.4f}  blend={mae_f:.4f}")

    oof_log  = (oof_lgb + oof_xgb + oof_cat) / 3
    test_log = (test_lgb + test_xgb + test_cat) / 3
    print(f"\n  CV MAE (mean): {np.mean(cv_maes):.4f}")
    print(f"  OOF MAE:       {np.mean(np.abs(oof_log - y_raw)):.4f}")

    # [4/5] 지표 검증
    print("\n[4/5] 지표 검증 (local_validation_metrics)...")
    oof_df = pd.DataFrame({
        "scenario_id":   tr_df["scenario_id"].values,
        "scenario_step": tr_df["time_idx"].values,
        "y_true_raw":    y_raw,
        "pred_raw":      oof_log,
    })
    oof_df.to_csv(OUTPUT_DIR / "oof_for_validation.csv", index=False)

    stress_mae = compute_stress_mae(
        pd.DataFrame({"scenario_id": tr_df["scenario_id"].values, "y_true": y_raw, "pred": oof_log}),
        STRESS_PATH
    )
    print(f"  stress MAE: {stress_mae:.4f}" if stress_mae else "  stress MAE: N/A")

    # local_validation_metrics 실행
    tl_path = Path(__file__).parent / "train_layout_map.csv"
    te_path = Path(__file__).parent / "test_layout_ids.csv"
    if tl_path.exists() and te_path.exists():
        import subprocess, sys
        result = subprocess.run([
            sys.executable, str(Path(__file__).parent / "local_validation_metrics.py"),
            "--preds", str(OUTPUT_DIR / "oof_for_validation.csv"),
            "--stress-scenarios", str(STRESS_PATH),
            "--train-layout", str(tl_path),
            "--test-layout", str(te_path),
            "--out-json", str(OUTPUT_DIR / "metric_result.json"),
        ], capture_output=True, text=True)
        if result.returncode == 0:
            metrics = json.loads(result.stdout)
            print(f"  stress_mae:  {metrics['stress_mae']:.4f}  (v15: 10.2081)")
            print(f"  hybrid_mae:  {metrics['hybrid_mae']:.4f}  (v15: 9.0572)")
            print(f"  q99_bias:    {metrics.get('q99_bias', 'N/A')}")
        else:
            print(f"  validation error: {result.stderr[:200]}")

    # [5/5] 제출 파일
    print("\n[5/5] Test prediction & blend...")
    te_df_reset = te_df.reset_index(drop=True)
    id_map = {row["ID"]: idx for idx, row in te_df_reset.iterrows()}
    test_log_ordered = np.array([test_log[id_map[rid]] for rid in sample["ID"]])

    sub_log = sample.copy()
    sub_log["avg_delay_minutes_next_30m"] = test_log_ordered.clip(0)
    sub_log.to_csv(OUTPUT_DIR / "submission_log_only.csv", index=False)
    print(f"  log-only: mean={test_log_ordered.mean():.4f}  max={test_log_ordered.max():.4f}")

    ALPHA = 0.15
    if V4_RAW_PATH.exists():
        raw_pred = pd.read_csv(V4_RAW_PATH)["avg_delay_minutes_next_30m"].values
        blend = (1 - ALPHA) * test_log_ordered + ALPHA * raw_pred
        sub_blend = sample.copy()
        sub_blend["avg_delay_minutes_next_30m"] = blend.clip(0)
        sub_blend.to_csv(OUTPUT_DIR / "submission.csv", index=False)
        assert sub_blend["avg_delay_minutes_next_30m"].isna().sum() == 0
        assert len(sub_blend) == len(sample)
        print(f"  blend(α={ALPHA}): mean={blend.mean():.4f}  max={blend.max():.4f}")
        print(f"  ✅ submission.csv 검증 통과")

    elapsed = (time.time() - t0) / 60
    summary = {
        "version": "v16",
        "cv_mae_mean": float(np.mean(cv_maes)),
        "oof_mae": float(np.mean(np.abs(oof_log - y_raw))),
        "stress_mae": stress_mae,
        "n_features": len(feat_cols),
        "alpha": ALPHA,
        "elapsed_min": elapsed,
        "v15_stress_mae": 10.2081,
        "changes": ["sample_reweighting(stress×3,unseen×2)", "Huber_loss"],
    }
    with open(OUTPUT_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 70)
    print("V16 완료")
    print("=" * 70)
    print(f"  stress MAE: {stress_mae:.4f}" if stress_mae else "  stress MAE: N/A")
    print(f"  CV MAE:     {np.mean(cv_maes):.4f}")
    print(f"  elapsed:    {elapsed:.1f} min")
    print(f"  output:     {OUTPUT_DIR}/")
    if stress_mae:
        delta = stress_mae - 10.2081
        verdict = "개선 ✅ → 제출 후보" if delta < 0 else f"미개선 ⚠️ ({delta:+.4f})"
        print(f"\n  v15 대비 Δ stress: {delta:+.4f} → {verdict}")


if __name__ == "__main__":
    main()
