"""
V5 Log Tree (v15):
- v14 피처셋 유지 (train_v4_log_tree.py 기반)
- 추가1: pack_saturation (3피처) — 포장 스테이션 비선형 포화 표현
- 추가2: 결측 indicator — 결측 패턴을 피처로 제공
- 목표: stress MAE < 10.2 (v14 baseline: 10.6259)
- 제출 기준: stress 개선 + hybrid 크게 악화 없음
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


BASE       = resolve_base()
DATA_DIR   = BASE / "open (1)"
OUTPUT_DIR = Path(__file__).parent / "submission_output_v5_log_tree"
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
    df = df.copy()
    df["__n__"] = df["ID"].str.extract(r"(\d+)", expand=False).fillna("0").astype(int)
    df = df.sort_values(["scenario_id","__n__"]).reset_index(drop=True)
    df = df.merge(layout_df, on="layout_id", how="left")
    df["time_idx"]       = df.groupby("scenario_id").cumcount()
    df["time_frac"]      = df["time_idx"] / 24.0
    df["time_remaining"] = 24 - df["time_idx"]

    # ── [NEW] 결측 indicator (fillna 전에 계산) ──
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

    # ── fillna (v14 동일) ──
    num_cols = [c for c in df.select_dtypes(include="number").columns
                if c not in {"avg_delay_minutes_next_30m","__n__"}]
    for c in num_cols:
        if df[c].isna().any():
            df[c] = df[c].fillna(df[c].median())

    grp = df.groupby("scenario_id")

    # ── lag / lead / diff (v14 동일) ──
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

    # ── rolling (v14 동일) ──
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

    # ── EWM (v14 동일) ──
    for col in EXP_COLS:
        if col not in df.columns: continue
        df[f"{col}__expmean"]       = (grp[col].shift(1).fillna(0)
                                       .transform(lambda x: x.ewm(alpha=0.3, adjust=False).mean()))
        df[f"{col}__delta_expmean"] = df[col] - df[f"{col}__expmean"]

    # ── order spike / cummax (v14 동일) ──
    if "order_inflow_15m" in df.columns:
        g_order = grp["order_inflow_15m"]
        df["order_inflow__cummax"] = g_order.shift(1).transform(lambda x: x.expanding().max())
        df["order_inflow__spike"]  = (df["order_inflow_15m"] -
            g_order.shift(1).transform(lambda x: x.rolling(5, min_periods=1).mean())).clip(lower=0)

    # ── 충전기 피처 (v14 동일) ──
    if "charger_count" in df.columns:
        df["charger_util"]       = df["robot_charging"] / df["charger_count"].clip(lower=1)
        df["charge_queue_ratio"] = df["charge_queue_length"] / df["charger_count"].clip(lower=1)
        df["charger_excess"]     = (df["charge_queue_length"] - df["charger_count"]).clip(lower=0)

    # ── 로봇 피처 (v14 동일) ──
    if "robot_total" in df.columns:
        df["robot_util"]       = df["robot_active"] / df["robot_total"].clip(lower=1)
        df["robot_idle_ratio"] = df["robot_idle"] / df["robot_total"].clip(lower=1)
        df["area_per_robot"]   = df["floor_area_sqm"] / df["robot_total"].clip(lower=1)

    # ── order_per_station (v14 동일) ──
    if "pack_station_count" in df.columns:
        df["order_per_station"] = df["order_inflow_15m"] / df["pack_station_count"].clip(lower=1)

    # ── eff_cap / queue_est (v14 동일) ──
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

    # ── 배터리 피처 (v14 동일) ──
    if "battery_mean" in df.columns:
        df["battery_below_44"] = (44.0 - df["battery_mean"]).clip(lower=0)
        if "charger_count" in df.columns:
            df["robot_crisis"] = df["battery_below_44"] * df["charge_queue_ratio"].fillna(0)

    # ── fault 교호항 (v14 동일) ──
    if "fault_count_15m" in df.columns and "order_inflow_15m" in df.columns:
        df["fault_order_interact"] = df["fault_count_15m"] * df["order_inflow_15m"]

    # ── 시나리오 집계 통계 (v14 동일) ──
    for col in ["order_inflow_15m","congestion_score","fault_count_15m",
                "charger_util","charge_queue_ratio","robot_util","capacity_stress"]:
        if col not in df.columns: continue
        df[f"{col}__sc_mean"] = grp[col].transform("mean")
        df[f"{col}__sc_max"]  = grp[col].transform("max")
        df[f"{col}__sc_std"]  = grp[col].transform("std").fillna(0)

    # ── [NEW] Pack Saturation (비선형 포화 피처) ──
    if "pack_utilization" in df.columns:
        pu = df["pack_utilization"].clip(0, 0.99)
        df["pack_saturation"] = 1.0 / (1.0 - pu).clip(lower=0.01)
        if "order_per_station" in df.columns:
            df["pack_sat_x_order"] = df["pack_saturation"] * df["order_per_station"]
        df["pack_saturation__expmean"] = (grp["pack_saturation"].shift(1).fillna(1.0)
                                           .transform(lambda x: x.ewm(alpha=0.3, adjust=False).mean()))

    # ── layout type dummy (v14 동일) ──
    if "layout_type" in df.columns:
        cats = sorted(layout_df["layout_type"].dropna().astype(str).unique())
        dum  = pd.get_dummies(
            pd.Categorical(df["layout_type"].astype(str), categories=cats),
            prefix="lt", dummy_na=False).astype(np.float32)
        df = pd.concat([df, dum], axis=1)

    return df


def compute_stress_mae(oof_df, stress_path):
    if not stress_path.exists():
        return None
    stress_ids = pd.read_csv(stress_path)["scenario_id"].unique()
    mask = oof_df["scenario_id"].isin(stress_ids)
    if mask.sum() == 0:
        return None
    sub = oof_df[mask]
    return float(np.mean(np.abs(sub["y_true"].values - np.clip(sub["pred"].values, 0, None))))


def main():
    t0 = time.time()
    print("=" * 70)
    print("V5 Log Tree (v15): pack_saturation + 결측 indicator")
    print("=" * 70)

    print("\n[1/5] Loading data...")
    train_df  = pd.read_csv(DATA_DIR / "train.csv")
    test_df   = pd.read_csv(DATA_DIR / "test.csv")
    layout_df = pd.read_csv(DATA_DIR / "layout_info.csv")
    sample    = pd.read_csv(DATA_DIR / "sample_submission.csv")

    print("[2/5] Feature engineering (v15 = v14 + pack_saturation + missing)...")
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

    print(f"  features: {len(feat_cols)}  (v14 baseline ~86)")
    print(f"  train: {X.shape}  test: {X_te.shape}")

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

    print("\n[3/5] Training (LGB + XGB + CAT, log1p target)...")
    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X, y_raw, groups)):
        print(f"\n  === Fold {fold+1}/{N_FOLDS} ===")
        Xtr, ytr_log = X[tr_idx], y_log[tr_idx]
        Xva, yva_raw = X[va_idx], y_raw[va_idx]

        dtrain = lgb.Dataset(Xtr, ytr_log, feature_name=feat_cols)
        dval   = lgb.Dataset(Xva, np.log1p(yva_raw), feature_name=feat_cols, reference=dtrain)
        m_lgb  = lgb.train(lgb_params, dtrain, valid_sets=[dval],
                           callbacks=[lgb.early_stopping(100, verbose=False),
                                      lgb.log_evaluation(500)])
        oof_lgb[va_idx]  = np.expm1(m_lgb.predict(Xva)).clip(0)
        test_lgb        += np.expm1(m_lgb.predict(X_te)).clip(0) / N_FOLDS

        m_xgb = xgb.XGBRegressor(**xgb_params, early_stopping_rounds=100)
        m_xgb.fit(Xtr, ytr_log, eval_set=[(Xva, np.log1p(yva_raw))], verbose=False)
        oof_xgb[va_idx]  = np.expm1(m_xgb.predict(Xva)).clip(0)
        test_xgb        += np.expm1(m_xgb.predict(X_te)).clip(0) / N_FOLDS

        m_cat = cb.CatBoostRegressor(
            loss_function="MAE", eval_metric="MAE",
            iterations=3000, learning_rate=0.04,
            depth=7, l2_leaf_reg=3,
            early_stopping_rounds=100, verbose=0, thread_count=4,
        )
        m_cat.fit(Xtr, ytr_log, eval_set=(Xva, np.log1p(yva_raw)))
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

    # ── [4/5] stress MAE 계산 ──
    print("\n[4/5] Stress MAE 계산...")
    oof_df = pd.DataFrame({
        "scenario_id": tr_df["scenario_id"].values,
        "time_idx":    tr_df["time_idx"].values,
        "y_true":      y_raw,
        "pred":        oof_log,
    })
    stress_mae = compute_stress_mae(oof_df, STRESS_PATH)
    if stress_mae is not None:
        print(f"  v15 log track stress MAE: {stress_mae:.4f}")
        print(f"  v14 baseline:             10.6273  (cat_centered log track)")
        delta = stress_mae - 10.6273
        print(f"  Δ stress MAE:             {delta:+.4f}  ({'개선' if delta < 0 else '악화'})")
    else:
        print(f"  stress_scenario_ids.csv 없음 — stress MAE 생략")

    oof_df.to_csv(OUTPUT_DIR / "oof_predictions.csv", index=False)

    # ── [5/5] test 예측 + 블렌드 ──
    print("\n[5/5] Test prediction & blend...")
    te_df_reset = te_df.reset_index(drop=True)
    id_map = {row["ID"]: idx for idx, row in te_df_reset.iterrows()}
    test_log_ordered = np.array([test_log[id_map[rid]] for rid in sample["ID"]])

    # log-only 저장
    sub_log = sample.copy()
    sub_log["avg_delay_minutes_next_30m"] = test_log_ordered.clip(0)
    sub_log.to_csv(OUTPUT_DIR / "submission_log_only.csv", index=False)
    print(f"  log-only: mean={test_log_ordered.mean():.4f}  max={test_log_ordered.max():.4f}")

    # v4 raw track 블렌드 (alpha=0.15)
    ALPHA = 0.15
    if V4_RAW_PATH.exists():
        raw_pred = pd.read_csv(V4_RAW_PATH)["avg_delay_minutes_next_30m"].values
        assert len(raw_pred) == len(test_log_ordered), "raw track length mismatch"
        blend = (1 - ALPHA) * test_log_ordered + ALPHA * raw_pred
        sub_blend = sample.copy()
        sub_blend["avg_delay_minutes_next_30m"] = blend.clip(0)
        sub_blend.to_csv(OUTPUT_DIR / "submission.csv", index=False)
        print(f"  blend(α={ALPHA}): mean={blend.mean():.4f}  max={blend.max():.4f}")
        assert sub_blend["avg_delay_minutes_next_30m"].isna().sum() == 0
        assert len(sub_blend) == len(sample)
        print(f"  ✅ submission.csv 검증 통과 (NaN없음, 길이일치)")
    else:
        print(f"  ⚠️ v4 raw track 없음 → log-only를 submission.csv로 복사")
        sub_log.to_csv(OUTPUT_DIR / "submission.csv", index=False)

    summary = {
        "version": "v15",
        "cv_mae_mean": float(np.mean(cv_maes)),
        "oof_mae": float(np.mean(np.abs(oof_log - y_raw))),
        "stress_mae": stress_mae,
        "n_features": len(feat_cols),
        "alpha": ALPHA,
        "elapsed_min": (time.time() - t0) / 60,
        "v14_stress_mae_baseline": 10.6259,
        "new_features": ["pack_saturation", "pack_sat_x_order", "pack_saturation__expmean",
                         "missing indicators", "sc_missing_ratio"],
    }
    with open(OUTPUT_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 70)
    print("V15 완료")
    print("=" * 70)
    print(f"  stress MAE:   {stress_mae:.4f}" if stress_mae else "  stress MAE: N/A")
    print(f"  CV MAE:       {np.mean(cv_maes):.4f}")
    print(f"  features:     {len(feat_cols)}")
    print(f"  elapsed:      {summary['elapsed_min']:.1f} min")
    print(f"  output:       {OUTPUT_DIR}/")
    if stress_mae:
        if stress_mae < 10.6259:
            print(f"\n✅ v14 stress MAE 개선 ({stress_mae:.4f} < 10.6259) → 제출 후보")
        else:
            print(f"\n⚠️ v14 stress MAE 미개선 ({stress_mae:.4f} >= 10.6259) → 제출 보류")


if __name__ == "__main__":
    main()
