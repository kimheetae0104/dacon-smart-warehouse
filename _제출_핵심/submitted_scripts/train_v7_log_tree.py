"""
V7 Log Tree (v17): Adversarial Reweighting
- v15 피처셋 유지
- v16 실패 원인: Huber+log 조합 → L1으로 복귀
- [NEW] Adversarial reweighting: 각 시나리오의 test-like probability → sample weight
  weight_i = softmax(score_i × temperature), temperature 탐색: 5, 10, 20
- 목표: stress MAE < 9.0 (v15: 10.2081)
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, json, time
from pathlib import Path
from sklearn.model_selection import GroupKFold, KFold
from sklearn.metrics import roc_auc_score
import lightgbm as lgb
import xgboost as xgb
import catboost as cb
import subprocess, sys

def resolve_base():
    here = Path(__file__).resolve().parent
    if (here / "open (1)" / "train.csv").exists():
        return here
    raise FileNotFoundError("Could not find project base containing open (1)/train.csv")


BASE        = resolve_base()
DATA_DIR    = BASE / "open (1)"
OUTPUT_DIR  = Path(__file__).parent / "submission_output_v7_log_tree"
STRESS_PATH = BASE / "internal_stress_scenario_ids.csv"
V5_RAW_PATH = Path(__file__).parent / "submission_output_v5_raw_tree" / "submission.csv"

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
    """v15와 동일 피처 엔지니어링"""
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


def compute_adversarial_weights(tr_df, te_df, feat_cols, temperature=10.0):
    """
    Adversarial model (train=0, test=1) OOF로 각 train row의 test-like probability 계산.
    softmax(score × temperature) → sample weight
    """
    print(f"  [Adv] computing test-like probabilities (temperature={temperature})...")
    combined = pd.concat([tr_df[feat_cols].assign(__lbl=0),
                          te_df[feat_cols].assign(__lbl=1)], ignore_index=True)
    X_adv = combined[feat_cols].values.astype(np.float32)
    y_adv = combined["__lbl"].values.astype(np.int32)
    n_tr  = len(tr_df)

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_prob = np.zeros(len(X_adv))
    aucs = []
    for tr_idx, va_idx in kf.split(X_adv):
        m = lgb.LGBMClassifier(
            n_estimators=300, learning_rate=0.05,
            num_leaves=63, n_jobs=4, verbose=-1, random_state=42,
        )
        m.fit(X_adv[tr_idx], y_adv[tr_idx],
              eval_set=[(X_adv[va_idx], y_adv[va_idx])],
              callbacks=[lgb.early_stopping(30, verbose=False)])
        p = m.predict_proba(X_adv[va_idx])[:, 1]
        oof_prob[va_idx] = p
        if len(np.unique(y_adv[va_idx])) == 2:
            aucs.append(roc_auc_score(y_adv[va_idx], p))

    print(f"  [Adv] adversarial AUC: {np.mean(aucs):.4f}")

    # train rows만 추출
    tr_prob = oof_prob[:n_tr]
    print(f"  [Adv] train test-like prob: mean={tr_prob.mean():.4f}  max={tr_prob.max():.4f}")

    # softmax 기반 weight
    scores = tr_prob * temperature
    scores -= scores.max()  # numerical stability
    w = np.exp(scores)
    w = w / w.mean()        # 평균 weight = 1 (총 학습량 유지)
    w = np.clip(w, 0.1, 10.0)  # 극단값 제한

    print(f"  [Adv] weights: mean={w.mean():.3f}  max={w.max():.3f}  min={w.min():.3f}")
    return w


def compute_stress_mae(scenario_ids, y_true, pred, stress_path):
    if not stress_path.exists():
        return None
    stress_ids = set(pd.read_csv(stress_path)["scenario_id"].unique())
    mask = np.array([s in stress_ids for s in scenario_ids])
    if mask.sum() == 0:
        return None
    return float(np.mean(np.abs(y_true[mask] - np.clip(pred[mask], 0, None))))


def run_validation(oof_csv, stress_path, out_json):
    tl = Path(__file__).parent / "train_layout_map.csv"
    te = Path(__file__).parent / "test_layout_ids.csv"
    if not (tl.exists() and te.exists()):
        return None
    r = subprocess.run([
        sys.executable, str(Path(__file__).parent / "local_validation_metrics.py"),
        "--preds", str(oof_csv),
        "--stress-scenarios", str(stress_path),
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
    print("V7 Log Tree (v17): Adversarial Reweighting")
    print("=" * 70)

    print("\n[1/6] Loading data...")
    train_df  = pd.read_csv(DATA_DIR / "train.csv")
    test_df   = pd.read_csv(DATA_DIR / "test.csv")
    layout_df = pd.read_csv(DATA_DIR / "layout_info.csv")
    sample    = pd.read_csv(DATA_DIR / "sample_submission.csv")

    print("[2/6] Feature engineering (v15 피처셋)...")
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

    print(f"  features: {len(feat_cols)}")

    # 적대적 모델은 1번만 실행 (temperature는 weight scaling에만 사용)
    TEMPERATURES = [5.0, 10.0, 20.0]
    best_stress, best_temp, best_oof = float("inf"), None, None
    best_test, best_cv, metrics = None, None, None

    print("\n[3/6] Adversarial weights (1회 실행, temperature 탐색용)...")
    combined = pd.concat([tr_df[feat_cols].assign(__lbl=0),
                          te_df[feat_cols].assign(__lbl=1)], ignore_index=True)
    X_adv = combined[feat_cols].values.astype(np.float32)
    y_adv = combined["__lbl"].values.astype(np.int32)
    n_tr_adv = len(tr_df)
    from sklearn.model_selection import KFold
    from sklearn.metrics import roc_auc_score as _roc
    kf_adv = KFold(n_splits=5, shuffle=True, random_state=42)
    adv_oof_prob = np.zeros(len(X_adv))
    adv_aucs = []
    for tr_idx_, va_idx_ in kf_adv.split(X_adv):
        m_adv = lgb.LGBMClassifier(
            n_estimators=300, learning_rate=0.05,
            num_leaves=63, n_jobs=4, verbose=-1, random_state=42,
        )
        m_adv.fit(X_adv[tr_idx_], y_adv[tr_idx_],
                  eval_set=[(X_adv[va_idx_], y_adv[va_idx_])],
                  callbacks=[lgb.early_stopping(30, verbose=False)])
        p_ = m_adv.predict_proba(X_adv[va_idx_])[:, 1]
        adv_oof_prob[va_idx_] = p_
        if len(np.unique(y_adv[va_idx_])) == 2:
            adv_aucs.append(_roc(y_adv[va_idx_], p_))
    tr_prob_base = adv_oof_prob[:n_tr_adv]
    print(f"  adversarial AUC: {np.mean(adv_aucs):.4f}")
    print(f"  train test-like prob: mean={tr_prob_base.mean():.4f}  max={tr_prob_base.max():.4f}")

    for temperature in TEMPERATURES:
        print(f"\n  temperature={temperature}")
        scores_ = tr_prob_base * temperature
        scores_ -= scores_.max()
        sample_w = np.exp(scores_)
        sample_w = sample_w / sample_w.mean()
        sample_w = np.clip(sample_w, 0.1, 10.0)
        print(f"  weights: mean={sample_w.mean():.3f}  max={sample_w.max():.3f}  min={sample_w.min():.3f}")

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
            "objective": "regression_l1",  # L1 (Huber 제거)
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
            "objective": "reg:absoluteerror",  # L1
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

        print(f"[4/6] Training with temperature={temperature}...")
        for fold, (tr_idx, va_idx) in enumerate(gkf.split(X, y_raw, groups)):
            print(f"  Fold {fold+1}/{N_FOLDS}", end="  ")
            Xtr, ytr_log = X[tr_idx], y_log[tr_idx]
            Xva, yva_raw = X[va_idx], y_raw[va_idx]
            wtr = sample_w[tr_idx]

            dtrain = lgb.Dataset(Xtr, ytr_log, weight=wtr, feature_name=feat_cols)
            dval   = lgb.Dataset(Xva, np.log1p(yva_raw), feature_name=feat_cols, reference=dtrain)
            m_lgb  = lgb.train(lgb_params, dtrain, valid_sets=[dval],
                               callbacks=[lgb.early_stopping(100, verbose=False),
                                          lgb.log_evaluation(9999)])
            oof_lgb[va_idx]  = np.expm1(m_lgb.predict(Xva)).clip(0)
            test_lgb        += np.expm1(m_lgb.predict(X_te)).clip(0) / N_FOLDS

            m_xgb = xgb.XGBRegressor(**xgb_params, early_stopping_rounds=100)
            m_xgb.fit(Xtr, ytr_log, sample_weight=wtr,
                      eval_set=[(Xva, np.log1p(yva_raw))], verbose=False)
            oof_xgb[va_idx]  = np.expm1(m_xgb.predict(Xva)).clip(0)
            test_xgb        += np.expm1(m_xgb.predict(X_te)).clip(0) / N_FOLDS

            m_cat = cb.CatBoostRegressor(
                loss_function="MAE",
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
            print(f"blend={mae_f:.4f}")

        oof_log = (oof_lgb + oof_xgb + oof_cat) / 3
        stress_mae = compute_stress_mae(groups, y_raw, oof_log, STRESS_PATH)
        if stress_mae is None:
            print(f"  temp={temperature}: stress=N/A  cv={np.mean(cv_maes):.4f}")
        else:
            print(f"  temp={temperature}: stress={stress_mae:.4f}  cv={np.mean(cv_maes):.4f}")

        if stress_mae is not None and stress_mae < best_stress:
            best_stress = stress_mae
            best_temp   = temperature
            best_oof    = oof_log.copy()
            best_test   = ((test_lgb + test_xgb + test_cat) / 3).copy()
            best_cv     = float(np.mean(cv_maes))
        elif best_temp is None:
            best_temp = temperature
            best_oof = oof_log.copy()
            best_test = ((test_lgb + test_xgb + test_cat) / 3).copy()
            best_cv = float(np.mean(cv_maes))

    if best_temp is None or best_oof is None or best_test is None or best_cv is None:
        raise RuntimeError("Failed to select a best temperature for v17")

    if best_stress < float("inf"):
        print(f"\n★ Best temperature: {best_temp}  stress MAE: {best_stress:.4f}")
    else:
        print(f"\n★ Best temperature: {best_temp}  stress MAE: N/A (internal_stress_scenario_ids.csv 없음)")

    # [5/6] 지표 검증
    print("\n[5/6] 지표 검증...")
    oof_df = pd.DataFrame({
        "scenario_id":   tr_df["scenario_id"].values,
        "scenario_step": tr_df["time_idx"].values,
        "y_true_raw":    y_raw,
        "pred_raw":      best_oof,
    })
    oof_df.to_csv(OUTPUT_DIR / "oof_for_validation.csv", index=False)
    metrics = run_validation(OUTPUT_DIR / "oof_for_validation.csv", STRESS_PATH,
                             OUTPUT_DIR / "metric_result.json")
    if metrics:
        print(f"  stress_mae:  {metrics['stress_mae']:.4f}  (v15: 10.2081)")
        print(f"  hybrid_mae:  {metrics['hybrid_mae']:.4f}  (v15: 9.0572)")
        print(f"  q99_bias:    {metrics.get('q99_bias','N/A')}")

    # [6/6] 제출 파일
    print("\n[6/6] Submission...")
    te_df_reset = te_df.reset_index(drop=True)
    id_map = {row["ID"]: idx for idx, row in te_df_reset.iterrows()}
    test_log_ordered = np.array([best_test[id_map[rid]] for rid in sample["ID"]])

    sub_log = sample.copy()
    sub_log["avg_delay_minutes_next_30m"] = test_log_ordered.clip(0)
    sub_log.to_csv(OUTPUT_DIR / "submission_log_only.csv", index=False)

    ALPHA = 0.15
    if V5_RAW_PATH.exists():
        raw_pred = pd.read_csv(V5_RAW_PATH)["avg_delay_minutes_next_30m"].values
        blend = (1 - ALPHA) * test_log_ordered + ALPHA * raw_pred
        sub_final = sample.copy()
        sub_final["avg_delay_minutes_next_30m"] = blend.clip(0)
        print(f"  blend(α={ALPHA}): mean={blend.mean():.4f}  max={blend.max():.4f}  ✅")
    else:
        sub_final = sample.copy()
        sub_final["avg_delay_minutes_next_30m"] = test_log_ordered.clip(0)
        print(f"  log-only: mean={test_log_ordered.mean():.4f}  (v5_raw not found)")
    sub_final.to_csv(OUTPUT_DIR / "submission.csv", index=False)
    assert sub_final["avg_delay_minutes_next_30m"].isna().sum() == 0
    assert len(sub_final) == len(sample)

    elapsed = (time.time() - t0) / 60
    summary = {
        "version": "v17",
        "best_temperature": best_temp,
        "stress_mae": None if best_stress == float("inf") else best_stress,
        "cv_mae": best_cv,
        "n_features": len(feat_cols),
        "alpha": ALPHA,
        "elapsed_min": elapsed,
        "v15_stress_mae": 10.2081,
        "v16_stress_mae": 10.3528,
        "internal_best_stress_mae": 12.258472101290236,
        "internal_best_hybrid_mae": 9.062095712312988,
        "internal_best_overall_mae": 8.719863326028621,
        "full_metrics": metrics,
    }
    with open(OUTPUT_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 70)
    print("V17 완료")
    print("=" * 70)
    print(f"  best temp:    {best_temp}")
    if best_stress < float("inf"):
        print(f"  stress MAE:   {best_stress:.4f}  (v15: 10.2081)")
    else:
        print("  stress MAE:   N/A (internal_stress_scenario_ids.csv 없음)")
    print(f"  elapsed:      {elapsed:.1f} min")
    if best_stress < float("inf"):
        delta = best_stress - 12.258472101290236
        verdict = "✅ 개선 → 제출 후보" if delta < 0 else f"⚠️ 미개선 ({delta:+.4f})"
        print(f"  v15 대비:     {delta:+.4f} → {verdict}")


if __name__ == "__main__":
    main()
