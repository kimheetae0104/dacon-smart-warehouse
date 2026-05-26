"""
Phase 0: Adversarial Feature Importance Analysis
목적: train/test 분포 갭을 만드는 피처 Top 20 식별
v14와 동일한 피처 엔지니어링 사용 후, train=0/test=1 이진 분류 학습.
중요도 높은 피처 = train/test 갭의 주범.
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, json, time
from pathlib import Path
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score
import lightgbm as lgb

BASE = Path(__file__).parent.parent
DATA_DIR = BASE / "open (1)"
OUT_DIR = Path(__file__).parent / "phase0_output"
OUT_DIR.mkdir(exist_ok=True)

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
    """v14 (train_v4_log_tree.py) 와 동일한 피처 엔지니어링"""
    df = df.copy()
    df["__n__"] = df["ID"].str.extract(r"(\d+)", expand=False).fillna("0").astype(int)
    df = df.sort_values(["scenario_id","__n__"]).reset_index(drop=True)
    df = df.merge(layout_df, on="layout_id", how="left")
    df["time_idx"]       = df.groupby("scenario_id").cumcount()
    df["time_frac"]      = df["time_idx"] / 24.0
    df["time_remaining"] = 24 - df["time_idx"]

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

    if "layout_type" in df.columns:
        cats = sorted(layout_df["layout_type"].dropna().astype(str).unique())
        dum  = pd.get_dummies(
            pd.Categorical(df["layout_type"].astype(str), categories=cats),
            prefix="lt", dummy_na=False).astype(np.float32)
        df = pd.concat([df, dum], axis=1)
    return df


def main():
    t0 = time.time()
    print("=" * 70)
    print("Phase 0: Adversarial Feature Importance Analysis")
    print("=" * 70)

    print("\n[1/4] Loading data...")
    train_df  = pd.read_csv(DATA_DIR / "train.csv")
    test_df   = pd.read_csv(DATA_DIR / "test.csv")
    layout_df = pd.read_csv(DATA_DIR / "layout_info.csv")
    print(f"  train: {train_df.shape}, test: {test_df.shape}")

    print("\n[2/4] Feature engineering (v14 동일)...")
    tr_df = make_features(train_df, layout_df)
    te_df = make_features(test_df,  layout_df)

    excl = {"ID","scenario_id","layout_id","avg_delay_minutes_next_30m",
            "layout_type","__n__"}
    feat_cols = [c for c in tr_df.columns
                 if c not in excl and not pd.api.types.is_object_dtype(tr_df[c])]
    for col in feat_cols:
        if col not in te_df.columns: te_df[col] = 0.0

    for col in feat_cols:
        med = tr_df[col].median()
        tr_df[col] = tr_df[col].fillna(med)
        te_df[col] = te_df[col].fillna(med)
    print(f"  features: {len(feat_cols)}")

    print("\n[3/4] Adversarial classification (train=0, test=1)...")
    tr_df["__is_test__"] = 0
    te_df["__is_test__"] = 1
    combined = pd.concat([tr_df, te_df], ignore_index=True)

    X = combined[feat_cols].values.astype(np.float32)
    y = combined["__is_test__"].values.astype(np.int32)
    print(f"  combined: {X.shape}, positive rate: {y.mean():.4f}")

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    importances = np.zeros(len(feat_cols))
    aucs = []
    for fold, (tr_idx, va_idx) in enumerate(kf.split(X)):
        m = lgb.LGBMClassifier(
            n_estimators=500, learning_rate=0.05,
            num_leaves=63, min_child_samples=20,
            subsample=0.8, colsample_bytree=0.8,
            n_jobs=4, verbose=-1, random_state=42,
        )
        m.fit(X[tr_idx], y[tr_idx],
              eval_set=[(X[va_idx], y[va_idx])],
              callbacks=[lgb.early_stopping(30, verbose=False)])
        p = m.predict_proba(X[va_idx])[:, 1]
        auc = roc_auc_score(y[va_idx], p)
        aucs.append(auc)
        importances += m.feature_importances_ / 5
        print(f"  fold {fold+1}: AUC = {auc:.4f}")

    print(f"\n  Mean AUC: {np.mean(aucs):.4f}")

    print("\n[4/4] Saving feature importance...")
    imp_df = pd.DataFrame({
        "feature": feat_cols,
        "importance": importances,
    }).sort_values("importance", ascending=False).reset_index(drop=True)

    imp_df.to_csv(OUT_DIR / "adversarial_importance.csv", index=False)

    print("\n" + "=" * 70)
    print("Top 20 features (train/test 갭을 만드는 주범)")
    print("=" * 70)
    print(imp_df.head(20).to_string(index=False))

    print("\n" + "=" * 70)
    print("Top 20의 train vs test 분포 요약")
    print("=" * 70)
    top20 = imp_df.head(20)["feature"].tolist()
    dist_rows = []
    for col in top20:
        tr_vals = tr_df[col]
        te_vals = te_df[col]
        dist_rows.append({
            "feature": col,
            "importance": imp_df.loc[imp_df["feature"] == col, "importance"].iloc[0],
            "tr_mean": tr_vals.mean(),
            "te_mean": te_vals.mean(),
            "tr_std": tr_vals.std(),
            "te_std": te_vals.std(),
            "mean_diff_std": (te_vals.mean() - tr_vals.mean()) / (tr_vals.std() + 1e-9),
        })
    dist_df = pd.DataFrame(dist_rows)
    dist_df.to_csv(OUT_DIR / "top20_distribution.csv", index=False)
    print(dist_df.to_string(index=False))

    summary = {
        "auc_mean": float(np.mean(aucs)),
        "auc_per_fold": [float(a) for a in aucs],
        "n_features": len(feat_cols),
        "top5_features": imp_df.head(5)["feature"].tolist(),
        "elapsed_min": (time.time() - t0) / 60,
    }
    with open(OUT_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved: {OUT_DIR}/")
    print(f"Elapsed: {summary['elapsed_min']:.1f} min")


if __name__ == "__main__":
    main()
