"""
Layout Holdout Metric (LHM)
===========================
목적: 제출 없이도 LB를 정확히 예측하는 local metric 구축

LB 공식: 0.5 × seen_layout_MAE + 0.5 × unseen_layout_MAE

방법:
  train 250개 layout 중 50개를 holdout (test unseen 50개와 동일 비율)
  나머지 200개 layout으로만 학습
  holdout 50개 layout에서 MAE 계산 = unseen_layout_MAE proxy

LHM = 0.5 × oof_seen_mae + 0.5 × holdout_unseen_mae

검증: V14 LHM vs 실제 LB(10.14018) 비교
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, json, time
from pathlib import Path
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

BASE     = Path("/Users/gimhuitae/공모전/스마트창고공모전DACON")
DATA_DIR = BASE / "open (1)"
np.random.seed(42)


def build_layout_embedding(train_df, layout_df, seen_layout_ids):
    """seen_layout_ids만 사용해 embedding 구축 (unseen layout 시뮬레이션)"""
    layout_target = train_df.groupby("layout_id")["avg_delay_minutes_next_30m"].agg(
        layout_target_mean   = "mean",
        layout_target_std    = lambda x: x.std() if len(x) > 1 else 0,
        layout_target_median = "median",
        layout_target_q90    = lambda x: x.quantile(0.90),
        layout_target_q99    = lambda x: x.quantile(0.99),
        layout_target_max    = "max",
    ).reset_index()

    layout_feat_cols = [c for c in layout_df.columns
                        if c not in {"layout_id","layout_type"}
                        and pd.api.types.is_numeric_dtype(layout_df[c])]
    layout_feats = layout_df[["layout_id"] + layout_feat_cols].fillna(0)

    # seen layout만으로 KNN 학습
    seen_lf = layout_feats[layout_feats["layout_id"].isin(seen_layout_ids)].copy()
    seen_lf = seen_lf.merge(layout_target, on="layout_id", how="left")
    seen_lf = seen_lf.dropna(subset=["layout_target_mean"])

    scaler = StandardScaler()
    X_seen = scaler.fit_transform(seen_lf[layout_feat_cols].values)
    K = min(5, len(seen_lf))
    knn = NearestNeighbors(n_neighbors=K, metric="euclidean")
    knn.fit(X_seen)

    # 모든 layout (seen + holdout) 변환
    X_all = scaler.transform(layout_feats[layout_feat_cols].values)
    dists, idxs = knn.kneighbors(X_all)

    stat_cols = ["layout_target_mean","layout_target_std","layout_target_q90",
                 "layout_target_q99","layout_target_max"]
    stat_vals = seen_lf[stat_cols].values

    rows = []
    for i, lid in enumerate(layout_feats["layout_id"].values):
        w = 1.0 / (dists[i] + 1e-6); w /= w.sum()
        ws = (stat_vals[idxs[i]] * w[:,None]).sum(axis=0)
        is_seen = int(lid in seen_layout_ids)
        row = {"layout_id": lid, "layout_is_seen": is_seen}
        for j, col in enumerate(stat_cols):
            row[f"nn_{col}"] = ws[j]
        rows.append(row)

    embed_df = pd.DataFrame(rows)
    embed_df = embed_df.merge(layout_target, on="layout_id", how="left")
    for col in stat_cols:
        embed_df[col] = embed_df[col].fillna(embed_df[f"nn_{col}"])
    return embed_df


def make_core_features(df, layout_df, embed_df):
    """핵심 피처만 빠르게 생성 (LHM 빠른 계산용)"""
    df = df.copy()
    df["__n__"] = df["ID"].str.extract(r"(\d+)", expand=False).astype(int)
    df = df.sort_values(["scenario_id","__n__"]).reset_index(drop=True)
    df = df.merge(layout_df, on="layout_id", how="left")
    df = df.merge(embed_df,  on="layout_id", how="left")

    df["time_idx"]       = df.groupby("scenario_id").cumcount()
    df["time_frac"]      = df["time_idx"] / 24.0
    df["time_remaining"] = 24 - df["time_idx"]

    grp = df.groupby("scenario_id")

    # pack_saturation
    if "pack_utilization" in df.columns:
        df["pack_saturation"] = (1.0 / (1.0 - df["pack_utilization"].clip(0, 0.999))).clip(0, 200)
        df["sc_mean_pack_sat"] = grp["pack_saturation"].transform("mean")
        df["sc_max_pack_sat"]  = grp["pack_saturation"].transform("max")
        df["sc_high99_count"]  = grp["pack_utilization"].transform(lambda x: (x > 0.99).sum())
        df["sc_high99_count_sq"] = df["sc_high99_count"] ** 2

    # 물리 피처
    if "charger_count" in df.columns:
        df["charger_util"]       = df["robot_charging"] / df["charger_count"].clip(lower=1)
        df["charge_queue_ratio"] = df["charge_queue_length"] / df["charger_count"].clip(lower=1)
    if "robot_total" in df.columns:
        df["robot_util"] = df["robot_active"] / df["robot_total"].clip(lower=1)
    if "pack_station_count" in df.columns:
        df["order_per_station"] = df["order_inflow_15m"] / df["pack_station_count"].clip(lower=1)
        df["pack_overload"]     = (df["order_per_station"] - 15.0).clip(0)
    if "order_inflow_15m" in df.columns and "robot_active" in df.columns:
        eff = df["robot_active"] * (1 - df["congestion_score"].clip(0,100)/100)
        df["eff_cap"]   = eff
        df["queue_est"] = (grp["order_inflow_15m"].cumsum() - grp["eff_cap"].cumsum()).clip(lower=0)
    if "battery_mean" in df.columns:
        df["battery_below_44"] = (44.0 - df["battery_mean"]).clip(lower=0)
    if "pack_utilization" in df.columns:
        df["pack_sat_cummax"] = grp["pack_saturation"].transform(lambda x: x.expanding().max())
        lv = grp["pack_utilization"].shift(1)
        df["pack_util_roll5"] = lv.transform(lambda x: x.rolling(5, min_periods=1).mean())
        df["pack_util_expmean"] = lv.transform(lambda x: x.ewm(alpha=0.3, adjust=False).mean())
        # 신규: pack_saturation__expmean (V23 추가)
        lv_sat = grp["pack_saturation"].shift(1)
        df["pack_sat_expmean"] = lv_sat.transform(lambda x: x.ewm(alpha=0.3, adjust=False).mean())

    # lag/lead
    for col in ["pack_utilization","order_inflow_15m","congestion_score","battery_mean"]:
        if col not in df.columns: continue
        g = grp[col]
        df[f"{col}__lag1"] = g.shift(1).fillna(0)
        df[f"{col}__lead1"] = g.shift(-1).fillna(0)

    # 시나리오 통계
    for col in ["order_per_station","pack_saturation","eff_cap","queue_est",
                "pack_overload","charge_queue_ratio","charger_util"]:
        if col not in df.columns: continue
        df[f"{col}__sc_mean"] = grp[col].transform("mean")
        df[f"{col}__sc_max"]  = grp[col].transform("max")

    # layout_type one-hot
    if "layout_type" in df.columns:
        layout_df_tmp = layout_df.copy()
        cats = sorted(layout_df_tmp["layout_type"].dropna().astype(str).unique())
        dum = pd.get_dummies(pd.Categorical(df["layout_type"].astype(str), categories=cats),
                             prefix="lt", dummy_na=False).astype(np.float32)
        df = pd.concat([df, dum], axis=1)

    num_cols = [c for c in df.select_dtypes(include="number").columns
                if c not in {"avg_delay_minutes_next_30m","__n__"}]
    for c in num_cols:
        if df[c].isna().any():
            df[c] = df[c].fillna(df[c].median())
    return df


def compute_lhm(train_df, layout_df, v9_oof, holdout_layout_ids, seen_layout_ids,
                n_folds=3, verbose=True):
    """
    Layout Holdout Metric 계산
    Returns: (lhm_score, seen_mae, holdout_mae)
    """
    train_df = train_df.copy()
    train_df["__n__"] = train_df["ID"].str.extract(r"(\d+)", expand=False).astype(int)
    train_df = train_df.sort_values(["scenario_id","__n__"]).reset_index(drop=True)

    holdout_mask = train_df["layout_id"].isin(holdout_layout_ids)
    seen_mask    = ~holdout_mask

    train_seen    = train_df[seen_mask].reset_index(drop=True)
    train_holdout = train_df[holdout_mask].reset_index(drop=True)

    v9_seen    = v9_oof[seen_mask.values]
    v9_holdout = v9_oof[holdout_mask.values]

    if verbose:
        print(f"  seen rows: {len(train_seen):,}  holdout rows: {len(train_holdout):,}")

    # Layout embedding은 seen layout만으로
    embed_df = build_layout_embedding(train_df, layout_df, seen_layout_ids)

    # 피처 생성
    tr_feat = make_core_features(train_seen, layout_df, embed_df)
    ho_feat = make_core_features(train_holdout, layout_df, embed_df)

    excl = {"ID","scenario_id","layout_id","avg_delay_minutes_next_30m","layout_type","__n__"}
    feat_cols = [c for c in tr_feat.columns
                 if c not in excl and not pd.api.types.is_object_dtype(tr_feat[c])]
    for col in feat_cols:
        if col not in ho_feat.columns: ho_feat[col] = 0.0

    for col in feat_cols:
        med = tr_feat[col].median()
        tr_feat[col] = tr_feat[col].fillna(med)
        ho_feat[col] = ho_feat[col].fillna(med)

    # V9 OOF 스태킹 피처 추가
    tr_feat["v9_pred"] = v9_seen[:len(tr_feat)] if len(v9_seen) >= len(tr_feat) else np.zeros(len(tr_feat))
    ho_feat["v9_pred"] = v9_holdout[:len(ho_feat)] if len(v9_holdout) >= len(ho_feat) else np.zeros(len(ho_feat))
    if "v9_pred" not in feat_cols:
        feat_cols.append("v9_pred")

    X_tr = tr_feat[feat_cols].values.astype(np.float32)
    y_tr = train_seen["avg_delay_minutes_next_30m"].values.astype(np.float32)
    X_ho = ho_feat[feat_cols].values.astype(np.float32)
    y_ho = train_holdout["avg_delay_minutes_next_30m"].values.astype(np.float32)
    groups_tr = train_seen["scenario_id"].values

    lgb_p = dict(
        objective="regression_l1", metric="mae",
        n_estimators=3000, learning_rate=0.03, num_leaves=127,
        min_child_samples=30, feature_fraction=0.8,
        bagging_fraction=0.8, bagging_freq=1,
        lambda_l1=0.1, lambda_l2=0.1, verbose=-1, n_jobs=4
    )

    gkf = GroupKFold(n_splits=n_folds)
    oof_seen = np.zeros(len(X_tr))
    ho_pred_sum = np.zeros(len(X_ho))

    for fold, (ti, vi) in enumerate(gkf.split(X_tr, y_tr, groups_tr)):
        m = lgb.train(lgb_p,
                      lgb.Dataset(X_tr[ti], np.log1p(y_tr[ti]), feature_name=feat_cols),
                      valid_sets=[lgb.Dataset(X_tr[vi], np.log1p(y_tr[vi]),
                                  reference=lgb.Dataset(X_tr[ti], np.log1p(y_tr[ti])))],
                      callbacks=[lgb.early_stopping(100, verbose=False),
                                 lgb.log_evaluation(9999)])
        oof_seen[vi]  = np.expm1(m.predict(X_tr[vi])).clip(0)
        ho_pred_sum  += np.expm1(m.predict(X_ho)).clip(0)
        if verbose:
            fold_mae = np.abs(oof_seen[vi] - y_tr[vi]).mean()
            print(f"  Fold {fold+1}/{n_folds}: OOF MAE={fold_mae:.4f}")

    ho_pred = ho_pred_sum / n_folds
    seen_mae    = np.abs(oof_seen - y_tr).mean()
    holdout_mae = np.abs(ho_pred  - y_ho).mean()
    lhm = 0.5 * seen_mae + 0.5 * holdout_mae

    return lhm, seen_mae, holdout_mae


def main():
    t0 = time.time()
    print("=" * 60)
    print("  Layout Holdout Metric (LHM) 구축 및 검증")
    print("=" * 60)

    train_df  = pd.read_csv(DATA_DIR / "train.csv")
    layout_df = pd.read_csv(DATA_DIR / "layout_info.csv")
    test_df   = pd.read_csv(DATA_DIR / "test.csv")
    v9_oof    = np.load(BASE / "submission_output_v9_tree/oof_v9.npy")

    train_df["__n__"] = train_df["ID"].str.extract(r"(\d+)", expand=False).astype(int)
    train_df = train_df.sort_values(["scenario_id","__n__"]).reset_index(drop=True)

    all_layouts  = list(train_df["layout_id"].unique())   # 250개
    test_layouts = set(test_df["layout_id"].unique())
    n_holdout    = 50  # test unseen과 동일 비율

    print(f"\n[1] Layout 분할")
    print(f"  전체 train layouts: {len(all_layouts)}개")
    print(f"  holdout 크기: {n_holdout}개 (test unseen 50개와 동일)")

    # 시드별 3회 반복 → 평균 LHM (안정성 확보)
    results = []
    for seed in [42, 123, 999]:
        np.random.seed(seed)
        np.random.shuffle(all_layouts := list(train_df["layout_id"].unique()))
        holdout_ids = set(all_layouts[:n_holdout])
        seen_ids    = set(all_layouts[n_holdout:])

        print(f"\n[Seed {seed}] holdout {n_holdout}개 / seen {len(seen_ids)}개")
        lhm, s_mae, h_mae = compute_lhm(
            train_df, layout_df, v9_oof,
            holdout_layout_ids=holdout_ids,
            seen_layout_ids=seen_ids,
            n_folds=3, verbose=True
        )
        print(f"  seen_mae={s_mae:.4f}  holdout_mae={h_mae:.4f}  LHM={lhm:.4f}")
        results.append({"seed": seed, "lhm": lhm, "seen_mae": s_mae, "holdout_mae": h_mae})

    avg_lhm      = np.mean([r["lhm"] for r in results])
    avg_seen     = np.mean([r["seen_mae"] for r in results])
    avg_holdout  = np.mean([r["holdout_mae"] for r in results])

    print("\n" + "=" * 60)
    print(f"  평균 LHM       : {avg_lhm:.4f}")
    print(f"  평균 seen_mae  : {avg_seen:.4f}")
    print(f"  평균 holdout_mae: {avg_holdout:.4f}")
    print(f"\n  실제 V14 LB    : 10.14018")
    print(f"  LHM vs LB 차이 : {avg_lhm - 10.14018:+.4f}")
    print(f"  LHM/LB 비율    : {avg_lhm / 10.14018:.4f}")
    print("=" * 60)

    result = {
        "avg_lhm": float(avg_lhm),
        "avg_seen_mae": float(avg_seen),
        "avg_holdout_mae": float(avg_holdout),
        "lhm_lb_ratio": float(avg_lhm / 10.14018),
        "per_seed": results,
        "time_min": (time.time()-t0)/60,
        "note": "LHM = 0.5*seen_mae + 0.5*holdout_mae | holdout=50 layouts"
    }
    out_path = BASE / "lhm_baseline.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\n  저장: {out_path}")
    print(f"  소요: {(time.time()-t0)/60:.1f}분")


if __name__ == "__main__":
    main()
