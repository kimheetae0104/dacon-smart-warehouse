"""
V14: 시나리오 기반 메타 보정 모델
====================================
핵심 아이디어:
  sc_avg_y (시나리오 전체 y 평균)가 y와 r=0.7964로 상관관계가 매우 높음
  V9 예측값의 시나리오 통계(sc_mean_pred, sc_max_pred)를 V13 피처에 추가하면
  극단값 예측이 크게 향상될 것으로 예상.

추가 피처:
  1. v9_pred_sc_mean  = 시나리오 내 V9 예측 평균 (r=0.5831 → 극단값 식별)
  2. v9_pred_sc_max   = 시나리오 내 V9 예측 최대 (r=0.5992)
  3. v9_pred_sc_std   = 시나리오 내 V9 예측 표준편차 (변동성)
  4. v9_pred_sc_q90   = 시나리오 내 V9 예측 90분위수
  5. sc_high99_count² = (pack_util>0.99인 스텝 수)² (r=0.2907)
  6. v9_pred / v9_sc_mean = 현재 예측이 시나리오 평균 대비 비율
  7. v12_pred_sc_mean = V12 예측의 시나리오 평균 (MSE 모델이므로 더 넓은 분포)

이론:
  시나리오 통계는 "이 시나리오가 얼마나 극단적인가"를 직접 측정.
  sc_high99_count=21/25 이면 거의 모든 스텝이 포화 → y>200 가능성 높음.
  V9 예측 자체를 피처로 사용하는 것은 2nd-level stacking과 유사.
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, json, time
from pathlib import Path
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
import xgboost as xgb
import catboost as cb

DATA_DIR   = Path("./open (1)")
OUTPUT_DIR = Path("./submission_output_v14_meta")
OUTPUT_DIR.mkdir(exist_ok=True)

# V9 OOF와 test 예측 로드 (이미 존재)
V9_OOF_PATH  = Path("./submission_output_v9_tree/oof_v9.npy")
V9_TEST_PATH = Path("./submission_output_v9_tree/test_v9.npy")
V12_OOF_PATH  = Path("./submission_output_v12_mse/oof_v12.npy")
V12_TEST_PATH = Path("./submission_output_v12_mse/test_v12.npy")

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


def build_layout_embedding(train_df, layout_df):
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
    train_layouts = set(layout_target["layout_id"].unique())
    train_lf = layout_feats[layout_feats["layout_id"].isin(train_layouts)].copy()
    train_lf = train_lf.merge(layout_target, on="layout_id")
    scaler = StandardScaler()
    X_tr_l = scaler.fit_transform(train_lf[layout_feat_cols].values)
    K = min(5, len(train_lf))
    knn = NearestNeighbors(n_neighbors=K, metric="euclidean")
    knn.fit(X_tr_l)
    X_all_l = scaler.transform(layout_feats[layout_feat_cols].values)
    dists, idxs = knn.kneighbors(X_all_l)
    stat_cols = ["layout_target_mean","layout_target_std","layout_target_q90",
                 "layout_target_q99","layout_target_max"]
    stat_vals = train_lf[stat_cols].values
    rows = []
    for i, lid in enumerate(layout_feats["layout_id"].values):
        w = 1.0 / (dists[i] + 1e-6); w /= w.sum()
        ws = (stat_vals[idxs[i]] * w[:,None]).sum(axis=0)
        row = {"layout_id": lid, "layout_is_seen": int(lid in train_layouts)}
        for j, col in enumerate(stat_cols): row[f"nn_{col}"] = ws[j]
        rows.append(row)
    embed_df = pd.DataFrame(rows)
    embed_df = embed_df.merge(layout_target, on="layout_id", how="left")
    for col in stat_cols:
        embed_df[col] = embed_df[col].fillna(embed_df[f"nn_{col}"])
    return embed_df


def _future_sum_fast(arr, sc_series):
    """시나리오 그룹별 미래 합산 (역방향 누적합 활용)"""
    result = np.zeros(len(arr))
    for sc_id, grp_df in sc_series.groupby(sc_series):
        idx = grp_df.index.tolist()
        vals = arr[idx]; n = len(vals)
        if n <= 1:
            continue
        cum = np.cumsum(vals[::-1])[::-1]
        fs = np.zeros(n); fs[:-1] = cum[1:]
        result[idx] = fs
    return result


def make_features(df, layout_df, embed_df, pred_arr=None, pred12_arr=None, is_train=True):
    """
    pred_arr: 이 데이터의 V9 예측값 (OOF for train, test_pred for test)
    pred12_arr: 이 데이터의 V12 예측값
    """
    df = df.copy()
    df["__n__"] = df["ID"].str.extract(r"(\d+)", expand=False).fillna("0").astype(int)
    df = df.sort_values(["scenario_id","__n__"]).reset_index(drop=True)
    df = df.merge(layout_df, on="layout_id", how="left")
    df = df.merge(embed_df,  on="layout_id", how="left")

    df["time_idx"]       = df.groupby("scenario_id").cumcount()
    df["time_frac"]      = df["time_idx"] / 24.0
    df["time_remaining"] = 24 - df["time_idx"]

    num_cols = [c for c in df.select_dtypes(include="number").columns
                if c not in {"avg_delay_minutes_next_30m","__n__"}]
    for c in num_cols:
        if df[c].isna().any(): df[c] = df[c].fillna(df[c].median())

    grp = df.groupby("scenario_id")

    # ── 시계열 피처 ────────────────────────────────────────────────
    for col in SEQ_COLS:
        if col not in df.columns: continue
        g = grp[col]; lag1 = g.shift(1).fillna(0); lag2 = g.shift(2).fillna(0)
        df[f"{col}__lag1"]  = lag1
        df[f"{col}__lag2"]  = lag2
        df[f"{col}__diff1"] = df[col] - lag1
        df[f"{col}__lead1"] = g.shift(-1).fillna(0)
        df[f"{col}__lead2"] = g.shift(-2).fillna(0)

    for col in ["order_inflow_15m","robot_active","congestion_score",
                "charge_queue_length","fault_count_15m","pack_utilization",
                "robot_charging","battery_mean"]:
        if col not in df.columns: continue
        lv = grp[col].shift(1)
        df[f"{col}__roll3"]    = lv.transform(lambda x: x.rolling(3, min_periods=1).mean())
        df[f"{col}__rollmax3"] = lv.transform(lambda x: x.rolling(3, min_periods=1).max())
        df[f"{col}__rollstd3"] = lv.transform(lambda x: x.rolling(3, min_periods=1).std().fillna(0))
        df[f"{col}__roll5"]    = lv.transform(lambda x: x.rolling(5, min_periods=1).mean())
        df[f"{col}__rollmax5"] = lv.transform(lambda x: x.rolling(5, min_periods=1).max())

    for col in EXP_COLS:
        if col not in df.columns: continue
        df[f"{col}__expmean"] = (grp[col].shift(1).fillna(0)
                                 .transform(lambda x: x.ewm(alpha=0.3, adjust=False).mean()))
        df[f"{col}__delta_expmean"] = df[col] - df[f"{col}__expmean"]

    if "order_inflow_15m" in df.columns:
        g_order = grp["order_inflow_15m"]
        df["order_inflow__cummax"]  = g_order.shift(1).transform(lambda x: x.expanding().max())
        df["order_inflow__cumsum"]  = g_order.cumsum()
        df["order_inflow__spike"]   = (df["order_inflow_15m"] -
            g_order.shift(1).transform(lambda x: x.rolling(5, min_periods=1).mean())).clip(lower=0)

    # ── 물리 피처 ─────────────────────────────────────────────────
    if "charger_count" in df.columns:
        df["charger_util"]       = df["robot_charging"] / df["charger_count"].clip(lower=1)
        df["charge_queue_ratio"] = df["charge_queue_length"] / df["charger_count"].clip(lower=1)
        df["charger_excess"]     = (df["charge_queue_length"] - df["charger_count"]).clip(lower=0)

    if "robot_total" in df.columns:
        df["robot_util"]       = df["robot_active"] / df["robot_total"].clip(lower=1)
        df["robot_idle_ratio"] = df["robot_idle"] / df["robot_total"].clip(lower=1)
        df["area_per_robot"]   = df["floor_area_sqm"] / df["robot_total"].clip(lower=1)

    if "pack_station_count" in df.columns:
        df["order_per_station"]    = df["order_inflow_15m"] / df["pack_station_count"].clip(lower=1)
        df["order_per_station_sq"] = df["order_per_station"] ** 2
        df["pack_overload"]        = (df["order_per_station"] - 15.0).clip(0)
        df["pack_severe"]          = (df["order_per_station"] - 40.0).clip(0)
        df["pack_critical"]        = (df["order_per_station"] - 70.0).clip(0)

    # V9: 대기행렬 포화 지수
    if "pack_utilization" in df.columns:
        df["pack_saturation"]         = (1.0 / (1.0 - df["pack_utilization"].clip(0, 0.999))).clip(0, 200)
        df["pack_saturation_cumsum"]  = grp["pack_saturation"].cumsum()
        df["pack_saturation_cummax"]  = grp["pack_saturation"].transform(lambda x: x.expanding().max())
        df["pack_near_full"]          = (df["pack_utilization"] > 0.85).astype(float)
        df["pack_near_full_cumsum"]   = grp["pack_near_full"].cumsum()
        if "order_per_station" in df.columns:
            df["pack_sat_x_order"]    = df["pack_saturation"] * df["order_per_station"]

    # ── V10: Forward-Looking Pack Saturation ──────────────────────
    if "pack_utilization" in df.columns:
        for lead in [3, 4, 5]:
            df[f"pack_utilization__lead{lead}"] = grp["pack_utilization"].shift(-lead).fillna(
                df["pack_utilization"].median())

        for lead in [1, 2, 3, 4, 5]:
            util_col = f"pack_utilization__lead{lead}"
            if util_col in df.columns:
                df[f"pack_sat_lead{lead}"] = (
                    1.0 / (1.0 - df[util_col].clip(0, 0.999))
                ).clip(0, 200)

        lead_sat_cols3 = ["pack_saturation"] + [f"pack_sat_lead{k}" for k in [1,2,3] if f"pack_sat_lead{k}" in df.columns]
        lead_sat_cols5 = ["pack_saturation"] + [f"pack_sat_lead{k}" for k in [1,2,3,4,5] if f"pack_sat_lead{k}" in df.columns]
        df["pack_sat_max_next3"] = df[lead_sat_cols3].max(axis=1)
        df["pack_sat_max_next5"] = df[lead_sat_cols5].max(axis=1)

        if "pack_sat_lead1" in df.columns:
            df["pack_sat_velocity"] = df["pack_sat_lead1"] - df["pack_saturation"]
        if "pack_sat_lead2" in df.columns:
            df["pack_sat_accel"] = (df["pack_sat_lead1"] - 2*df["pack_saturation"] +
                                    df.get("pack_utilization__lag1", df["pack_utilization"]).pipe(
                                        lambda x: (1.0/(1.0-x.clip(0,0.999))).clip(0,200)))

        df["pack_sat_trend_ratio"] = (df["pack_sat_max_next3"] /
                                      (df["pack_saturation"] + 1.0)).clip(0, 10)
        df["pack_sat_high_next3"] = sum(
            (df.get(f"pack_sat_lead{k}", df["pack_saturation"]) > 50).astype(float)
            for k in [1, 2, 3]
        )
        df["pack_sat_extreme_next3"] = sum(
            (df.get(f"pack_sat_lead{k}", df["pack_saturation"]) > 100).astype(float)
            for k in [1, 2, 3]
        )

    # ── V13 신규: 총 미래 포화 노출량 ─────────────────────────────
    if "pack_saturation" in df.columns:
        print("  Computing future saturation features...")
        pack_sat_arr = df["pack_saturation"].values
        sc_series    = df["scenario_id"]

        df["pack_sat_future_sum"]  = _future_sum_fast(pack_sat_arr, sc_series)
        
        # pack_util > threshold future count (벡터화)
        pu_arr = df["pack_utilization"].values
        for thresh, tname in [(0.90, "90"), (0.95, "95"), (0.99, "99")]:
            high_arr = (pu_arr > thresh).astype(np.float32)
            df[f"pack_util_future_high_{tname}"] = _future_sum_fast(high_arr, sc_series)

        # max consecutive streak (O(n*T) - slow but important)
        def _future_max_streak(x, thresh=0.90):
            vals = (x.values > thresh).astype(int)
            n = len(vals)
            result = np.zeros(n)
            for i in range(n):
                max_run = curr_run = 0
                for v in vals[i+1:]:
                    if v: curr_run += 1; max_run = max(max_run, curr_run)
                    else: curr_run = 0
                result[i] = max_run
            return pd.Series(result, index=x.index)
        df["pack_util_future_streak"] = grp["pack_utilization"].transform(_future_max_streak)

    # ── V13: 확장 leads (6-12스텝) ────────────────────────────────
    if "pack_utilization" in df.columns:
        med_pu = df["pack_utilization"].median()
        for lead in range(6, 13):
            df[f"pack_utilization__lead{lead}"] = grp["pack_utilization"].shift(-lead).fillna(med_pu)
            df[f"pack_sat_lead{lead}"] = (
                1.0 / (1.0 - df[f"pack_utilization__lead{lead}"].clip(0, 0.999))
            ).clip(0, 200)
        all_lead_sat = ["pack_saturation"] + [f"pack_sat_lead{k}" for k in range(1, 13)
                                               if f"pack_sat_lead{k}" in df.columns]
        df["pack_sat_max_next12"]  = df[all_lead_sat].max(axis=1)
        df["pack_sat_mean_next12"] = df[all_lead_sat].mean(axis=1)
        df["pack_sat_high_count12"] = sum(
            (df[c] > 50).astype(float) for c in all_lead_sat if c != "pack_saturation"
        )
        df["pack_sat_extreme_count12"] = sum(
            (df[c] > 100).astype(float) for c in all_lead_sat if c != "pack_saturation"
        )

    # ── V13: 미래 주문량 총합 ─────────────────────────────────────
    if "order_inflow_15m" in df.columns:
        med_oi = df["order_inflow_15m"].median()
        for lead in range(4, 13):
            df[f"order_inflow__lead{lead}"] = grp["order_inflow_15m"].shift(-lead).fillna(med_oi)
        df["order_future_sum"] = _future_sum_fast(df["order_inflow_15m"].values, df["scenario_id"])
        if "pack_sat_future_sum" in df.columns:
            df["danger_future_composite"] = (
                df["pack_sat_future_sum"] * df["order_future_sum"] / 10000.0
            )
            df["danger_future_log"] = np.log1p(df["danger_future_composite"])
        for lead in range(6, 13):
            if (f"pack_sat_lead{lead}" in df.columns and
                    f"order_inflow__lead{lead}" in df.columns):
                df[f"danger_lead{lead}"] = (
                    df[f"pack_sat_lead{lead}"] * df[f"order_inflow__lead{lead}"] / 10.0
                )

    if "order_inflow_15m" in df.columns:
        lead_order_cols = [f"order_inflow__lead{k}" for k in [1,2,3]
                           if f"order_inflow__lead{k}" in df.columns]
        if lead_order_cols:
            df["order_next3_sum"] = df[lead_order_cols].sum(axis=1)
            df["order_next3_max"] = df[lead_order_cols].max(axis=1)

    if "pack_station_count" in df.columns:
        for lead in [1, 2, 3]:
            order_col = f"order_inflow__lead{lead}"
            if order_col in df.columns:
                df[f"ops_lead{lead}"] = df[order_col] / df["pack_station_count"].clip(lower=1)
                df[f"pack_overload_lead{lead}"] = (df[f"ops_lead{lead}"] - 15.0).clip(0)
        if all(c in df.columns for c in ["pack_sat_max_next3", "ops_lead1"]):
            df["danger_score_next3"] = df["pack_sat_max_next3"] * df["ops_lead1"]

    # ── V10: 시나리오 궤적 피처 ───────────────────────────────────
    if "pack_saturation" in df.columns:
        df["pack_sat_rank_in_sc"] = grp["pack_saturation"].rank(pct=True)

        def steps_to_peak(x):
            peak_pos = x.values.argmax()
            positions = np.arange(len(x))
            return pd.Series(positions - peak_pos, index=x.index)

        df["pack_sat_steps_to_peak"] = grp["pack_saturation"].transform(steps_to_peak)
        df["pack_sat_post_peak"] = (df["pack_sat_steps_to_peak"] > 0).astype(float)

        df["pack_sat_first_half_mean"] = grp["pack_saturation"].transform(
            lambda x: pd.Series(np.full(len(x), x.iloc[:13].mean() if len(x) >= 13 else x.mean()), index=x.index))
        df["pack_sat_second_half_mean"] = grp["pack_saturation"].transform(
            lambda x: pd.Series(np.full(len(x), x.iloc[12:].mean() if len(x) >= 13 else x.mean()), index=x.index))
        df["pack_sat_trend_half"] = (df["pack_sat_second_half_mean"] /
                                     (df["pack_sat_first_half_mean"] + 1.0))

    # ── V14 핵심 신규: 시나리오 전체 통계 피처 ─────────────────────
    print("  Computing V14 scenario statistics...")
    
    # pack_util > 0.99인 스텝 수 (시나리오 전체)
    if "pack_utilization" in df.columns:
        pu_arr = df["pack_utilization"].values
        df["pu_high99_indicator"] = (pu_arr > 0.99).astype(float)
        df["sc_high99_count"]     = grp["pu_high99_indicator"].transform("sum")
        df["sc_high99_count_sq"]  = df["sc_high99_count"] ** 2  # r=0.291!
        df["sc_high95_count"]     = grp["pack_utilization"].transform(lambda x: (x > 0.95).sum())
        df["sc_high90_count"]     = grp["pack_utilization"].transform(lambda x: (x > 0.90).sum())
        
        df["sc_mean_pack_sat"]    = grp["pack_saturation"].transform("mean")
        df["sc_max_pack_sat"]     = grp["pack_saturation"].transform("max")
        df["sc_sum_pack_sat"]     = grp["pack_saturation"].transform("sum")
        df["sc_sum_pack_sat_log"] = np.log1p(df["sc_sum_pack_sat"])
        
        # 시나리오 내 연속 고포화 최대 스트릭 (전체 포함)
        def sc_max_streak_99(x):
            vals = (x.values > 0.99).astype(int)
            max_run = curr_run = 0
            for v in vals:
                if v: curr_run += 1; max_run = max(max_run, curr_run)
                else: curr_run = 0
            return pd.Series(np.full(len(vals), max_run), index=x.index)
        df["sc_max_streak_99"] = grp["pack_utilization"].transform(sc_max_streak_99)
        def sc_max_streak_95(x):
            vals = (x.values > 0.95).astype(int)
            max_run = curr_run = 0
            for v in vals:
                if v: curr_run += 1; max_run = max(max_run, curr_run)
                else: curr_run = 0
            return pd.Series(np.full(len(vals), max_run), index=x.index)
        df["sc_max_streak_95"] = grp["pack_utilization"].transform(sc_max_streak_95)
        
    # ── V14: V9 예측 기반 시나리오 통계 ─────────────────────────
    if pred_arr is not None:
        df["v9_pred"] = pred_arr
        df["v9_pred_sc_mean"] = df.groupby("scenario_id")["v9_pred"].transform("mean")
        df["v9_pred_sc_max"]  = df.groupby("scenario_id")["v9_pred"].transform("max")
        df["v9_pred_sc_std"]  = df.groupby("scenario_id")["v9_pred"].transform("std").fillna(0)
        df["v9_pred_sc_q90"]  = df.groupby("scenario_id")["v9_pred"].transform(
            lambda x: x.quantile(0.9))
        # 현재 예측 vs 시나리오 평균 비율
        df["v9_pred_vs_sc_mean"] = df["v9_pred"] / (df["v9_pred_sc_mean"] + 1.0)
        df["v9_pred_log"]     = np.log1p(df["v9_pred"])
        df["v9_pred_sc_mean_log"] = np.log1p(df["v9_pred_sc_mean"])
        df["v9_pred_sc_max_log"]  = np.log1p(df["v9_pred_sc_max"])
        # 극단성 지수: sc_mean × sc_high99_count
        if "sc_high99_count" in df.columns:
            df["v9_x_sc_high99"] = df["v9_pred_sc_max"] * df["sc_high99_count"] / 25.0

    if pred12_arr is not None:
        df["v12_pred"] = pred12_arr
        df["v12_pred_sc_mean"] = df.groupby("scenario_id")["v12_pred"].transform("mean")
        df["v12_pred_sc_max"]  = df.groupby("scenario_id")["v12_pred"].transform("max")
        df["v12_pred_log"]     = np.log1p(df["v12_pred"])

    # ── 기존 물리 피처들 ──────────────────────────────────────────
    if "order_inflow_15m" in df.columns and "robot_active" in df.columns:
        eff = df["robot_active"] * (1 - df["congestion_score"].clip(0,100)/100)
        df["eff_cap"]   = eff
        df["cum_cap"]   = grp["eff_cap"].cumsum()
        df["cum_in"]    = grp["order_inflow_15m"].cumsum()
        df["queue_est"] = (df["cum_in"] - df["cum_cap"]).clip(lower=0)
        df["load_rt"]   = df["order_inflow_15m"] / eff.clip(lower=0.1)
        if "robot_total" in df.columns:
            df["capacity_stress"] = df["order_inflow_15m"] / eff.clip(lower=0.1)
            df["queue_per_robot"] = df["queue_est"] / df["robot_total"].clip(lower=1)

    if "battery_mean" in df.columns:
        df["battery_below_44"] = (44.0 - df["battery_mean"]).clip(lower=0)
        if "charger_count" in df.columns:
            df["robot_crisis"]   = df["battery_below_44"] * df["charge_queue_ratio"].fillna(0)
            df["crisis_x_order"] = df["robot_crisis"] * df["order_inflow_15m"]

    if "fault_count_15m" in df.columns and "order_inflow_15m" in df.columns:
        df["fault_order_interact"] = df["fault_count_15m"] * df["order_inflow_15m"]

    if all(c in df.columns for c in ["charger_util","congestion_score"]):
        df["charger_x_congestion"] = df["charger_util"] * df["congestion_score"] / 100
    if all(c in df.columns for c in ["robot_util","order_per_station"]):
        df["util_x_order"] = df["robot_util"] * df["order_per_station"]
    if all(c in df.columns for c in ["fault_count_15m","robot_active"]):
        df["fault_per_robot"] = df["fault_count_15m"] / df["robot_active"].clip(lower=1)
    if all(c in df.columns for c in ["charge_queue_ratio","battery_below_44"]):
        df["charge_battery_stress"] = df["charge_queue_ratio"] * df["battery_below_44"]
    if all(c in df.columns for c in ["queue_est","pack_station_count"]):
        df["queue_per_station"] = df["queue_est"] / df["pack_station_count"].clip(lower=1)
    if "load_rt" in df.columns:
        df["load_rt__sc_cummax"] = grp["load_rt"].transform(lambda x: x.expanding().max())

    if "battery_mean" in df.columns:
        df["battery_velocity"]  = grp["battery_mean"].diff().fillna(0)
        df["battery_vel_roll3"] = grp["battery_mean"].shift(1).transform(
            lambda x: x.diff().rolling(3, min_periods=1).mean()).fillna(0)
        df["battery_accel"] = grp["battery_mean"].diff().diff().fillna(0)

    if "charge_queue_ratio" in df.columns:
        df["charge_saturation"] = df["charge_queue_ratio"] ** 2
        df["charge_overflow"]   = (df["charge_queue_ratio"] - 1.0).clip(lower=0) ** 2

    if "queue_est" in df.columns:
        df["queue_velocity"] = grp["queue_est"].diff().fillna(0)
        df["queue_accel"]    = grp["queue_est"].diff().diff().fillna(0)

    if all(c in df.columns for c in ["charge_overflow","order_inflow__spike"]):
        df["cascade_risk"] = df["charge_overflow"] * df["order_inflow__spike"]

    if all(c in df.columns for c in ["battery_velocity","charge_queue_length"]):
        df["battery_charge_trap"] = ((-df["battery_velocity"]).clip(lower=0) *
                                     df["charge_queue_length"])

    if "fault_count_15m" in df.columns:
        df["fault_cumsum"] = grp["fault_count_15m"].cumsum()
    if "robot_charging" in df.columns:
        df["charging_cumsum"] = grp["robot_charging"].cumsum()
    if "congestion_score" in df.columns:
        df["congestion_cummax"] = grp["congestion_score"].transform(
            lambda x: x.expanding().max())
        df["congestion_trend"]  = df["congestion_score"] - grp["congestion_score"].shift(3).fillna(0)

    # ── 시나리오 단위 통계 ────────────────────────────────────────
    sc_stat_cols = [
        "order_inflow_15m","congestion_score","fault_count_15m",
        "charger_util","charge_queue_ratio","robot_util",
        "capacity_stress","load_rt","fault_per_robot",
        "battery_velocity","queue_velocity",
        "order_per_station","order_per_station_sq",
        "pack_overload","pack_severe","pack_critical",
        "pack_saturation","pack_sat_x_order",
        "pack_sat_max_next3","pack_sat_max_next5",
        "pack_sat_velocity","pack_sat_trend_ratio",
        "pack_sat_high_next3","pack_sat_extreme_next3",
        "order_next3_sum","order_next3_max","danger_score_next3",
        "pack_sat_future_sum","pack_sat_future_mean",
        "pack_util_future_high_90","pack_util_future_high_95","pack_util_future_high_99",
        "pack_util_future_streak",
        "pack_sat_max_next12","pack_sat_mean_next12",
        "pack_sat_high_count12","pack_sat_extreme_count12",
        "order_future_sum","danger_future_composite","danger_future_log",
    ]
    for col in sc_stat_cols:
        if col not in df.columns: continue
        df[f"{col}__sc_mean"] = grp[col].transform("mean")
        df[f"{col}__sc_max"]  = grp[col].transform("max")
        df[f"{col}__sc_std"]  = grp[col].transform("std").fillna(0)
        df[f"{col}__sc_min"]  = grp[col].transform("min")
        df[f"{col}__sc_q90"]  = grp[col].transform(lambda x: x.quantile(0.9))
        df[f"{col}__sc_q99"]  = grp[col].transform(lambda x: x.quantile(0.99))

    if "layout_type" in df.columns:
        cats = sorted(layout_df["layout_type"].dropna().astype(str).unique())
        dum  = pd.get_dummies(pd.Categorical(df["layout_type"].astype(str), categories=cats),
                              prefix="lt", dummy_na=False).astype(np.float32)
        df = pd.concat([df, dum], axis=1)
    return df


def main():
    t0 = time.time()
    print("Loading data (V14 Meta)...")
    train_df  = pd.read_csv(DATA_DIR / "train.csv")
    test_df   = pd.read_csv(DATA_DIR / "test.csv")
    layout_df = pd.read_csv(DATA_DIR / "layout_info.csv")
    sample    = pd.read_csv(DATA_DIR / "sample_submission.csv")

    # V9 예측 로드
    print("Loading base model predictions...")
    v9_oof  = np.load(V9_OOF_PATH)
    v9_test = np.load(V9_TEST_PATH)
    v12_oof  = np.load(V12_OOF_PATH) if V12_OOF_PATH.exists() else None
    v12_test = np.load(V12_TEST_PATH) if V12_TEST_PATH.exists() else None

    # sort 맞추기 위해 train/test 정렬
    train_df["__n__"] = train_df["ID"].str.extract(r"(\d+)", expand=False).astype(int)
    train_df = train_df.sort_values(["scenario_id","__n__"]).reset_index(drop=True)
    test_df["__n__"] = test_df["ID"].str.extract(r"(\d+)", expand=False).astype(int)
    test_df = test_df.sort_values(["scenario_id","__n__"]).reset_index(drop=True)

    print("Building layout embedding...")
    embed_df = build_layout_embedding(train_df, layout_df)

    print("Building V14 features (train)...")
    tr_df = make_features(train_df, layout_df, embed_df,
                          pred_arr=v9_oof, pred12_arr=v12_oof, is_train=True)
    print("Building V14 features (test)...")
    te_df = make_features(test_df, layout_df, embed_df,
                          pred_arr=v9_test, pred12_arr=v12_test, is_train=False)

    excl = {"ID","scenario_id","layout_id","avg_delay_minutes_next_30m","layout_type","__n__",
            "v9_pred","v12_pred","pu_high99_indicator"}
    feat_cols = [c for c in tr_df.columns
                 if c not in excl and not pd.api.types.is_object_dtype(tr_df[c])]
    for col in feat_cols:
        if col not in te_df.columns: te_df[col] = 0.0
    for col in feat_cols:
        tr_df[col] = tr_df[col].fillna(tr_df[col].median())
        te_df[col] = te_df[col].fillna(tr_df[col].median())

    X     = tr_df[feat_cols].values.astype(np.float32)
    y_raw = tr_df["avg_delay_minutes_next_30m"].values.astype(np.float32)
    y_log = np.log1p(y_raw)
    X_te  = te_df[feat_cols].values.astype(np.float32)
    groups = tr_df["scenario_id"].values

    print(f"Features: {len(feat_cols)} (V13: 631+, V14 new: sc_stats+v9_pred)")
    print(f"Train: {X.shape}  Test: {X_te.shape}")

    # V14 핵심 피처 상관관계 출력
    v14_new = ["sc_high99_count","sc_high99_count_sq","sc_mean_pack_sat","sc_max_pack_sat",
               "sc_sum_pack_sat_log","sc_max_streak_99",
               "v9_pred_sc_mean","v9_pred_sc_max","v9_x_sc_high99"]
    print("\n=== V14 핵심 피처 상관관계 ===")
    for col in v14_new:
        if col in tr_df.columns:
            corr = np.corrcoef(tr_df[col].fillna(0), y_raw)[0,1]
            print(f"  {col:35s}: r={corr:.4f}")

    N_FOLDS = 5
    gkf     = GroupKFold(n_splits=N_FOLDS)

    lgb_p = dict(
        objective="regression_l1", metric="mae",
        n_estimators=5000, learning_rate=0.02, num_leaves=255,
        min_child_samples=20, feature_fraction=0.8,
        bagging_fraction=0.8, bagging_freq=1,
        lambda_l1=0.1, lambda_l2=0.1, verbose=-1, n_jobs=4
    )
    xgb_p = dict(
        objective="reg:absoluteerror", n_estimators=5000,
        learning_rate=0.02, max_depth=7, subsample=0.8,
        colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=0.1,
        tree_method="hist", n_jobs=4, verbosity=0
    )
    cat_p = dict(
        loss_function="MAE", eval_metric="MAE",
        iterations=5000, learning_rate=0.02, depth=8, l2_leaf_reg=3,
        early_stopping_rounds=200, verbose=0, thread_count=4
    )

    oof_lgb_r = np.zeros(len(X)); oof_lgb_l = np.zeros(len(X))
    oof_xgb_r = np.zeros(len(X)); oof_xgb_l = np.zeros(len(X))
    oof_cat   = np.zeros(len(X))

    test_lgb_r = np.zeros(len(X_te)); test_lgb_l = np.zeros(len(X_te))
    test_xgb_r = np.zeros(len(X_te)); test_xgb_l = np.zeros(len(X_te))
    test_cat   = np.zeros(len(X_te))

    fold_maes = []

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X, y_raw, groups)):
        print(f"\n=== Fold {fold+1}/{N_FOLDS} ===")
        Xtr, Xva = X[tr_idx], X[va_idx]
        ytr_r, yva_r = y_raw[tr_idx], y_raw[va_idx]
        ytr_l = y_log[tr_idx]; yva_l = np.log1p(yva_r)

        m = lgb.train(lgb_p,
                      lgb.Dataset(Xtr, ytr_r, feature_name=feat_cols),
                      valid_sets=[lgb.Dataset(Xva, yva_r, reference=lgb.Dataset(Xtr, ytr_r))],
                      callbacks=[lgb.early_stopping(200, verbose=False), lgb.log_evaluation(1000)])
        oof_lgb_r[va_idx]  = m.predict(Xva).clip(0)
        test_lgb_r        += m.predict(X_te).clip(0) / N_FOLDS

        m = lgb.train(lgb_p,
                      lgb.Dataset(Xtr, ytr_l, feature_name=feat_cols),
                      valid_sets=[lgb.Dataset(Xva, yva_l, reference=lgb.Dataset(Xtr, ytr_l))],
                      callbacks=[lgb.early_stopping(200, verbose=False), lgb.log_evaluation(1000)])
        oof_lgb_l[va_idx]  = np.expm1(m.predict(Xva)).clip(0)
        test_lgb_l        += np.expm1(m.predict(X_te).clip(0)) / N_FOLDS

        mx = xgb.XGBRegressor(**xgb_p, early_stopping_rounds=200)
        mx.fit(Xtr, ytr_r, eval_set=[(Xva, yva_r)], verbose=False)
        oof_xgb_r[va_idx]  = mx.predict(Xva).clip(0)
        test_xgb_r        += mx.predict(X_te).clip(0) / N_FOLDS

        mx_l = xgb.XGBRegressor(**xgb_p, early_stopping_rounds=200)
        mx_l.fit(Xtr, ytr_l, eval_set=[(Xva, yva_l)], verbose=False)
        oof_xgb_l[va_idx]  = np.expm1(mx_l.predict(Xva)).clip(0)
        test_xgb_l        += np.expm1(mx_l.predict(X_te).clip(0)) / N_FOLDS

        mc = cb.CatBoostRegressor(**cat_p)
        mc.fit(Xtr, ytr_r, eval_set=(Xva, yva_r))
        oof_cat[va_idx]  = mc.predict(Xva).clip(0)
        test_cat        += mc.predict(X_te).clip(0) / N_FOLDS

        log_3 = (oof_lgb_l[va_idx] + oof_xgb_l[va_idx]) / 2
        raw_3 = (oof_lgb_r[va_idx] + oof_xgb_r[va_idx] + oof_cat[va_idx]) / 3
        blend = 0.82 * log_3 + 0.18 * raw_3
        mae = np.mean(np.abs(blend - yva_r))
        print(f"  LGB_r={np.abs(oof_lgb_r[va_idx]-yva_r).mean():.4f} "
              f"LGB_l={np.abs(oof_lgb_l[va_idx]-yva_r).mean():.4f} "
              f"XGB_r={np.abs(oof_xgb_r[va_idx]-yva_r).mean():.4f} "
              f"XGB_l={np.abs(oof_xgb_l[va_idx]-yva_r).mean():.4f} "
              f"CAT={np.abs(oof_cat[va_idx]-yva_r).mean():.4f} blend={mae:.4f}")
        bins = [0, 5, 15, 30, 60, 100, 200, 800]
        for i in range(len(bins)-1):
            mask = (yva_r >= bins[i]) & (yva_r < bins[i+1])
            if mask.sum() == 0: continue
            p = blend[mask]; t = yva_r[mask]
            print(f"    [{bins[i]:3d}-{bins[i+1]:3d}] N={mask.sum():5d} "
                  f"bias={((p-t).mean()):+.1f} MAE={np.abs(p-t).mean():.2f} "
                  f"max_pred={p.max():.1f}")
        fold_maes.append(mae)

    print("\n=== OOF Blend Weight 최적화 ===")
    best_cv, best_lw = 1e9, 0.82
    for lw in np.arange(0.70, 0.96, 0.01):
        log_3 = (oof_lgb_l + oof_xgb_l) / 2
        raw_3 = (oof_lgb_r + oof_xgb_r + oof_cat) / 3
        blend = lw * log_3 + (1-lw) * raw_3
        cv = np.mean(np.abs(blend - y_raw))
        if cv < best_cv:
            best_cv, best_lw = cv, lw
    print(f"Optimal log weight: {best_lw:.2f} → CV={best_cv:.4f}")

    log_3 = (oof_lgb_l + oof_xgb_l) / 2
    raw_3 = (oof_lgb_r + oof_xgb_r + oof_cat) / 3
    oof_v14 = best_lw * log_3 + (1-best_lw) * raw_3

    test_log_3 = (test_lgb_l + test_xgb_l) / 2
    test_raw_3 = (test_lgb_r + test_xgb_r + test_cat) / 3
    test_v14   = best_lw * test_log_3 + (1-best_lw) * test_raw_3

    np.save(OUTPUT_DIR / "oof_v14.npy",  oof_v14)
    np.save(OUTPUT_DIR / "test_v14.npy", test_v14)

    cv_v14 = np.mean(np.abs(oof_v14 - y_raw))
    print(f"\n=== V14 Meta CV: {cv_v14:.4f} ===")
    print(f"V14 max_pred: {oof_v14.max():.1f}")

    bins = [0, 5, 15, 30, 60, 100, 200, 800]
    print("\n=== V14 극단값 분석 ===")
    for i in range(len(bins)-1):
        mask = (y_raw >= bins[i]) & (y_raw < bins[i+1])
        if mask.sum() == 0: continue
        p = oof_v14[mask]; t = y_raw[mask]
        print(f"  [{bins[i]:4d}-{bins[i+1]:4d}]: N={mask.sum():6d} "
              f"bias={((p-t).mean()):+.1f} MAE={np.abs(p-t).mean():.2f} max_pred={p.max():.1f}")

    sample_ids = test_df["ID"].values
    test_submission = pd.DataFrame({"ID": sample_ids,
                                    "avg_delay_minutes_next_30m": test_v14})
    submission_path = OUTPUT_DIR / f"submission_v14_cv{cv_v14:.4f}.csv"
    test_submission.to_csv(submission_path, index=False)
    print(f"\nSaved: {submission_path}")
    print(f"Total time: {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
