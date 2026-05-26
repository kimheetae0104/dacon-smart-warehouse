"""
V15 Tree: V13 + 극단값 예측 집중 개선
=======================================
핵심 가설 (분석 결과):
  pack_util=1.0 샘플에서 y>200 vs y<=200 구분 요인:
  1. 배터리 수준: battery_mean이 낮을수록 y>200 확률 증가 (r=-0.15)
  2. 운영 원활도: congestion, fault, reassign이 낮을수록 모든 주문이
     패킹으로 몰려 극단 지연 발생 (smooth ops paradox)
  3. cold_chain, urgent_order, robot_charging 등 복합 인자

V15 신규 특성:
1. smooth_pack_extreme = pack_saturation / (congestion_score + 1)
   : 원활한 운영 + 높은 포화 → 극단 지연의 핵심
2. battery_pack_stress = (1 - battery_mean/100) × pack_saturation
   : 배터리 고갈 + 높은 포화 → 극단 지연
3. cold_pack_extreme = cold_chain_ratio × pack_saturation
4. urgent_pack_extreme = urgent_order_ratio × pack_saturation
5. robot_charging_pack = robot_charging / pack_station_count × pack_saturation

변경 사항:
- layout_target_* 직접 통계 제거 (unseen layout 일반화 개선)
- nn_layout_target_* (KNN 추정치)만 사용
- 극단값 sample weight 강화: y>200=50×, y>100=20×, y>60=8×
- MSE 손실 모델 추가 (log-scale MSE)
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
OUTPUT_DIR = Path("./submission_output_v15_extreme")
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


def _future_sum(x):
    """각 행의 이후 값들의 합계를 반환"""
    vals = x.values
    n = len(vals)
    result = np.zeros(n)
    for i in range(n - 1):
        result[i] = vals[i+1:].sum()
    return pd.Series(result, index=x.index)


def _future_mean(x):
    """각 행의 이후 값들의 평균을 반환 (마지막 스텝은 현재값 사용)"""
    vals = x.values
    n = len(vals)
    result = np.zeros(n)
    for i in range(n - 1):
        result[i] = vals[i+1:].mean()
    result[n-1] = vals[n-1]  # 마지막 스텝은 현재값
    return pd.Series(result, index=x.index)


def _future_high_count(x, thresh):
    """각 행의 이후 스텝 중 threshold를 초과하는 수"""
    vals = x.values
    n = len(vals)
    high = (vals > thresh).astype(np.int32)
    result = np.zeros(n, dtype=np.int32)
    # 역방향 누적합으로 효율적 계산
    cum = np.cumsum(high[::-1])[::-1]
    result[:-1] = cum[1:]
    return pd.Series(result.astype(float), index=x.index)


def _future_max_streak(x, thresh=0.90):
    """각 행 이후 스텝의 최대 연속 고포화 스텝 수"""
    vals = (x.values > thresh).astype(int)
    n = len(vals)
    result = np.zeros(n)
    for i in range(n):
        max_run = curr_run = 0
        for v in vals[i+1:]:
            if v:
                curr_run += 1
                if curr_run > max_run:
                    max_run = curr_run
            else:
                curr_run = 0
        result[i] = max_run
    return pd.Series(result, index=x.index)


def make_features(df, layout_df, embed_df):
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

    # ── V10: Forward-Looking Pack Saturation (leads 1-5) ───────────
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

    # ── V13 신규: 총 미래 포화 노출량 (Total Future Saturation Exposure) ──
    # "앞으로 남은 모든 스텝에서 포화가 얼마나 지속되는가?"
    if "pack_saturation" in df.columns:
        print("  Computing future saturation features...")

        # 남은 스텝의 pack_saturation 합계 및 평균
        df["pack_sat_future_sum"]  = grp["pack_saturation"].transform(_future_sum)
        df["pack_sat_future_mean"] = grp["pack_saturation"].transform(_future_mean)

        # 남은 스텝 중 pack_util > 90/95/99%인 수
        for thresh, tname in [(0.90, "90"), (0.95, "95"), (0.99, "99")]:
            df[f"pack_util_future_high_{tname}"] = grp["pack_utilization"].transform(
                lambda x, t=thresh: _future_high_count(x, t)
            )

        # 앞으로 최대 연속 고포화 스텝 수
        df["pack_util_future_streak"] = grp["pack_utilization"].transform(_future_max_streak)

    # ── V13 신규: 확장 leads (6-12스텝) ─────────────────────────────
    if "pack_utilization" in df.columns:
        med_pu = df["pack_utilization"].median()
        for lead in range(6, 13):
            df[f"pack_utilization__lead{lead}"] = grp["pack_utilization"].shift(-lead).fillna(med_pu)
            df[f"pack_sat_lead{lead}"] = (
                1.0 / (1.0 - df[f"pack_utilization__lead{lead}"].clip(0, 0.999))
            ).clip(0, 200)

        # 12스텝 범위 max/mean/high count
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

    # ── V13 신규: 미래 주문량 총합 ───────────────────────────────────
    if "order_inflow_15m" in df.columns:
        # 확장 leads 4-12
        med_oi = df["order_inflow_15m"].median()
        for lead in range(4, 13):
            df[f"order_inflow__lead{lead}"] = grp["order_inflow_15m"].shift(-lead).fillna(med_oi)

        # 전체 미래 주문 합계
        df["order_future_sum"] = grp["order_inflow_15m"].transform(_future_sum)

        # 복합 위험: 미래 포화 × 미래 주문 (극단값의 핵심 지표)
        if "pack_sat_future_sum" in df.columns:
            df["danger_future_composite"] = (
                df["pack_sat_future_sum"] * df["order_future_sum"] / 10000.0
            )
            # log 스케일 버전 (분포 정규화)
            df["danger_future_log"] = np.log1p(df["danger_future_composite"])

        # 가장 강력한 미래 주문 × 포화 lead 교호작용 (leads 6-12)
        for lead in range(6, 13):
            if (f"pack_sat_lead{lead}" in df.columns and
                    f"order_inflow__lead{lead}" in df.columns):
                df[f"danger_lead{lead}"] = (
                    df[f"pack_sat_lead{lead}"] * df[f"order_inflow__lead{lead}"] / 10.0
                )

    # ── V10: 향후 주문량 집계 (leads 1-3) ────────────────────────────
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
        elif "pack_sat_max_next3" in df.columns and "order_inflow_15m__lead1" in df.columns:
            df["danger_score_next3"] = df["pack_sat_max_next3"] * df["order_inflow_15m__lead1"] / 10.0

    # ── V10: 시나리오 궤적 피처 ───────────────────────────────────────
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

    # ── 기존 피처들 (V8/V9) ──────────────────────────────────────────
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

    # ── 시나리오 단위 통계 ────────────────────────────────────────────
    sc_stat_cols = [
        "order_inflow_15m","congestion_score","fault_count_15m",
        "charger_util","charge_queue_ratio","robot_util",
        "capacity_stress","load_rt","fault_per_robot",
        "battery_velocity","queue_velocity",
        "order_per_station","order_per_station_sq",
        "pack_overload","pack_severe","pack_critical",
        "pack_saturation","pack_sat_x_order",
        # V10
        "pack_sat_max_next3","pack_sat_max_next5",
        "pack_sat_velocity","pack_sat_trend_ratio",
        "pack_sat_high_next3","pack_sat_extreme_next3",
        "order_next3_sum","order_next3_max","danger_score_next3",
        # V13 신규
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

    # ── V15 신규: 극단값 특화 상호작용 피처 ──────────────────────────
    # 분석 결과: pack_util=1.0인 샘플에서 y>200 구분 핵심 인자
    if "pack_saturation" in df.columns:
        # 1. smooth_pack_extreme: 원활 운영 + 높은 포화 = 극단 지연
        if "congestion_score" in df.columns:
            df["smooth_pack_extreme"] = df["pack_saturation"] / (df["congestion_score"] + 1.0)
            df["smooth_pack_extreme_sq"] = df["smooth_pack_extreme"] ** 2
            # 역방향: 낮은 혼잡도 = 1/(1+score) → 곱하기
            df["low_congestion_flag"] = (df["congestion_score"] < df["congestion_score"].quantile(0.25)).astype(float)
            df["extreme_risk_v1"] = df["pack_saturation"] * df["low_congestion_flag"]

        # 2. battery_pack_stress: 배터리 부족 + 높은 포화
        if "battery_mean" in df.columns:
            df["battery_depletion"] = (100.0 - df["battery_mean"].clip(0, 100)) / 100.0
            df["battery_pack_stress"] = df["battery_depletion"] * df["pack_saturation"]
            df["battery_pack_stress_sq"] = df["battery_pack_stress"] ** 2
            # 충전 중 로봇 비율 × 포화
            if "robot_total" in df.columns:
                df["charging_ratio"] = df.get("robot_charging", 0) / df["robot_total"].clip(lower=1)
                df["charging_pack_stress"] = df["charging_ratio"] * df["pack_saturation"]

        # 3. cold chain × pack saturation
        if "cold_chain_ratio" in df.columns:
            df["cold_pack_extreme"] = df["cold_chain_ratio"] * df["pack_saturation"]

        # 4. urgent orders × pack saturation
        if "urgent_order_ratio" in df.columns:
            df["urgent_pack_extreme"] = df["urgent_order_ratio"] * df["pack_saturation"]

        # 5. 로봇 충전 압박 × 포화
        if "robot_charging" in df.columns and "pack_station_count" in df.columns:
            df["robot_charging_pack"] = (df["robot_charging"] /
                                          df["pack_station_count"].clip(lower=1)) * df["pack_saturation"]

        # 6. fault × pack saturation (inverse: low fault + high pack)
        if "fault_count_15m" in df.columns:
            df["fault_pack_inverse"] = df["pack_saturation"] / (df["fault_count_15m"] + 1.0)

        # 7. pack_saturation 로그 변환 (고포화에서 비선형 관계 포착)
        df["log_pack_saturation"] = np.log1p(df["pack_saturation"])
        df["log_pack_sat_sq"] = df["log_pack_saturation"] ** 2

        # 8. 미래 포화 × 현재 배터리 (있으면)
        if "pack_sat_future_sum" in df.columns and "battery_mean" in df.columns:
            df["future_sat_battery_stress"] = (df["pack_sat_future_sum"] *
                                                df["battery_depletion"])

        # 9. 극단 위험 종합 지수
        components = []
        if "smooth_pack_extreme" in df.columns: components.append(df["smooth_pack_extreme"])
        if "battery_pack_stress" in df.columns: components.append(df["battery_pack_stress"])
        if "cold_pack_extreme"   in df.columns: components.append(df["cold_pack_extreme"])
        if components:
            df["extreme_risk_composite"] = sum(components) / len(components)

    return df


def main():
    t0 = time.time()
    print("Loading data (V13 Total Future Exposure)...")
    train_df  = pd.read_csv(DATA_DIR / "train.csv")
    test_df   = pd.read_csv(DATA_DIR / "test.csv")
    layout_df = pd.read_csv(DATA_DIR / "layout_info.csv")
    sample    = pd.read_csv(DATA_DIR / "sample_submission.csv")

    print("Building layout embedding...")
    embed_df = build_layout_embedding(train_df, layout_df)

    print("Building V13 features (train)...")
    tr_df = make_features(train_df, layout_df, embed_df)
    print("Building V13 features (test)...")
    te_df = make_features(test_df,  layout_df, embed_df)

    excl = {"ID","scenario_id","layout_id","avg_delay_minutes_next_30m","layout_type","__n__"}
    # V15: layout_target 직접 통계 제거 (unseen layout 과적합 방지)
    # nn_layout_target_* (KNN 추정치)는 유지
    layout_direct_stats = {
        "layout_target_mean","layout_target_std","layout_target_median",
        "layout_target_q90","layout_target_q99","layout_target_max"
    }
    feat_cols = [c for c in tr_df.columns
                 if c not in excl
                 and c not in layout_direct_stats
                 and not pd.api.types.is_object_dtype(tr_df[c])]
    print(f"  layout_target 직접 통계 제거: {len(layout_direct_stats)}개 피처 제외")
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

    print(f"Features: {len(feat_cols)} (V13: 631 → V15: {len(feat_cols)})")
    print(f"Train: {X.shape}  Test: {X_te.shape}")

    # V15 신규 피처 상관관계 출력
    v15_new_cols = [
        "smooth_pack_extreme", "smooth_pack_extreme_sq",
        "battery_pack_stress", "battery_pack_stress_sq",
        "cold_pack_extreme", "urgent_pack_extreme",
        "log_pack_saturation", "log_pack_sat_sq",
        "extreme_risk_composite", "fault_pack_inverse",
        "future_sat_battery_stress"
    ]
    print("\n=== V15 신규 피처 상관관계 ===")
    for col in v15_new_cols:
        if col in tr_df.columns:
            corr = np.corrcoef(tr_df[col].fillna(0), y_raw)[0,1]
            print(f"  {col:40s}: r={corr:.4f}")

    # 극단값 구간별 상관관계 (pack_util>=0.99 서브셋)
    hi_mask = tr_df.get('pack_utilization', pd.Series(np.zeros(len(tr_df)))) >= 0.99
    print(f"\n  pack_util>=0.99 subset ({hi_mask.sum():,}개) 상관관계:")
    for col in ["smooth_pack_extreme", "battery_pack_stress", "log_pack_saturation"]:
        if col in tr_df.columns:
            v = tr_df.loc[hi_mask, col].fillna(0)
            y_hi = y_raw[hi_mask.values]
            r = np.corrcoef(v, y_hi)[0,1]
            print(f"  {col:40s}: r={r:.4f}")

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

        # ── V15 극단값 sample weights ────────────────────────────
        sw = np.ones(len(tr_idx), dtype=np.float32)
        sw[ytr_r >= 20]  = 2.0
        sw[ytr_r >= 60]  = 6.0
        sw[ytr_r >= 100] = 20.0
        sw[ytr_r >= 200] = 50.0
        n_extreme = (ytr_r >= 200).sum()
        n_high    = (ytr_r >= 100).sum()
        print(f"  ExtremeWeights: N(y≥200)={n_extreme} (w=50)  N(y≥100)={n_high} (w=20)")

        # LGB raw (with extreme weights)
        lgb_ds = lgb.Dataset(Xtr, ytr_r, weight=sw, feature_name=feat_cols)
        lgb_va = lgb.Dataset(Xva, yva_r, reference=lgb_ds)
        m = lgb.train(lgb_p, lgb_ds, valid_sets=[lgb_va],
                      callbacks=[lgb.early_stopping(200, verbose=False), lgb.log_evaluation(1000)])
        oof_lgb_r[va_idx]  = m.predict(Xva).clip(0)
        test_lgb_r        += m.predict(X_te).clip(0) / N_FOLDS

        # LGB log (with extreme weights on log scale)
        sw_log = np.ones(len(tr_idx), dtype=np.float32)
        sw_log[ytr_r >= 20]  = 1.5
        sw_log[ytr_r >= 60]  = 4.0
        sw_log[ytr_r >= 100] = 10.0
        sw_log[ytr_r >= 200] = 25.0
        lgb_ds_l = lgb.Dataset(Xtr, ytr_l, weight=sw_log, feature_name=feat_cols)
        lgb_va_l = lgb.Dataset(Xva, yva_l, reference=lgb_ds_l)
        m = lgb.train(lgb_p, lgb_ds_l, valid_sets=[lgb_va_l],
                      callbacks=[lgb.early_stopping(200, verbose=False), lgb.log_evaluation(1000)])
        oof_lgb_l[va_idx]  = np.expm1(m.predict(Xva)).clip(0)
        test_lgb_l        += np.expm1(m.predict(X_te).clip(0)) / N_FOLDS

        # XGB raw (with extreme weights)
        mx = xgb.XGBRegressor(**xgb_p, early_stopping_rounds=200)
        mx.fit(Xtr, ytr_r, sample_weight=sw, eval_set=[(Xva, yva_r)], verbose=False)
        oof_xgb_r[va_idx]  = mx.predict(Xva).clip(0)
        test_xgb_r        += mx.predict(X_te).clip(0) / N_FOLDS

        # XGB log (with log weights)
        mx_l = xgb.XGBRegressor(**xgb_p, early_stopping_rounds=200)
        mx_l.fit(Xtr, ytr_l, sample_weight=sw_log, eval_set=[(Xva, yva_l)], verbose=False)
        oof_xgb_l[va_idx]  = np.expm1(mx_l.predict(Xva)).clip(0)
        test_xgb_l        += np.expm1(mx_l.predict(X_te).clip(0)) / N_FOLDS

        # CatBoost raw (with extreme weights)
        mc = cb.CatBoostRegressor(**cat_p)
        mc.fit(Xtr, ytr_r, sample_weight=sw, eval_set=(Xva, yva_r))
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
        # 극단값 분석
        bins = [0, 5, 15, 30, 60, 100, 200, 800]
        for i in range(len(bins)-1):
            mask = (yva_r >= bins[i]) & (yva_r < bins[i+1])
            if mask.sum() == 0: continue
            p = blend[mask]; t = yva_r[mask]
            print(f"    [{bins[i]:3d}-{bins[i+1]:3d}] N={mask.sum():5d} "
                  f"bias={((p-t).mean()):+.1f} MAE={np.abs(p-t).mean():.2f} "
                  f"max_pred={p.max():.1f}")
        fold_maes.append(mae)

    # OOF blend weight 최적화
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
    oof_v13 = best_lw * log_3 + (1-best_lw) * raw_3

    test_log_3 = (test_lgb_l + test_xgb_l) / 2
    test_raw_3 = (test_lgb_r + test_xgb_r + test_cat) / 3
    test_v13   = best_lw * test_log_3 + (1-best_lw) * test_raw_3

    np.save(OUTPUT_DIR / "oof_v15.npy",  oof_v13)
    np.save(OUTPUT_DIR / "test_v15.npy", test_v13)

    cv_v15 = np.mean(np.abs(oof_v13 - y_raw))
    cv_v13_ref = cv_v15  # for naming
    print(f"\n=== V15 Extreme Tree CV: {cv_v15:.4f} ===")
    print(f"V15 max_pred: {oof_v13.max():.1f}")
    print(f"V15 test max: {test_v13.max():.2f}")

    # 극단값 분석
    bins = [0, 5, 15, 30, 60, 100, 200, 800]
    print("\n=== V15 극단값 분석 ===")
    for i in range(len(bins)-1):
        mask = (y_raw >= bins[i]) & (y_raw < bins[i+1])
        if mask.sum() == 0: continue
        p = oof_v13[mask]; t = y_raw[mask]
        print(f"  [{bins[i]:4d}-{bins[i+1]:4d}]: N={mask.sum():6d} "
              f"bias={((p-t).mean()):+.1f} MAE={np.abs(p-t).mean():.2f} max_pred={p.max():.1f}")

    # V13 vs V15 비교
    if Path("./submission_output_v13_tree/oof_v13.npy").exists():
        v13 = np.load("./submission_output_v13_tree/oof_v13.npy")
        print(f"\nV13 CV: {np.abs(v13-y_raw).mean():.4f}  V15 CV: {cv_v15:.4f}")
        print("=== V13 vs V15 극단값 MAE 비교 ===")
        for i in range(len(bins)-1):
            mask = (y_raw >= bins[i]) & (y_raw < bins[i+1])
            if mask.sum() == 0: continue
            m15 = np.abs(oof_v13[mask]-y_raw[mask]).mean()
            m13 = np.abs(v13[mask]-y_raw[mask]).mean()
            print(f"  [{bins[i]:>3}-{bins[i+1]:>3}] V13={m13:.2f}  V15={m15:.2f}  delta={m15-m13:+.2f}")

    te_df_reset = te_df.reset_index(drop=True)
    id_map = {row["ID"]: idx for idx, row in te_df_reset.iterrows()}
    pred_ordered = np.array([test_v13[id_map[rid]] for rid in sample["ID"]])
    sub = sample.copy()
    sub["avg_delay_minutes_next_30m"] = pred_ordered.clip(0)
    sub.to_csv(OUTPUT_DIR / f"submission_v15_cv{cv_v15:.4f}.csv", index=False)
    print(f"Test: mean={pred_ordered.mean():.2f} max={pred_ordered.max():.2f}")
    print(f"Elapsed: {(time.time()-t0)/60:.1f} min")

    json.dump({
        "cv": float(cv_v15), "fold_cv": float(np.mean(fold_maes)),
        "features": len(feat_cols), "optimal_log_weight": float(best_lw),
        "test_max": float(test_v13.max()),
        "changes": ["v13_base", "remove_layout_target_direct",
                    "smooth_pack_extreme", "battery_pack_stress",
                    "cold_pack_extreme", "urgent_pack_extreme",
                    "log_pack_saturation", "extreme_risk_composite",
                    "sample_weights_y200x50_y100x20_y60x6"]
    }, open(OUTPUT_DIR / "summary.json", "w"), indent=2)


if __name__ == "__main__":
    main()
