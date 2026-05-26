"""
V11 Tree: V10 + Aggressive Sample Weighting for Extreme Delays
=========================================================================
핵심 전략:
  현재 y>100 샘플(1.5%)이 MAE의 22% 기여 → 이 샘플들을 50x 가중치로 훈련!

분석 결과:
  [100-200]: N=2990, MAE=92.46, bias=-92.5 (모델이 극단 예측 못함)
  [200-800]: N=796,  MAE=239.04, bias=-239  (거의 0에 가깝게 예측)

샘플 가중치 전략:
  y ≥ 200  → weight = 50x (효과적 샘플 수 = 796×50 = 39800 = 전체의 15%)
  y ≥ 100  → weight = 20x (효과적 샘플 수 = 2990×20 = 59800 = 전체의 24%)
  y ≥ 50   → weight = 5x
  y ≥ 20   → weight = 2x
  y < 20   → weight = 1x

이 방식은 tree model 리프 값이 weighted median으로 계산되므로
고가중 extreme 샘플이 리프 값을 위로 끌어올림 → 극단값 예측 개선!

기대 효과: [100-200] MAE: 92→50 (save 0.55), [200-800] MAE: 239→120 (save 0.38) → 총 ~0.9 MAE 절약
기대 CV: 8.50 - 0.9 + 0.3(일반 예측 저하) = 7.9!

V11 특성: V10과 동일 (529개) + 샘플 가중치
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
OUTPUT_DIR = Path("./submission_output_v11_tree")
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
        # V9 신규: Pack 병목 집중 특성
        df["order_per_station_sq"] = df["order_per_station"] ** 2
        df["pack_overload"]        = (df["order_per_station"] - 15.0).clip(0)
        df["pack_severe"]          = (df["order_per_station"] - 40.0).clip(0)
        df["pack_critical"]        = (df["order_per_station"] - 70.0).clip(0)

    # V9 신규: 대기행렬 포화 지수 ρ/(1-ρ) — 비선형 변환 핵심!
    if "pack_utilization" in df.columns:
        df["pack_saturation"]         = (1.0 / (1.0 - df["pack_utilization"].clip(0, 0.999))).clip(0, 200)
        df["pack_saturation_cumsum"]  = grp["pack_saturation"].cumsum()
        df["pack_saturation_cummax"]  = grp["pack_saturation"].transform(lambda x: x.expanding().max())
        df["pack_near_full"]          = (df["pack_utilization"] > 0.85).astype(float)
        df["pack_near_full_cumsum"]   = grp["pack_near_full"].cumsum()
        if "order_per_station" in df.columns:
            df["pack_sat_x_order"]    = df["pack_saturation"] * df["order_per_station"]

    # ── V10 신규: Forward-Looking Pack Saturation ─────────────────────
    # 테스트 시에도 25스텝 전체 데이터가 제공되므로 미래 정보 사용 가능!
    if "pack_utilization" in df.columns:
        # pack_util_lead1,2는 SEQ_COLS 루프에서 이미 생성됨
        # lead3,4,5 추가
        for lead in [3, 4, 5]:
            df[f"pack_utilization__lead{lead}"] = grp["pack_utilization"].shift(-lead).fillna(
                df["pack_utilization"].median())

        # 미래 포화 지수 (비선형 변환)
        for lead in [1, 2, 3, 4, 5]:
            util_col = f"pack_utilization__lead{lead}"
            if util_col in df.columns:
                df[f"pack_sat_lead{lead}"] = (
                    1.0 / (1.0 - df[util_col].clip(0, 0.999))
                ).clip(0, 200)

        # 향후 N스텝 최대 포화 지수
        lead_sat_cols3 = ["pack_saturation"] + [f"pack_sat_lead{k}" for k in [1,2,3] if f"pack_sat_lead{k}" in df.columns]
        lead_sat_cols5 = ["pack_saturation"] + [f"pack_sat_lead{k}" for k in [1,2,3,4,5] if f"pack_sat_lead{k}" in df.columns]
        df["pack_sat_max_next3"] = df[lead_sat_cols3].max(axis=1)
        df["pack_sat_max_next5"] = df[lead_sat_cols5].max(axis=1)

        # 포화 속도 (양수 = 악화, 음수 = 개선)
        if "pack_sat_lead1" in df.columns:
            df["pack_sat_velocity"] = df["pack_sat_lead1"] - df["pack_saturation"]
        if "pack_sat_lead2" in df.columns:
            df["pack_sat_accel"] = (df["pack_sat_lead1"] - 2*df["pack_saturation"] +
                                    df.get("pack_utilization__lag1", df["pack_utilization"]).pipe(
                                        lambda x: (1.0/(1.0-x.clip(0,0.999))).clip(0,200)))

        # 포화 추세 비율: 향후/현재 (>1 = 악화, <1 = 개선)
        df["pack_sat_trend_ratio"] = (df["pack_sat_max_next3"] /
                                      (df["pack_saturation"] + 1.0)).clip(0, 10)

        # 포화 지속 시간 (향후 몇 스텝이 고포화?)
        df["pack_sat_high_next3"] = sum(
            (df.get(f"pack_sat_lead{k}", df["pack_saturation"]) > 50).astype(float)
            for k in [1, 2, 3]
        )
        df["pack_sat_extreme_next3"] = sum(
            (df.get(f"pack_sat_lead{k}", df["pack_saturation"]) > 100).astype(float)
            for k in [1, 2, 3]
        )

    # 향후 주문량 집계
    if "order_inflow_15m" in df.columns:
        for lead in [3, 4, 5]:
            df[f"order_inflow__lead{lead}"] = grp["order_inflow_15m"].shift(-lead).fillna(
                df["order_inflow_15m"].median())
        lead_order_cols = [f"order_inflow__lead{k}" for k in [1,2,3]
                           if f"order_inflow__lead{k}" in df.columns]
        if lead_order_cols:
            df["order_next3_sum"] = df[lead_order_cols].sum(axis=1)
            df["order_next3_max"] = df[lead_order_cols].max(axis=1)

    # 미래 스테이션당 주문 (ops_lead)
    if "pack_station_count" in df.columns:
        for lead in [1, 2, 3]:
            order_col = f"order_inflow__lead{lead}"
            if order_col in df.columns:
                df[f"ops_lead{lead}"] = df[order_col] / df["pack_station_count"].clip(lower=1)
                df[f"pack_overload_lead{lead}"] = (df[f"ops_lead{lead}"] - 15.0).clip(0)

        # 향후 복합 위험 지수 = max_sat_next3 × order_lead1 (pack_station_count 없으면 order 그대로 사용)
        if all(c in df.columns for c in ["pack_sat_max_next3", "ops_lead1"]):
            df["danger_score_next3"] = df["pack_sat_max_next3"] * df["ops_lead1"]
        elif "pack_sat_max_next3" in df.columns and "order_inflow_15m__lead1" in df.columns:
            df["danger_score_next3"] = df["pack_sat_max_next3"] * df["order_inflow_15m__lead1"] / 10.0

    # ── V10 신규: 시나리오 궤적 피처 ───────────────────────────────────
    # pack_saturation이 시나리오 내에서 언제 피크인지, 현재 단계가 상승/하강 중인지
    if "pack_saturation" in df.columns:
        # 시나리오 내 pack_sat 백분위 순위 (0~1)
        df["pack_sat_rank_in_sc"] = grp["pack_saturation"].rank(pct=True)

        # 시나리오 내 peak까지의 상대 거리 (merge 없이 transform 사용 → grp 참조 유지)
        def steps_to_peak(x):
            peak_pos = x.values.argmax()  # 0-indexed position within group
            positions = np.arange(len(x))
            return pd.Series(positions - peak_pos, index=x.index)

        df["pack_sat_steps_to_peak"] = grp["pack_saturation"].transform(steps_to_peak)
        df["pack_sat_post_peak"] = (df["pack_sat_steps_to_peak"] > 0).astype(float)

        # 후반부(t>12) vs 전반부(t<=12) pack_sat 비율 (merge 없이 transform 사용)
        df["pack_sat_first_half_mean"] = grp["pack_saturation"].transform(
            lambda x: pd.Series(np.full(len(x), x.iloc[:13].mean() if len(x) >= 13 else x.mean()), index=x.index))
        df["pack_sat_second_half_mean"] = grp["pack_saturation"].transform(
            lambda x: pd.Series(np.full(len(x), x.iloc[12:].mean() if len(x) >= 13 else x.mean()), index=x.index))
        df["pack_sat_trend_half"] = (df["pack_sat_second_half_mean"] /
                                     (df["pack_sat_first_half_mean"] + 1.0))  # >1 = 후반에 더 나빠짐

    # ── (end V10 forward-looking features) ────────────────────────────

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

    # ── 상호작용 피처 ─────────────────────────────────────────────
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

    # ── V8 신규: 배터리 감소 속도 ─────────────────────────────────
    if "battery_mean" in df.columns:
        df["battery_velocity"]  = grp["battery_mean"].diff().fillna(0)
        df["battery_vel_roll3"] = grp["battery_mean"].shift(1).transform(
            lambda x: x.diff().rolling(3, min_periods=1).mean()).fillna(0)
        # 배터리 가속도 (변화율의 변화 = 2차 미분)
        df["battery_accel"] = grp["battery_mean"].diff().diff().fillna(0)

    # ── V8 신규: 충전 시스템 포화 지수 (비선형) ───────────────────
    if "charge_queue_ratio" in df.columns:
        df["charge_saturation"] = df["charge_queue_ratio"] ** 2  # 포화 가속
        df["charge_overflow"]   = (df["charge_queue_ratio"] - 1.0).clip(lower=0) ** 2

    # ── V8 신규: 대기열 가속도 (2차 미분) ─────────────────────────
    if "queue_est" in df.columns:
        df["queue_velocity"] = grp["queue_est"].diff().fillna(0)
        df["queue_accel"]    = grp["queue_est"].diff().diff().fillna(0)

    # ── V8 신규: 복합 붕괴 위험 지수 ──────────────────────────────
    if all(c in df.columns for c in ["charge_overflow","order_inflow__spike"]):
        df["cascade_risk"] = df["charge_overflow"] * df["order_inflow__spike"]

    if all(c in df.columns for c in ["battery_velocity","charge_queue_length"]):
        # 배터리 감소 중이고 충전 대기가 있을 때 위기
        df["battery_charge_trap"] = ((-df["battery_velocity"]).clip(lower=0) *
                                     df["charge_queue_length"])

    # ── 누적 시나리오 피처 ────────────────────────────────────────
    if "fault_count_15m" in df.columns:
        df["fault_cumsum"] = grp["fault_count_15m"].cumsum()
    if "robot_charging" in df.columns:
        df["charging_cumsum"] = grp["robot_charging"].cumsum()
    if "congestion_score" in df.columns:
        df["congestion_cummax"] = grp["congestion_score"].transform(
            lambda x: x.expanding().max())
        df["congestion_trend"]  = df["congestion_score"] - grp["congestion_score"].shift(3).fillna(0)

    # ── 시나리오 단위 통계 ────────────────────────────────────────
    # V10: 시나리오 통계 (V9 + forward-looking features 추가)
    for col in ["order_inflow_15m","congestion_score","fault_count_15m",
                "charger_util","charge_queue_ratio","robot_util",
                "capacity_stress","load_rt","fault_per_robot",
                "battery_velocity","queue_velocity",
                "order_per_station","order_per_station_sq",
                "pack_overload","pack_severe","pack_critical",
                "pack_saturation","pack_sat_x_order",
                # V10 신규
                "pack_sat_max_next3","pack_sat_max_next5",
                "pack_sat_velocity","pack_sat_trend_ratio",
                "pack_sat_high_next3","pack_sat_extreme_next3",
                "order_next3_sum","order_next3_max",
                "danger_score_next3"]:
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
    print("Loading data...")
    train_df  = pd.read_csv(DATA_DIR / "train.csv")
    test_df   = pd.read_csv(DATA_DIR / "test.csv")
    layout_df = pd.read_csv(DATA_DIR / "layout_info.csv")
    sample    = pd.read_csv(DATA_DIR / "sample_submission.csv")

    print("Building layout embedding...")
    embed_df = build_layout_embedding(train_df, layout_df)

    print("Building features...")
    tr_df = make_features(train_df, layout_df, embed_df)
    te_df = make_features(test_df,  layout_df, embed_df)

    excl = {"ID","scenario_id","layout_id","avg_delay_minutes_next_30m","layout_type","__n__"}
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

    print(f"Features: {len(feat_cols)} (V9: 446, V7: 346)")
    print(f"Train: {X.shape}  Test: {X_te.shape}")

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

    # 5모델 OOF: LGB_raw, LGB_log, XGB_raw, XGB_log, CAT_raw
    oof_lgb_r = np.zeros(len(X)); oof_lgb_l = np.zeros(len(X))
    oof_xgb_r = np.zeros(len(X)); oof_xgb_l = np.zeros(len(X))
    oof_cat   = np.zeros(len(X))

    test_lgb_r = np.zeros(len(X_te)); test_lgb_l = np.zeros(len(X_te))
    test_xgb_r = np.zeros(len(X_te)); test_xgb_l = np.zeros(len(X_te))
    test_cat   = np.zeros(len(X_te))

    fold_maes = []

    # ── V11 핵심: 샘플 가중치 설정 ──────────────────────────────────────
    # 극단값(y>100) 샘플에 높은 가중치 → 극단 예측 개선
    sample_wt = np.ones(len(y_raw), dtype=np.float32)
    sample_wt[y_raw >= 20]  = 2.0
    sample_wt[y_raw >= 50]  = 5.0
    sample_wt[y_raw >= 100] = 20.0
    sample_wt[y_raw >= 200] = 50.0
    print(f"Sample weights: y<20={( y_raw<20).sum()}, y>=20={(y_raw>=20).sum()}, "
          f"y>=100={(y_raw>=100).sum()}, y>=200={(y_raw>=200).sum()}")
    print(f"Effective extreme ratio: {(sample_wt[y_raw>=100]*1.0).sum() / sample_wt.sum() * 100:.1f}%")

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X, y_raw, groups)):
        print(f"\n=== Fold {fold+1}/{N_FOLDS} ===")
        Xtr, Xva = X[tr_idx], X[va_idx]
        ytr_r, yva_r = y_raw[tr_idx], y_raw[va_idx]
        ytr_l = y_log[tr_idx]; yva_l = np.log1p(yva_r)
        wtr = sample_wt[tr_idx]   # 훈련 샘플 가중치

        # ── LGB raw (가중치 적용) ───────────────────────────────────
        m = lgb.train(lgb_p,
                      lgb.Dataset(Xtr, ytr_r, weight=wtr, feature_name=feat_cols),
                      valid_sets=[lgb.Dataset(Xva, yva_r, reference=lgb.Dataset(Xtr, ytr_r, weight=wtr))],
                      callbacks=[lgb.early_stopping(200, verbose=False), lgb.log_evaluation(1000)])
        oof_lgb_r[va_idx]  = m.predict(Xva).clip(0)
        test_lgb_r        += m.predict(X_te).clip(0) / N_FOLDS

        # ── LGB log (가중치 적용) ───────────────────────────────────
        m = lgb.train(lgb_p,
                      lgb.Dataset(Xtr, ytr_l, weight=wtr, feature_name=feat_cols),
                      valid_sets=[lgb.Dataset(Xva, yva_l, reference=lgb.Dataset(Xtr, ytr_l, weight=wtr))],
                      callbacks=[lgb.early_stopping(200, verbose=False), lgb.log_evaluation(1000)])
        oof_lgb_l[va_idx]  = np.expm1(m.predict(Xva)).clip(0)
        test_lgb_l        += np.expm1(m.predict(X_te)).clip(0) / N_FOLDS

        # ── XGB raw (가중치 적용) ───────────────────────────────────
        mx = xgb.XGBRegressor(**xgb_p, early_stopping_rounds=200)
        mx.fit(Xtr, ytr_r, sample_weight=wtr, eval_set=[(Xva, yva_r)], verbose=False)
        oof_xgb_r[va_idx]  = mx.predict(Xva).clip(0)
        test_xgb_r        += mx.predict(X_te).clip(0) / N_FOLDS

        # ── XGB log (가중치 적용) ───────────────────────────────────
        mx_l = xgb.XGBRegressor(**xgb_p, early_stopping_rounds=200)
        mx_l.fit(Xtr, ytr_l, sample_weight=wtr, eval_set=[(Xva, yva_l)], verbose=False)
        oof_xgb_l[va_idx]  = np.expm1(mx_l.predict(Xva)).clip(0)
        test_xgb_l        += np.expm1(mx_l.predict(X_te)).clip(0) / N_FOLDS

        # ── CatBoost raw (가중치 적용) ──────────────────────────────
        mc = cb.CatBoostRegressor(**cat_p)
        mc.fit(Xtr, ytr_r, sample_weight=wtr, eval_set=(Xva, yva_r))
        oof_cat[va_idx]  = mc.predict(Xva).clip(0)
        test_cat        += mc.predict(X_te).clip(0) / N_FOLDS

        # 2-track blend 계산 (log_3 = LGB_log×0.5 + XGB_log×0.5, raw_3 = 나머지)
        log_3 = (oof_lgb_l[va_idx] + oof_xgb_l[va_idx]) / 2
        raw_3 = (oof_lgb_r[va_idx] + oof_xgb_r[va_idx] + oof_cat[va_idx]) / 3
        blend = 0.82 * log_3 + 0.18 * raw_3
        mae = np.mean(np.abs(blend - yva_r))
        print(f"  LGB_r={np.abs(oof_lgb_r[va_idx]-yva_r).mean():.4f} "
              f"LGB_l={np.abs(oof_lgb_l[va_idx]-yva_r).mean():.4f} "
              f"XGB_r={np.abs(oof_xgb_r[va_idx]-yva_r).mean():.4f} "
              f"XGB_l={np.abs(oof_xgb_l[va_idx]-yva_r).mean():.4f} "
              f"CAT={np.abs(oof_cat[va_idx]-yva_r).mean():.4f} blend={mae:.4f}")
        fold_maes.append(mae)

    # ── OOF blend weight 최적화 ────────────────────────────────────
    print("\n=== OOF Blend Weight 최적화 ===")
    best_cv, best_lw = 1e9, 0.82
    for lw in np.arange(0.70, 0.96, 0.01):
        rw = 1.0 - lw
        log_3 = (oof_lgb_l + oof_xgb_l) / 2
        raw_3 = (oof_lgb_r + oof_xgb_r + oof_cat) / 3
        blend = lw * log_3 + rw * raw_3
        cv = np.mean(np.abs(blend - y_raw))
        if cv < best_cv:
            best_cv, best_lw = cv, lw
    print(f"Optimal log weight: {best_lw:.2f} → CV={best_cv:.4f}")
    print(f"V7 fixed log weight 0.80 → CV (proxy)...")

    # V7 비교
    if Path("./submission_output_v9_tree/oof_v9.npy").exists():
        v9_oof = np.load("./submission_output_v9_tree/oof_v9.npy")
        cv_v9 = np.mean(np.abs(v9_oof - y_raw))
        print(f"V9 CV: {cv_v9:.4f}")
    elif Path("./submission_output_v8_tree/oof_v8.npy").exists():
        v8_oof = np.load("./submission_output_v8_tree/oof_v8.npy")
        cv_v8 = np.mean(np.abs(v8_oof - y_raw))
        print(f"V8 CV: {cv_v8:.4f}")

    # 최적 blend로 OOF/test 저장
    log_3 = (oof_lgb_l + oof_xgb_l) / 2
    raw_3 = (oof_lgb_r + oof_xgb_r + oof_cat) / 3
    oof_v8 = (best_lw * log_3 + (1-best_lw) * raw_3)

    test_log_3 = (test_lgb_l + test_xgb_l) / 2
    test_raw_3 = (test_lgb_r + test_xgb_r + test_cat) / 3
    test_v8    = best_lw * test_log_3 + (1-best_lw) * test_raw_3

    np.save(OUTPUT_DIR / "oof_v11.npy",  oof_v8)
    np.save(OUTPUT_DIR / "test_v11.npy", test_v8)

    cv_v8 = np.mean(np.abs(oof_v8 - y_raw))
    print(f"\n=== V11 Tree CV (optimal blend): {cv_v8:.4f} ===")
    print(f"=== V11 fold avg CV: {np.mean(fold_maes):.4f} ===")

    # 극단값 예측 분석
    print(f"\n=== V11 극단값 예측 분석 ===")
    y_all = y_raw
    bins = [0, 5, 15, 30, 60, 100, 200, 800]
    for i in range(len(bins)-1):
        mask = (y_all >= bins[i]) & (y_all < bins[i+1])
        if mask.sum() == 0: continue
        pred_b = oof_v8[mask]; true_b = y_all[mask]
        mae_b = np.abs(pred_b - true_b).mean()
        bias_b = (pred_b - true_b).mean()
        print(f"[{bins[i]:4d}-{bins[i+1]:4d}]: N={mask.sum():6d}, bias={bias_b:+.1f}, MAE={mae_b:.2f}, max_pred={pred_b.max():.1f}")
    print(f"V7 test max={np.load('./submission_output_v7_tree/test_v7.npy').max():.2f}")
    print(f"V11 test max={test_v8.max():.2f}")

    # Test 예측 정렬
    te_df_reset = te_df.reset_index(drop=True)
    id_map = {row["ID"]: idx for idx, row in te_df_reset.iterrows()}
    pred_ordered = np.array([test_v8[id_map[rid]] for rid in sample["ID"]])

    sub = sample.copy()
    sub["avg_delay_minutes_next_30m"] = pred_ordered.clip(0)
    sub.to_csv(OUTPUT_DIR / "submission_v11.csv", index=False)

    # 3-model blend 탐색 (V8 + LSTM + Trans)
    # V10 + 기존 모델 앙상블 탐색
    oof_v10 = oof_v8  # 동일 변수명 사용
    blend_candidates = {}
    if Path("./submission_output_lstm_zscore/oof_predictions.npy").exists():
        blend_candidates["LSTM"] = np.load("./submission_output_lstm_zscore/oof_predictions.npy")
    if Path("./submission_output_transformer_v1/oof_predictions.npy").exists():
        blend_candidates["Trans"] = np.load("./submission_output_transformer_v1/oof_predictions.npy")

    if blend_candidates:
        best_bl, best_bw = 1e9, None
        for wv in np.arange(0.30, 0.65, 0.05):
            for wl in np.arange(0.10, 0.35, 0.05):
                wt = round(1.0-wv-wl, 2)
                if wt < 0.05 or wt > 0.50: continue
                blend = wv*oof_v10
                for name, w in zip(blend_candidates.keys(), [wl, wt]):
                    blend = blend + w*blend_candidates[name]
                cv = np.mean(np.abs(blend - y_raw))
                if cv < best_bl:
                    best_bl, best_bw = cv, {"V10": wv, **dict(zip(blend_candidates.keys(), [wl, wt]))}
        if best_bw:
            print(f"\nBest V10+blend: {best_bw} = {best_bl:.4f}")

    json.dump({
        "cv": float(cv_v8), "fold_cv": float(np.mean(fold_maes)),
        "features": len(feat_cols), "optimal_log_weight": float(best_lw),
        "test_max": float(test_v8.max()),
        "changes": ["v10_base_features", "sample_weighting_50x_extreme",
                    "forward_looking_pack_sat", "danger_score_next3", "trajectory_features"]
    }, open(OUTPUT_DIR / "summary.json", "w"), indent=2)
    print(f"Elapsed: {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
