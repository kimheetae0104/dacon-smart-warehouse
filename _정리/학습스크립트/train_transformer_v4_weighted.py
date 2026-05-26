"""
Transformer V4: sqrt 변환 + Pack Bottleneck 특성 + 가중 MAE
=============================================================
V3 문제 분석:
  - log1p 공간 MAE 최적화 → 기하평균 예측 → 극단값 하향편향
  - pack_station_count 4.64(극단) vs 11.55(정상) → 6배 차이 (미반영)
  - order_per_station_max ↔ max_delay 상관: 0.571 → 최강 예측 변수

개선:
1. sqrt 변환 (log1p 대신): y_sqrt = sqrt(y_raw)
   - 수학적으로 더 올바름: sqrt 공간 MAE 최소화 ≈ 원시공간 MAE에 더 가까운 최적점
   - 오버플로우 없음: sqrt(715) = 26.7 (log1p(715) = 6.57)
   - 극단값에 대한 gradient가 log1p보다 훨씬 강함
2. Pack Bottleneck 특성 추가 (핵심!)
   - order_per_station_sq: 비선형 포장 부하
   - pack_overload, pack_severe_overload, pack_critical
   - pack_load_cumsum, pack_near_full_steps
   - 시나리오 수준 max/q99: order_per_station__sc_max, pack_util__sc_q99
3. 기존 V3 + lag-2, lag-3 + EMA cross
4. 안전한 역변환: max(0, pred)^2
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
import math, json, time
from pathlib import Path

DATA_DIR   = Path("./open (1)")
OUTPUT_DIR = Path("./submission_output_transformer_v4_sqrt")
OUTPUT_DIR.mkdir(exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")

# sqrt 변환 사용
USE_SQRT = True  # True: sqrt transform, False: log1p
SQRT_MAX = 26.8  # sqrt(715.86)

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
    "robot_active","battery_mean","charge_queue_length","fault_count_15m","robot_charging",
]

# 극단값 threshold (log1p(715) ≈ 6.57)
LOG_MAX = math.log1p(715.86)
WEIGHT_GAMMA = 3.0   # 극단값에 (1 + 3.0) = 4x 가중치


def build_layout_embedding(train_df, layout_df):
    layout_target = train_df.groupby("layout_id")["avg_delay_minutes_next_30m"].agg(
        layout_target_mean="mean",
        layout_target_q90=lambda x: x.quantile(0.90),
        layout_target_max="max"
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
    knn = NearestNeighbors(n_neighbors=min(5, len(train_lf)), metric="euclidean")
    knn.fit(X_tr_l)
    X_all_l = scaler.transform(layout_feats[layout_feat_cols].values)
    dists, idxs = knn.kneighbors(X_all_l)
    stat_cols = ["layout_target_mean","layout_target_q90","layout_target_max"]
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

    # 기본 lag/diff/lead 특성
    for col in SEQ_COLS:
        if col not in df.columns: continue
        g = grp[col]; lag1 = g.shift(1).fillna(0)
        df[f"{col}__lag1"]  = lag1
        df[f"{col}__diff1"] = df[col] - lag1
        df[f"{col}__lead1"] = g.shift(-1).fillna(0)
        df[f"{col}__lag2"]  = g.shift(2).fillna(0)
        df[f"{col}__lag3"]  = g.shift(3).fillna(0)

    # 지수이동평균
    for col in EXP_COLS:
        if col not in df.columns: continue
        df[f"{col}__expmean"] = (grp[col].shift(1).fillna(0)
                                 .transform(lambda x: x.ewm(alpha=0.3, adjust=False).mean()))
        df[f"{col}__delta_expmean"] = df[col] - df[f"{col}__expmean"]
        # 빠른 EMA (alpha=0.6)
        df[f"{col}__fast_ema"] = (grp[col].shift(1).fillna(0)
                                  .transform(lambda x: x.ewm(alpha=0.6, adjust=False).mean()))
        df[f"{col}__ema_cross"] = df[f"{col}__expmean"] - df[f"{col}__fast_ema"]

    # 기본 비율 특성
    if "charger_count" in df.columns:
        df["charger_util"]       = df["robot_charging"] / df["charger_count"].clip(lower=1)
        df["charge_queue_ratio"] = df["charge_queue_length"] / df["charger_count"].clip(lower=1)
        df["charger_excess"]     = (df["charge_queue_length"] - df["charger_count"]).clip(lower=0)
        # 충전 포화도 (비선형)
        df["charge_saturation"]  = df["charge_queue_ratio"].clip(0, 2) ** 2
        df["charge_overflow"]    = (df["charge_queue_ratio"] - 1.0).clip(lower=0) ** 2

    if "robot_total" in df.columns:
        df["robot_util"]       = df["robot_active"] / df["robot_total"].clip(lower=1)
        df["robot_idle_ratio"] = df["robot_idle"] / df["robot_total"].clip(lower=1)
        df["area_per_robot"]   = df["floor_area_sqm"] / df["robot_total"].clip(lower=1)

    # ── Pack Bottleneck 핵심 특성 (분석에서 발견: 상관 0.571 with max_delay) ──
    if "pack_station_count" in df.columns:
        df["order_per_station"]         = df["order_inflow_15m"] / df["pack_station_count"].clip(lower=1)
        df["order_per_station_sq"]      = df["order_per_station"] ** 2
        df["pack_overload"]             = (df["order_per_station"] - 15.0).clip(lower=0)
        df["pack_severe_overload"]      = (df["order_per_station"] - 30.0).clip(lower=0)
        df["pack_critical"]             = (df["order_per_station"] - 50.0).clip(lower=0)
        df["pack_load_cumsum"]          = grp["order_per_station"].cumsum()
        df["pack_load_cummax"]          = grp["order_per_station"].transform(lambda x: x.expanding().max())
        df["pack_load_roll3"]           = grp["order_per_station"].transform(
            lambda x: x.rolling(3, min_periods=1).mean())
        df["pack_overload_steps"]       = grp["pack_overload"].transform(lambda x: (x > 0).cumsum())
        df["pack_severe_steps"]         = grp["pack_severe_overload"].transform(lambda x: (x > 0).cumsum())

    if "pack_utilization" in df.columns:
        df["pack_near_full"]            = (df["pack_utilization"] > 0.85).astype(float)
        df["pack_near_full_steps"]      = grp["pack_near_full"].transform("cumsum")
        df["pack_util_cummax"]          = grp["pack_utilization"].transform(lambda x: x.expanding().max())
        if "order_per_station" in df.columns:
            df["pack_util_x_order"]     = df["pack_utilization"] * df["order_per_station"]
        # ── 대기행렬 이론: ρ/(1-ρ) 포화 지수 (M/M/c queue) ──
        # pack_util → 1이면 포화 → delay 폭발 (비선형)
        df["pack_saturation"]           = (1.0 / (1.0 - df["pack_utilization"].clip(0, 0.999))).clip(upper=200)
        df["pack_saturation_cumsum"]    = grp["pack_saturation"].cumsum()
        df["pack_saturation_cummax"]    = grp["pack_saturation"].transform(lambda x: x.expanding().max())
        # 극단 포화 (>50): 폭발적 대기행렬
        df["pack_sat_extreme"]          = (df["pack_saturation"] > 50).astype(float)
        df["pack_sat_extreme_cumsum"]   = grp["pack_sat_extreme"].cumsum()

    if "order_inflow_15m" in df.columns and "robot_active" in df.columns:
        eff = df["robot_active"] * (1 - df["congestion_score"].clip(0,100)/100)
        df["eff_cap"]   = eff
        df["queue_est"] = (grp["order_inflow_15m"].cumsum() - grp["eff_cap"].cumsum()).clip(lower=0)
        df["load_rt"]   = df["order_inflow_15m"] / eff.clip(lower=0.1)
        if "robot_total" in df.columns:
            df["queue_per_robot"] = df["queue_est"] / df["robot_total"].clip(lower=1)

    if "battery_mean" in df.columns:
        df["battery_below_44"]  = (44.0 - df["battery_mean"]).clip(lower=0)
        df["battery_below_30"]  = (30.0 - df["battery_mean"]).clip(lower=0)  # 새 임계값
        df["battery_below_20"]  = (20.0 - df["battery_mean"]).clip(lower=0)  # 위험 임계값
        df["battery_velocity"]  = (df["battery_mean"] - grp["battery_mean"].shift(1).fillna(
            df["battery_mean"])) / 1.0
        df["battery_vel_roll3"] = grp["battery_velocity"].transform(
            lambda x: x.rolling(3, min_periods=1).mean())
        if "charger_count" in df.columns:
            df["robot_crisis"]    = df["battery_below_44"] * df["charge_queue_ratio"].fillna(0)
            df["crisis_x_order"]  = df["robot_crisis"] * df["order_inflow_15m"]
            # 심각한 위기: 배터리 < 30 AND 충전 대기 과포화
            df["severe_crisis"]   = df["battery_below_30"] * df["charge_overflow"].fillna(0)
            df["max_robot_crisis"] = grp["robot_crisis"].transform("max")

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

    if "fault_count_15m" in df.columns:
        df["fault_cumsum"] = grp["fault_count_15m"].cumsum()
        # 가중 누적 장애 (최근 장애에 더 높은 가중치)
        df["fault_weighted_cumsum"] = grp["fault_count_15m"].transform(
            lambda x: x.ewm(alpha=0.4, adjust=False).mean().cumsum())

    if "congestion_score" in df.columns:
        df["congestion_cummax"] = grp["congestion_score"].transform(lambda x: x.expanding().max())
        df["congestion_trend"]  = df["congestion_score"] - grp["congestion_score"].shift(3).fillna(0)
        # 지속적 높은 혼잡: 최근 3 스텝 평균
        df["congestion_roll3"]  = grp["congestion_score"].transform(
            lambda x: x.rolling(3, min_periods=1).mean())
        df["congestion_accel"]  = df["congestion_score"] - grp["congestion_score"].shift(2).fillna(0)

    if "order_inflow_15m" in df.columns:
        df["order_inflow__cumsum"] = grp["order_inflow_15m"].cumsum()
        # 주문 스파이크: 현재 vs 시나리오 평균 대비
        df["order_spike"]  = grp["order_inflow_15m"].transform(
            lambda x: x / (x.expanding().mean() + 1e-6) - 1.0)
        df["order_roll3"]  = grp["order_inflow_15m"].transform(
            lambda x: x.rolling(3, min_periods=1).mean())

    # V8 tree에서 가져온 캐스케이드 실패 특성
    if all(c in df.columns for c in ["charge_overflow","order_spike"]):
        df["cascade_risk"] = df["charge_overflow"] * df["order_spike"].clip(lower=0)
    if all(c in df.columns for c in ["battery_below_44","charge_queue_ratio"]):
        df["battery_charge_trap"] = df["battery_below_44"] * (
            df["charge_queue_ratio"].clip(lower=1) - 1.0).clip(lower=0)

    # 시나리오 수준 집계 특성 (전체 25스텝 사용 가능 — test도 25스텝 전체 관측)
    extra_cols = ["charger_util","robot_util","order_per_station","load_rt","fault_per_robot",
                  "order_per_station_sq","pack_overload","pack_severe_overload",
                  "pack_critical","pack_util_x_order","pack_saturation"]
    for col in SEQ_COLS + extra_cols:
        if col not in df.columns: continue
        df[f"{col}__sm"]   = grp[col].transform("mean")
        df[f"{col}__smax"] = grp[col].transform("max")
        df[f"{col}__sstd"] = grp[col].transform("std").fillna(0)
        df[f"{col}__smin"] = grp[col].transform("min")
        df[f"{col}__s90"]  = grp[col].transform(lambda x: x.quantile(0.9))
        df[f"{col}__s99"]  = grp[col].transform(lambda x: x.quantile(0.99))

    # Layout embedding 교호작용
    if "nn_layout_target_mean" in df.columns:
        df["prior_x_timefrac"] = df["nn_layout_target_mean"] * df["time_frac"]
        if "congestion_score" in df.columns:
            df["prior_x_congestion"] = df["nn_layout_target_mean"] * df["congestion_score"] / 100
        if "fault_count_15m" in df.columns:
            df["prior_x_fault"] = df["nn_layout_target_mean"] * df["fault_count_15m"]
        if "load_rt" in df.columns:
            df["prior_x_loadrt"] = df["nn_layout_target_mean"] * df["load_rt"].clip(0, 10)

    if "layout_type" in df.columns:
        cats = sorted(layout_df["layout_type"].dropna().astype(str).unique())
        dum  = pd.get_dummies(pd.Categorical(df["layout_type"].astype(str), categories=cats),
                              prefix="lt", dummy_na=False).astype(np.float32)
        df = pd.concat([df, dum], axis=1)
    return df


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=25, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))
    def forward(self, x):
        return self.dropout(x + self.pe[:, :x.size(1)])


class WarehouseTransformerV4(nn.Module):
    def __init__(self, D, d_model=256, nhead=8, num_layers=4, ffn_dim=512, drop=0.1):
        super().__init__()
        self.input_proj  = nn.Linear(D, d_model)
        self.pos_enc     = PositionalEncoding(d_model, max_len=25, dropout=drop)
        encoder_layer    = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=ffn_dim,
            dropout=drop, batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        # 더 큰 head
        self.head = nn.Sequential(
            nn.Linear(d_model, 256), nn.GELU(), nn.Dropout(drop),
            nn.Linear(256, 128), nn.GELU(), nn.Dropout(drop),
            nn.Linear(128, 64), nn.GELU(), nn.Dropout(drop * 0.5),
            nn.Linear(64, 1))
    def forward(self, x):
        x = self.input_proj(x)
        x = self.pos_enc(x)
        x = self.transformer(x)
        return self.head(x).squeeze(-1)


class ScenDS(Dataset):
    def __init__(self, X, y_trans, y_weight):
        self.X        = torch.FloatTensor(X)
        self.y_trans  = torch.FloatTensor(y_trans)
        self.y_weight = torch.FloatTensor(y_weight)
    def __len__(self): return len(self.X)
    def __getitem__(self, i): return self.X[i], self.y_trans[i], self.y_weight[i]


def transform_target(y_raw):
    """sqrt 변환: 더 균형잡힌 gradient, 오버플로우 없음"""
    return np.sqrt(y_raw.clip(0))


def inverse_transform(y_trans):
    """sqrt 역변환: pred^2 (음수 클립)"""
    return np.clip(y_trans, 0, None) ** 2


def weighted_mae_loss(pred, y_trans, weight):
    """가중 MAE in sqrt 공간"""
    return torch.mean(torch.abs(pred - y_trans) * weight)


def train_model(X_tr, y_tr_trans, w_tr, X_va, y_va_raw, D, seed,
                epochs=150, bs=64, patience=35, model_path=None):
    """sqrt 변환 타겟 + 가중 MAE 손실"""
    torch.manual_seed(seed)
    ds = ScenDS(X_tr, y_tr_trans, w_tr)
    ld_tr = DataLoader(ds, batch_size=bs, shuffle=True)
    model = WarehouseTransformerV4(D).to(DEVICE)
    opt   = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        opt, T_0=40, T_mult=2, eta_min=1e-5)
    best_mae, no_imp = 1e9, 0
    best_oof = None
    for ep in range(epochs):
        model.train()
        for xb, yb, wb in ld_tr:
            xb, yb, wb = xb.to(DEVICE), yb.to(DEVICE), wb.to(DEVICE)
            opt.zero_grad()
            loss = weighted_mae_loss(model(xb), yb, wb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        model.eval()
        preds_trans = []
        with torch.no_grad():
            for i in range(0, len(X_va), 256):
                xb = torch.FloatTensor(X_va[i:i+256]).to(DEVICE)
                preds_trans.append(model(xb).cpu().numpy())
        # 안전한 역변환: pred^2 (no overflow!)
        preds_raw = inverse_transform(np.concatenate(preds_trans, 0))
        mae = np.mean(np.abs(preds_raw - y_va_raw))
        if mae < best_mae:
            best_mae, no_imp = mae, 0
            best_oof = preds_raw.copy()
            if model_path: torch.save(model.state_dict(), model_path)
        else:
            no_imp += 1
            if no_imp >= patience: break
        if ep % 20 == 0:
            max_p = preds_raw.max()
            print(f"    ep {ep:3d}: mae={mae:.3f}  best={best_mae:.3f}  max_pred={max_p:.1f}")
    if model_path and Path(model_path).exists():
        model.load_state_dict(torch.load(model_path))
    return best_mae, best_oof, model


def predict(model, X, bs=256):
    model.eval()
    preds_trans = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            xb = torch.FloatTensor(X[i:i+bs]).to(DEVICE)
            preds_trans.append(model(xb).cpu().numpy())
    return inverse_transform(np.concatenate(preds_trans, 0))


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

    T = 25
    X_all  = tr_df[feat_cols].values.astype(np.float32).reshape(len(train_df)//T, T, -1)
    y_all  = tr_df["avg_delay_minutes_next_30m"].values.astype(np.float32).reshape(-1, T)
    X_test = te_df[feat_cols].values.astype(np.float32).reshape(len(test_df)//T, T, -1)
    test_scen_ids = te_df.iloc[::T]["scenario_id"].values

    D = X_all.shape[2]
    print(f"Train: {X_all.shape} | D={D}")

    # sqrt 변환 + 가중치 계산
    y_trans = transform_target(y_all)  # sqrt(y)
    print(f"sqrt target: mean={y_trans.mean():.3f}, std={y_trans.std():.3f}, max={y_trans.max():.3f}")

    # 가중치: sqrt 공간에서 극단값에 더 높은 가중치
    # y_trans_norm = y_trans / SQRT_MAX (0~1 범위)
    # weight = 1.0 + WEIGHT_GAMMA * y_trans_norm → y=715이면 4.0, y=0이면 1.0
    y_weight = 1.0 + WEIGHT_GAMMA * (y_trans / SQRT_MAX)
    print(f"Sample weights: min={y_weight.min():.2f}, mean={y_weight.mean():.2f}, max={y_weight.max():.2f}")

    scen_ids = tr_df.groupby("scenario_id")["scenario_id"].first().values
    gkf      = GroupKFold(n_splits=5)
    scen_idx = np.arange(len(X_all))

    oof_all = np.zeros_like(y_all)
    test_preds_all = []
    SEEDS = [42, 123, 777]

    for fold, (tr_s, va_s) in enumerate(gkf.split(scen_idx, y_all[:,0], scen_ids)):
        print(f"\n=== Fold {fold+1}/5 ===")
        mu  = X_all[tr_s].mean(axis=(0,1), keepdims=True)
        sig = X_all[tr_s].std(axis=(0,1), keepdims=True) + 1e-8
        X_tr_n = (X_all[tr_s] - mu) / sig
        X_va_n = (X_all[va_s] - mu) / sig
        X_te_n = (X_test - mu) / sig
        y_tr_trans = y_trans[tr_s]
        y_w_tr     = y_weight[tr_s]
        y_va_raw   = y_all[va_s]
        fold_oof   = np.zeros_like(y_va_raw)
        fold_test  = np.zeros((len(X_test), T))

        for seed in SEEDS:
            mp = OUTPUT_DIR / f"model_fold{fold}_seed{seed}.pt"
            best_mae, best_oof, model = train_model(
                X_tr_n, y_tr_trans, y_w_tr, X_va_n, y_va_raw, D, seed, model_path=mp)
            fold_oof  += best_oof / len(SEEDS)
            fold_test += predict(model, X_te_n) / len(SEEDS)
            print(f"    Seed {seed}: CV={best_mae:.4f}")

        fold_mae = np.mean(np.abs(fold_oof - y_va_raw))
        print(f"  Fold {fold+1} ensemble CV = {fold_mae:.4f}")
        oof_all[va_s]  = fold_oof
        test_preds_all.append(fold_test)

    overall_mae = np.mean(np.abs(oof_all.flatten() - y_all.flatten()))
    print(f"\n=== Transformer V4 (sqrt+pack) CV: {overall_mae:.4f} ===")
    final = np.mean(test_preds_all, axis=0)
    print(f"Test max: {final.max():.2f}, mean: {final.mean():.2f}")
    print(f"Elapsed: {(time.time()-t0)/60:.1f} min")

    np.save(OUTPUT_DIR / "oof_predictions.npy", oof_all.flatten())
    np.save(OUTPUT_DIR / "test_predictions.npy", final.flatten())

    # 편향 분석
    y_flat = y_all.flatten()
    oof_flat = oof_all.flatten()
    print("\n=== Bias Analysis ===")
    bins = [0, 5, 15, 30, 60, 100, 200, 800]
    for i in range(len(bins)-1):
        mask = (y_flat >= bins[i]) & (y_flat < bins[i+1])
        if mask.sum() == 0: continue
        pred = oof_flat[mask]; true = y_flat[mask]
        mae = np.abs(pred - true).mean(); bias = (pred - true).mean()
        print(f"[{bins[i]:4d}-{bins[i+1]:4d}]: N={mask.sum():6d}, bias={bias:+.1f}, MAE={mae:.2f}, max_pred={pred.max():.1f}")

    # 기존 모델과 비교
    try:
        v3_oof = np.load("./submission_output_transformer_v3_log/oof_predictions.npy")
        v7_oof = np.load("./submission_output_v7_tree/oof_v7.npy")
        lstm_oof = np.load("./submission_output_lstm_zscore/oof_predictions.npy")
        tv1_oof = np.load("./submission_output_transformer_v1/oof_predictions.npy")
        print(f"\n=== 비교 ===")
        print(f"V3 log1p CV: {np.abs(v3_oof - y_flat).mean():.4f}")
        print(f"V4 sqrt+pack CV: {overall_mae:.4f}")
        print(f"V4 weighted CV: {overall_mae:.4f}")

        # 5-model 블렌드 탐색
        print("\n=== 5-model Blend Search ===")
        best_cv, best_w = 1e9, None
        for wv7 in np.arange(0.20, 0.50, 0.05):
            for wl in np.arange(0.05, 0.25, 0.05):
                for wt1 in np.arange(0.05, 0.25, 0.05):
                    for wt3 in np.arange(0.05, 0.35, 0.05):
                        wt4 = round(1.0 - wv7 - wl - wt1 - wt3, 2)
                        if wt4 < 0.05 or wt4 > 0.35: continue
                        blend = wv7*v7_oof + wl*lstm_oof + wt1*tv1_oof + wt3*v3_oof + wt4*oof_flat
                        cv = np.abs(blend - y_flat).mean()
                        if cv < best_cv:
                            best_cv, best_w = cv, (wv7, wl, wt1, wt3, wt4)
        if best_w:
            print(f"Best 5-model blend: V7×{best_w[0]:.2f}+LSTM×{best_w[1]:.2f}+TV1×{best_w[2]:.2f}+TV3×{best_w[3]:.2f}+TV4×{best_w[4]:.2f} = {best_cv:.4f}")
    except FileNotFoundError:
        pass

    # 제출 파일
    te_df2     = te_df[["ID","scenario_id","time_idx"]].copy()
    id_to_scen = dict(zip(te_df2["ID"], te_df2["scenario_id"]))
    id_to_ti   = dict(zip(te_df2["ID"], te_df2["time_idx"]))
    scen_to_i  = {s: i for i, s in enumerate(test_scen_ids)}

    preds_flat = np.array([
        final[scen_to_i[id_to_scen[rid]], int(id_to_ti[rid])]
        for rid in sample["ID"]
    ])
    sub = sample.copy()
    sub["avg_delay_minutes_next_30m"] = preds_flat.clip(0)
    sub.to_csv(OUTPUT_DIR / "submission.csv", index=False)
    print(f"\nTest: mean={preds_flat.mean():.2f} max={preds_flat.max():.2f}")
    print(f"Submission saved: {OUTPUT_DIR / 'submission.csv'}")

    json.dump({
        "cv_mae": float(overall_mae), "D": D, "seeds": SEEDS,
        "architecture": "Transformer_v4_weighted",
        "target_transform": "sqrt",
        "weight_gamma": WEIGHT_GAMMA,
        "sqrt_max": SQRT_MAX,
        "d_model": 256, "nhead": 8, "num_layers": 4,
    }, open(OUTPUT_DIR / "summary.json", "w"), indent=2)


if __name__ == "__main__":
    main()
