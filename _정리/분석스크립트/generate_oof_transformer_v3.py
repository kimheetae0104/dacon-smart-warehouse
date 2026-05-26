"""
Transformer v3 (log1p) OOF 재생성
==================================
저장된 모델 가중치로 OOF 예측 재생성
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, torch, torch.nn as nn
import math, json
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from pathlib import Path

DATA_DIR   = Path("./open (1)")
MODEL_DIR  = Path("./submission_output_transformer_v3_log")
DEVICE = "cpu"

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
    for col in SEQ_COLS:
        if col not in df.columns: continue
        g = grp[col]; lag1 = g.shift(1).fillna(0)
        df[f"{col}__lag1"]  = lag1
        df[f"{col}__diff1"] = df[col] - lag1
        df[f"{col}__lead1"] = g.shift(-1).fillna(0)
    for col in EXP_COLS:
        if col not in df.columns: continue
        df[f"{col}__expmean"] = (grp[col].shift(1).fillna(0)
                                 .transform(lambda x: x.ewm(alpha=0.3, adjust=False).mean()))
        df[f"{col}__delta_expmean"] = df[col] - df[f"{col}__expmean"]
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
        df["queue_est"] = (grp["order_inflow_15m"].cumsum() - grp["eff_cap"].cumsum()).clip(lower=0)
        df["load_rt"]   = df["order_inflow_15m"] / eff.clip(lower=0.1)
        if "robot_total" in df.columns:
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
    if "fault_count_15m" in df.columns:
        df["fault_cumsum"] = grp["fault_count_15m"].cumsum()
    if "congestion_score" in df.columns:
        df["congestion_cummax"] = grp["congestion_score"].transform(lambda x: x.expanding().max())
        df["congestion_trend"]  = df["congestion_score"] - grp["congestion_score"].shift(3).fillna(0)
    if "order_inflow_15m" in df.columns:
        df["order_inflow__cumsum"] = grp["order_inflow_15m"].cumsum()
    for col in SEQ_COLS + ["charger_util","robot_util","order_per_station","load_rt","fault_per_robot"]:
        if col not in df.columns: continue
        df[f"{col}__sm"]   = grp[col].transform("mean")
        df[f"{col}__smax"] = grp[col].transform("max")
        df[f"{col}__sstd"] = grp[col].transform("std").fillna(0)
    if "nn_layout_target_mean" in df.columns:
        df["prior_x_timefrac"] = df["nn_layout_target_mean"] * df["time_frac"]
        if "congestion_score" in df.columns:
            df["prior_x_congestion"] = df["nn_layout_target_mean"] * df["congestion_score"] / 100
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


class WarehouseTransformer(nn.Module):
    def __init__(self, D, d_model=256, nhead=8, num_layers=4, ffn_dim=512, drop=0.1):
        super().__init__()
        self.input_proj  = nn.Linear(D, d_model)
        self.pos_enc     = PositionalEncoding(d_model, max_len=25, dropout=drop)
        encoder_layer    = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=ffn_dim,
            dropout=drop, batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.head        = nn.Sequential(
            nn.Linear(d_model, 128), nn.GELU(), nn.Dropout(drop),
            nn.Linear(128, 64), nn.GELU(), nn.Dropout(drop * 0.5),
            nn.Linear(64, 1))
    def forward(self, x):
        x = self.input_proj(x); x = self.pos_enc(x); x = self.transformer(x)
        return self.head(x).squeeze(-1)


def predict_batch(model, X, bs=256):
    model.eval(); preds = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            xb = torch.FloatTensor(X[i:i+bs]).to(DEVICE)
            preds.append(model(xb).cpu().numpy())
    return np.expm1(np.concatenate(preds, 0)).clip(0)


def main():
    info = json.load(open(MODEL_DIR / "summary.json"))
    SEEDS = info["seeds"]
    print(f"Seeds: {SEEDS}, D={info['D']}")

    print("Loading data...")
    train_df  = pd.read_csv(DATA_DIR / "train.csv")
    test_df   = pd.read_csv(DATA_DIR / "test.csv")
    layout_df = pd.read_csv(DATA_DIR / "layout_info.csv")
    sample    = pd.read_csv(DATA_DIR / "sample_submission.csv")

    embed_df = build_layout_embedding(train_df, layout_df)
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

    scen_ids = tr_df.groupby("scenario_id")["scenario_id"].first().values
    gkf      = GroupKFold(n_splits=5)
    scen_idx = np.arange(len(X_all))

    oof_all = np.zeros_like(y_all)
    test_preds_all = []

    for fold, (tr_s, va_s) in enumerate(gkf.split(scen_idx, y_all[:,0], scen_ids)):
        print(f"\n=== Fold {fold+1}/5 ===")
        mu  = X_all[tr_s].mean(axis=(0,1), keepdims=True)
        sig = X_all[tr_s].std(axis=(0,1), keepdims=True) + 1e-8
        X_va_n = (X_all[va_s] - mu) / sig
        X_te_n = (X_test - mu) / sig

        fold_oof  = np.zeros_like(y_all[va_s])
        fold_test = np.zeros((len(X_test), T))

        for seed in SEEDS:
            mp = MODEL_DIR / f"model_fold{fold}_seed{seed}.pt"
            if not mp.exists(): print(f"  WARNING: {mp} not found"); continue
            model = WarehouseTransformer(D).to(DEVICE)
            model.load_state_dict(torch.load(mp, map_location=DEVICE))
            fold_oof  += predict_batch(model, X_va_n) / len(SEEDS)
            fold_test += predict_batch(model, X_te_n) / len(SEEDS)

        oof_all[va_s] = fold_oof
        test_preds_all.append(fold_test)
        print(f"  Fold {fold+1} OOF MAE: {np.mean(np.abs(fold_oof - y_all[va_s])):.4f}")

    cv = np.mean(np.abs(oof_all.flatten() - y_all.flatten()))
    print(f"\n=== Regenerated CV: {cv:.4f} ===")

    np.save(MODEL_DIR / "oof_predictions.npy", oof_all.flatten())
    final = np.mean(test_preds_all, axis=0)
    np.save(MODEL_DIR / "test_predictions.npy", final.flatten())

    te_df2    = te_df[["ID","scenario_id","time_idx"]].copy()
    id_to_scen = dict(zip(te_df2["ID"], te_df2["scenario_id"]))
    id_to_ti  = dict(zip(te_df2["ID"], te_df2["time_idx"]))
    scen_to_i = {s: i for i, s in enumerate(test_scen_ids)}
    preds_flat = np.array([
        final[scen_to_i[id_to_scen[rid]], int(id_to_ti[rid])] for rid in sample["ID"]
    ])
    print(f"Test: mean={preds_flat.mean():.2f} max={preds_flat.max():.2f}")


if __name__ == "__main__":
    main()
