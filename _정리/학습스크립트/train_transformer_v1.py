"""
Transformer v1: BiLSTM을 Transformer Encoder로 대체
====================================================
왜 Transformer인가:
- BiLSTM은 순차적으로 처리 → 장거리 의존성 약함
- Transformer self-attention은 25 timestep 전체를 한번에 봄 → 더 풍부한 패턴 포착
- 예: timestep 5의 fault가 timestep 20에 미치는 영향

개선:
1. Transformer Encoder (multi-head attention + FFN)
2. Positional encoding (시간 위치 정보)
3. Z-score 타깃 정규화 (raw LSTM 실패 방지)
4. V7 피처셋 (물리 피처 + 상호작용 + 346개)
5. 3 seeds 앙상블 + 5-fold CV
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import GroupKFold
import math, json, time
from pathlib import Path

DATA_DIR   = Path("./open (1)")
OUTPUT_DIR = Path("./submission_output_transformer_v1")
OUTPUT_DIR.mkdir(exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")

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


def make_features(df, layout_df):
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
        g    = grp[col]
        lag1 = g.shift(1).fillna(0)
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
            df["robot_crisis"]    = df["battery_below_44"] * df["charge_queue_ratio"].fillna(0)
            df["crisis_x_order"]  = df["robot_crisis"] * df["order_inflow_15m"]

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

    # 누적 시나리오 피처
    if "fault_count_15m" in df.columns:
        df["fault_cumsum"]      = grp["fault_count_15m"].cumsum()
    if "congestion_score" in df.columns:
        df["congestion_cummax"] = grp["congestion_score"].transform(
            lambda x: x.expanding().max())
        df["congestion_trend"]  = df["congestion_score"] - grp["congestion_score"].shift(3).fillna(0)
    if "order_inflow_15m" in df.columns:
        df["order_inflow__cumsum"] = grp["order_inflow_15m"].cumsum()

    for col in SEQ_COLS + ["charger_util","robot_util","order_per_station","load_rt","fault_per_robot"]:
        if col not in df.columns: continue
        df[f"{col}__sm"]   = grp[col].transform("mean")
        df[f"{col}__smax"] = grp[col].transform("max")
        df[f"{col}__sstd"] = grp[col].transform("std").fillna(0)

    if "layout_type" in df.columns:
        cats = sorted(layout_df["layout_type"].dropna().astype(str).unique())
        dum  = pd.get_dummies(
            pd.Categorical(df["layout_type"].astype(str), categories=cats),
            prefix="lt", dummy_na=False).astype(np.float32)
        df = pd.concat([df, dum], axis=1)
    return df


def to_tensor(df, feat_cols, T=25):
    n = len(df)
    assert n % T == 0
    return df[feat_cols].fillna(0).values.astype(np.float32).reshape(n // T, T, -1)


def to_y(df, T=25):
    return df["avg_delay_minutes_next_30m"].values.astype(np.float32).reshape(-1, T)


# ─── Model ───────────────────────────────────────────────────────────────────

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=25, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))   # (1, max_len, d_model)

    def forward(self, x):
        return self.dropout(x + self.pe[:, :x.size(1)])


class WarehouseTransformer(nn.Module):
    """
    Input: (B, T, D)
    Output: (B, T) - per-timestep delay prediction
    """
    def __init__(self, D, d_model=256, nhead=8, num_layers=4, ffn_dim=512, drop=0.1):
        super().__init__()
        self.input_proj  = nn.Linear(D, d_model)
        self.pos_enc     = PositionalEncoding(d_model, max_len=25, dropout=drop)
        encoder_layer    = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=ffn_dim,
            dropout=drop, batch_first=True, norm_first=True)   # Pre-LN for stability
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.head        = nn.Sequential(
            nn.Linear(d_model, 128), nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(128, 64), nn.GELU(),
            nn.Dropout(drop * 0.5),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        x = self.input_proj(x)            # (B, T, d_model)
        x = self.pos_enc(x)
        x = self.transformer(x)           # (B, T, d_model)
        return self.head(x).squeeze(-1)   # (B, T)


class ScenDS(Dataset):
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
    def __len__(self): return len(self.X)
    def __getitem__(self, i): return self.X[i], self.y[i]


def train_model(X_tr, y_zs_tr, X_va, y_va_raw, y_mean, y_std, D, seed,
                epochs=150, bs=64, patience=25, model_path=None):
    torch.manual_seed(seed)
    ld_tr = DataLoader(ScenDS(X_tr, y_zs_tr), batch_size=bs, shuffle=True, drop_last=False)

    model = WarehouseTransformer(D).to(DEVICE)
    opt   = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        opt, T_0=40, T_mult=2, eta_min=1e-5)

    best_mae, no_imp = 1e9, 0
    best_oof = None
    for ep in range(epochs):
        model.train()
        for xb, yb in ld_tr:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            pred = model(xb)
            loss = torch.mean(torch.abs(pred - yb))
            loss.backward(); opt.step()
        sched.step()

        model.eval()
        preds_z = []
        with torch.no_grad():
            for i in range(0, len(X_va), bs):
                xb = torch.FloatTensor(X_va[i:i+bs]).to(DEVICE)
                preds_z.append(model(xb).cpu().numpy())
        preds_z   = np.concatenate(preds_z, 0)
        preds_raw = (preds_z * y_std + y_mean).clip(0)
        mae = np.mean(np.abs(preds_raw - y_va_raw))

        if mae < best_mae:
            best_mae, no_imp = mae, 0
            best_oof = preds_raw.copy()
            if model_path:
                torch.save(model.state_dict(), model_path)
        else:
            no_imp += 1
            if no_imp >= patience: break

        if ep % 20 == 0:
            print(f"    ep {ep:3d}: mae={mae:.3f}  best={best_mae:.3f}  lr={sched.get_last_lr()[0]:.2e}")

    if model_path and best_oof is not None:
        model.load_state_dict(torch.load(model_path))
    return best_mae, best_oof, model


def predict(model, X_te, y_mean, y_std, bs=256):
    model.eval()
    preds_z = []
    with torch.no_grad():
        for i in range(0, len(X_te), bs):
            xb = torch.FloatTensor(X_te[i:i+bs]).to(DEVICE)
            preds_z.append(model(xb).cpu().numpy())
    return (np.concatenate(preds_z, 0) * y_std + y_mean).clip(0)


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    t0 = time.time()
    print("Loading data...")
    train_df  = pd.read_csv(DATA_DIR / "train.csv")
    test_df   = pd.read_csv(DATA_DIR / "test.csv")
    layout_df = pd.read_csv(DATA_DIR / "layout_info.csv")
    sample    = pd.read_csv(DATA_DIR / "sample_submission.csv")

    print("Building features...")
    tr_df = make_features(train_df, layout_df)
    te_df = make_features(test_df,  layout_df)

    excl = {"ID","scenario_id","layout_id","avg_delay_minutes_next_30m","layout_type","__n__"}
    feat_cols = [c for c in tr_df.columns
                 if c not in excl and not pd.api.types.is_object_dtype(tr_df[c])]
    for col in feat_cols:
        if col not in te_df.columns:
            te_df[col] = 0.0

    T = 25
    X_all  = to_tensor(tr_df, feat_cols, T)
    y_all  = to_y(tr_df, T)
    X_test = to_tensor(te_df, feat_cols, T)
    test_scen_ids = te_df.iloc[::T]["scenario_id"].values

    D = X_all.shape[2]
    print(f"Train: {X_all.shape} | Test: {X_test.shape} | D={D}")

    y_mean_val = float(y_all.mean())
    y_std_val  = float(y_all.std())
    print(f"Target: mean={y_mean_val:.2f}, std={y_std_val:.2f}")
    y_zscore = (y_all - y_mean_val) / y_std_val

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
        X_te_n = (X_test       - mu) / sig

        y_zs_tr  = y_zscore[tr_s]
        y_va_raw = y_all[va_s]

        fold_oof  = np.zeros_like(y_va_raw)
        fold_test = np.zeros((len(X_test), T))

        for seed in SEEDS:
            mp = OUTPUT_DIR / f"model_fold{fold}_seed{seed}.pt"
            best_mae, best_oof, model = train_model(
                X_tr_n, y_zs_tr, X_va_n, y_va_raw,
                y_mean_val, y_std_val, D, seed, model_path=mp)
            fold_oof  += best_oof / len(SEEDS)
            fold_test += predict(model, X_te_n, y_mean_val, y_std_val) / len(SEEDS)
            print(f"    Seed {seed}: CV={best_mae:.4f}")

        fold_mae = np.mean(np.abs(fold_oof - y_va_raw))
        print(f"  Fold {fold+1} ensemble CV = {fold_mae:.4f}")

        oof_all[va_s]  = fold_oof
        test_preds_all.append(fold_test)

    overall_mae = np.mean(np.abs(oof_all.flatten() - y_all.flatten()))
    print(f"\n=== Transformer CV: {overall_mae:.4f} ===")
    print(f"Elapsed: {(time.time()-t0)/60:.1f} min")

    final = np.mean(test_preds_all, axis=0)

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
    print(f"Test: mean={preds_flat.mean():.2f} max={preds_flat.max():.2f}")

    json.dump({
        "cv_mae": float(overall_mae), "D": D, "seeds": SEEDS,
        "architecture": "Transformer",
        "d_model": 256, "nhead": 8, "num_layers": 4
    }, open(OUTPUT_DIR / "summary.json", "w"), indent=2)

    # V7 tree와 블렌드
    for tree_path in ["./submission_output_v7_tree/submission_v7.csv"]:
        if Path(tree_path).exists():
            tree_sub = pd.read_csv(tree_path)
            for w in [0.3, 0.4, 0.5]:
                blend = (1-w) * tree_sub["avg_delay_minutes_next_30m"].values + w * preds_flat
                sb = sample.copy()
                sb["avg_delay_minutes_next_30m"] = blend.clip(0)
                sb.to_csv(OUTPUT_DIR / f"transformer_tree_blend_{int(w*100)}.csv", index=False)
                print(f"Blend tree×{1-w:.1f}+transformer×{w:.1f}: mean={blend.mean():.2f} max={blend.max():.2f}")


if __name__ == "__main__":
    main()
