"""
Quick single-fold test: compare log1p vs sqrt target transforms.
Runs fold 0 only, seed 42, 80 epochs max.
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import KFold
from pathlib import Path

DATA_DIR = Path("./open (1)")
DEVICE   = "cuda" if torch.cuda.is_available() else "cpu"

SEQ_COLS = [
    "order_inflow_15m","unique_sku_15m","robot_active","robot_idle",
    "robot_charging","battery_mean","battery_std","low_battery_ratio",
    "charge_queue_length","avg_charge_wait","congestion_score",
    "max_zone_density","blocked_path_15m","near_collision_15m",
    "fault_count_15m","avg_recovery_time","task_reassign_15m",
    "replenishment_overlap","pack_utilization","loading_dock_util",
    "staging_area_util","label_print_queue",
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
        g    = grp[col]; lag1 = g.shift(1).fillna(0)
        df[f"{col}__lag1"]  = lag1
        df[f"{col}__diff1"] = df[col] - lag1
        df[f"{col}__lead1"] = g.shift(-1).fillna(0)
    if "order_inflow_15m" in df.columns and "robot_active" in df.columns:
        eff = df["robot_active"] * (1 - df["congestion_score"].clip(0,100)/100)
        df["eff_cap"]   = eff
        df["cum_in"]    = grp["order_inflow_15m"].cumsum()
        df["cum_cap"]   = grp["eff_cap"].cumsum()
        df["queue_est"] = (df["cum_in"] - df["cum_cap"]).clip(lower=0)
        df["load_rt"]   = df["order_inflow_15m"] / eff.clip(lower=0.1)
    for col in SEQ_COLS:
        if col not in df.columns: continue
        df[f"{col}__sm"] = grp[col].transform("mean")
    if "layout_type" in df.columns:
        cats = sorted(layout_df["layout_type"].dropna().astype(str).unique())
        dum  = pd.get_dummies(
            pd.Categorical(df["layout_type"].astype(str), categories=cats),
            prefix="lt", dummy_na=False).astype(np.float32)
        df = pd.concat([df, dum], axis=1)
    return df


class ScenDS(Dataset):
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X); self.y = torch.FloatTensor(y)
    def __len__(self): return len(self.X)
    def __getitem__(self, i): return self.X[i], self.y[i]


class BiLSTM(nn.Module):
    def __init__(self, D, H=128, layers=2, drop=0.10):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(D, H), nn.LayerNorm(H))
        self.lstm = nn.LSTM(H, H, layers, bidirectional=True, batch_first=True,
                            dropout=drop if layers > 1 else 0.0)
        self.norm = nn.LayerNorm(H * 2)
        self.head = nn.Sequential(nn.Linear(H*2, 64), nn.GELU(),
                                  nn.Dropout(drop), nn.Linear(64, 1))
    def forward(self, x):
        x = self.proj(x); h, _ = self.lstm(x)
        return self.head(self.norm(h)).squeeze(-1)


def run_one(X_tr, y_tr_t, X_va, y_va_orig, D, transform, seed=42,
            epochs=80, bs=64, patience=20):
    torch.manual_seed(seed); np.random.seed(seed)
    ld_tr = DataLoader(ScenDS(X_tr, y_tr_t), batch_size=bs, shuffle=True)
    ld_va = DataLoader(ScenDS(X_va, np.zeros_like(y_va_orig)), batch_size=bs)
    model = BiLSTM(D).to(DEVICE)
    opt   = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    best_mae, no_imp = 1e9, 0
    for ep in range(epochs):
        model.train()
        for xb, yb in ld_tr:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            torch.mean(torch.abs(model(xb) - yb)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        model.eval()
        oof_t = []
        with torch.no_grad():
            for xb, _ in ld_va: oof_t.append(model(xb.to(DEVICE)).cpu().numpy())
        oof_t = np.concatenate(oof_t)
        # Inverse transform
        if transform == "log1p":
            oof_orig = np.expm1(oof_t).clip(0)
        else:  # sqrt
            oof_orig = (np.maximum(oof_t, 0))**2
        mae = np.mean(np.abs(oof_orig - y_va_orig))
        if mae < best_mae:
            best_mae, no_imp = mae, 0
            best_oof = oof_orig.copy()
        else:
            no_imp += 1
            if no_imp >= patience: break
        if ep % 20 == 0:
            print(f"  {transform} ep{ep:3d}: mae={mae:.3f}  best={best_mae:.3f}")
    print(f"  {transform}: FINAL best MAE = {best_mae:.4f}  max_pred={best_oof.max():.1f}")
    return best_mae, best_oof


def main():
    print("Loading data...")
    train_df  = pd.read_csv(DATA_DIR / "train.csv")
    layout_df = pd.read_csv(DATA_DIR / "layout_info.csv")
    tr_df = make_features(train_df, layout_df)

    excl = {"ID","scenario_id","layout_id","avg_delay_minutes_next_30m","layout_type","__n__"}
    feat_cols = [c for c in tr_df.columns
                 if c not in excl and not pd.api.types.is_object_dtype(tr_df[c])]
    T = 25
    X_all = tr_df[feat_cols].fillna(0).values.astype(np.float32).reshape(-1, T, len(feat_cols))
    y_all = tr_df["avg_delay_minutes_next_30m"].values.astype(np.float32).reshape(-1, T)
    D = X_all.shape[2]
    print(f"D={D}")

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    tr, va = next(iter(kf.split(X_all)))  # fold 0 only

    mu  = X_all[tr].mean(axis=(0,1), keepdims=True)
    sig = X_all[tr].std( axis=(0,1), keepdims=True) + 1e-8
    X_tr_n = (X_all[tr] - mu) / sig
    X_va_n = (X_all[va] - mu) / sig
    y_va   = y_all[va]

    print("\n--- log1p transform ---")
    y_tr_log = np.log1p(y_all[tr].clip(0))
    mae_log, oof_log = run_one(X_tr_n, y_tr_log, X_va_n, y_va, D, "log1p")

    print("\n--- sqrt transform ---")
    y_tr_sqrt = np.sqrt(y_all[tr].clip(0))
    mae_sqrt, oof_sqrt = run_one(X_tr_n, y_tr_sqrt, X_va_n, y_va, D, "sqrt")

    print(f"\nlog1p: MAE={mae_log:.4f}  max_pred={oof_log.max():.1f}")
    print(f"sqrt:  MAE={mae_sqrt:.4f}  max_pred={oof_sqrt.max():.1f}")
    print(f"Winner: {'log1p' if mae_log < mae_sqrt else 'sqrt'}")


if __name__ == "__main__":
    main()
