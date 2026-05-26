"""
Smart Warehouse - Transformer Seq2Seq
25-step sequence → per-step delay prediction
Self-attention over time axis (T=25), then MLP head
"""
import warnings; warnings.filterwarnings('ignore')
import math
import numpy as np, pandas as pd, torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import KFold
import json, time
from pathlib import Path

DATA_DIR   = Path("./open (1)")
OUTPUT_DIR = Path("./submission_output_transformer")
OUTPUT_DIR.mkdir(exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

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

    if {"robot_active", "robot_idle", "robot_charging"}.issubset(df.columns):
        robs = (df["robot_active"] + df["robot_idle"] + df["robot_charging"]).clip(lower=1)
        df["robot_active_share"] = df["robot_active"] / robs
    if {"order_inflow_15m", "robot_active"}.issubset(df.columns):
        df["inflow_per_robot"] = df["order_inflow_15m"] / df["robot_active"].clip(lower=1)
    if {"robot_charging", "charge_queue_length", "charger_count"}.issubset(df.columns):
        df["charge_pressure"] = (
            df["robot_charging"] + df["charge_queue_length"]
        ) / df["charger_count"].clip(lower=1)

    num_cols = [c for c in df.select_dtypes(include="number").columns
                if c not in {"avg_delay_minutes_next_30m","__n__"}]
    for c in num_cols:
        if df[c].isna().any():
            df[c] = df[c].fillna(df[c].median())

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


class ScenDS(Dataset):
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
    def __len__(self): return len(self.X)
    def __getitem__(self, i): return self.X[i], self.y[i]


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=25):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).float().unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[:d_model//2])
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, T, d_model)

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class TransformerSeq(nn.Module):
    def __init__(self, D, d_model=128, nhead=4, num_layers=3, drop=0.10):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(D, d_model),
            nn.LayerNorm(d_model),
        )
        self.pos = PositionalEncoding(d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=drop,
            batch_first=True,
            norm_first=True,   # pre-norm for stability
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.head = nn.Sequential(
            nn.Linear(d_model, 64), nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(64, 1))

    def forward(self, x):
        x = self.pos(self.proj(x))   # (B, T, d_model)
        h = self.encoder(x)           # (B, T, d_model)
        return self.head(h).squeeze(-1)   # (B, T)


def train_model(X_tr, y_log_tr, X_va, y_log_va, D, seed=42,
                epochs=150, bs=64, patience=25, model_path=None):
    torch.manual_seed(seed)
    np.random.seed(seed)

    ld_tr = DataLoader(ScenDS(X_tr, y_log_tr), batch_size=bs, shuffle=True, drop_last=False)
    ld_va = DataLoader(ScenDS(X_va, y_log_va), batch_size=bs, shuffle=False)

    model = TransformerSeq(D).to(DEVICE)
    opt   = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    best_mae, no_imp = 1e9, 0
    best_oof = None
    for ep in range(epochs):
        model.train()
        for xb, yb in ld_tr:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = torch.mean(torch.abs(model(xb) - yb))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        oof_log = []
        with torch.no_grad():
            for xb, _ in ld_va:
                oof_log.append(model(xb.to(DEVICE)).cpu().numpy())
        oof_log = np.concatenate(oof_log, 0)
        oof_orig = np.expm1(oof_log).clip(0, None)
        mae = np.mean(np.abs(oof_orig - np.expm1(y_log_va)))

        if mae < best_mae:
            best_mae, no_imp = mae, 0
            best_oof = oof_orig.copy()
            if model_path:
                torch.save(model.state_dict(), model_path)
        else:
            no_imp += 1
            if no_imp >= patience: break

        if ep % 25 == 0:
            print(f"    ep {ep:3d}: mae={mae:.3f}  best={best_mae:.3f}")

    if model_path:
        model.load_state_dict(torch.load(model_path))
    return best_mae, best_oof, model


def predict(model, X_te_n, bs=256):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X_te_n), bs):
            xb = torch.FloatTensor(X_te_n[i:i+bs]).to(DEVICE)
            preds.append(model(xb).cpu().numpy())
    return np.expm1(np.concatenate(preds, 0)).clip(0, None)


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

    kf   = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_all = np.zeros_like(y_all)
    test_preds_folds = []

    for fold, (tr, va) in enumerate(kf.split(X_all)):
        print(f"\n=== Fold {fold+1}/5 ===")
        mu  = X_all[tr].mean(axis=(0,1), keepdims=True)
        sig = X_all[tr].std( axis=(0,1), keepdims=True) + 1e-8

        X_tr_n = (X_all[tr]  - mu) / sig
        X_va_n = (X_all[va]  - mu) / sig
        X_te_n = (X_test     - mu) / sig

        y_log_tr = np.log1p(y_all[tr].clip(0, None))
        y_log_va = np.log1p(y_all[va].clip(0, None))

        mp = OUTPUT_DIR / f"model_fold{fold}.pt"
        best_mae, best_oof, model = train_model(
            X_tr_n, y_log_tr, X_va_n, y_log_va, D,
            seed=42 + fold * 7, model_path=mp)

        oof_all[va] = best_oof
        test_preds_folds.append(predict(model, X_te_n))

        cv = np.mean(np.abs(best_oof - y_all[va]))
        print(f"  Fold {fold+1} CV MAE = {cv:.4f}  (best={best_mae:.4f})")

    overall_mae = np.mean(np.abs(oof_all.flatten() - y_all.flatten()))
    print(f"\n=== Overall CV MAE (Transformer): {overall_mae:.4f} ===")
    print(f"Elapsed: {(time.time()-t0)/60:.1f} min")

    final = np.mean(test_preds_folds, axis=0)

    te_df2 = te_df[["ID","scenario_id","time_idx"]].copy()
    id_to_scen = dict(zip(te_df2["ID"], te_df2["scenario_id"]))
    id_to_ti   = dict(zip(te_df2["ID"], te_df2["time_idx"]))
    scen_to_i  = {s: i for i, s in enumerate(test_scen_ids)}

    preds_flat = np.array([
        final[scen_to_i[id_to_scen[rid]], int(id_to_ti[rid])]
        for rid in sample["ID"]
    ])

    sub = sample.copy()
    sub["avg_delay_minutes_next_30m"] = preds_flat
    sub.to_csv(OUTPUT_DIR / "submission.csv", index=False)

    print(f"Predictions: mean={preds_flat.mean():.2f} std={preds_flat.std():.2f} max={preds_flat.max():.2f}")
    print(f"Saved → {OUTPUT_DIR}/submission.csv")
    json.dump({"cv_mae": float(overall_mae), "D": D},
              open(OUTPUT_DIR / "summary.json", "w"), indent=2)


if __name__ == "__main__":
    main()
