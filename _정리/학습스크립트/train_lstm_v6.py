"""
LSTM v6: H=256, 3 layers, strong extreme-value loss, lag2 + rolling features
목표: seen MAE 7.x, extreme value max > 150
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, torch, torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import KFold
import json, time
from pathlib import Path

DATA_DIR   = Path("./open (1)")
OUTPUT_DIR = Path("./submission_output_lstm_v6")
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

    # lag1, lag2, diff1, lead1
    for col in SEQ_COLS:
        if col not in df.columns: continue
        g = grp[col]
        lag1 = g.shift(1).fillna(0)
        lag2 = g.shift(2).fillna(0)
        df[f"{col}__lag1"]  = lag1
        df[f"{col}__lag2"]  = lag2
        df[f"{col}__diff1"] = df[col] - lag1
        df[f"{col}__lead1"] = g.shift(-1).fillna(0)

    # rolling (window=3, based on lag)
    for col in ["order_inflow_15m","robot_active","congestion_score",
                "charge_queue_length","fault_count_15m","pack_utilization"]:
        if col not in df.columns: continue
        lag_vals = grp[col].shift(1)
        df[f"{col}__roll3"]    = lag_vals.transform(lambda x: x.rolling(3, min_periods=1).mean())
        df[f"{col}__rollmax3"] = lag_vals.transform(lambda x: x.rolling(3, min_periods=1).max())

    # Queue dynamics
    if "order_inflow_15m" in df.columns and "robot_active" in df.columns:
        eff = df["robot_active"] * (1 - df["congestion_score"].clip(0,100)/100)
        df["eff_cap"]   = eff
        df["cum_in"]    = grp["order_inflow_15m"].cumsum()
        df["cum_cap"]   = grp["eff_cap"].cumsum()
        df["queue_est"] = (df["cum_in"] - df["cum_cap"]).clip(lower=0)
        df["load_rt"]   = df["order_inflow_15m"] / eff.clip(lower=0.1)

    # Threshold features
    if "battery_mean" in df.columns:
        df["battery_below_44"] = (44.0 - df["battery_mean"]).clip(lower=0)
    if "charge_queue_length" in df.columns and "robot_charging" in df.columns:
        df["charge_pressure"] = df["robot_charging"] + df["charge_queue_length"]
        df["charge_pressure_above"] = (df["charge_pressure"] - 1.5).clip(lower=0)

    # Scenario aggregates
    for col in SEQ_COLS:
        if col not in df.columns: continue
        df[f"{col}__sm"] = grp[col].transform("mean")

    # Layout type dummies
    if "layout_type" in df.columns:
        cats = sorted(layout_df["layout_type"].dropna().astype(str).unique())
        dum  = pd.get_dummies(
            pd.Categorical(df["layout_type"].astype(str), categories=cats),
            prefix="lt", dummy_na=False).astype(np.float32)
        df = pd.concat([df, dum], axis=1)

    return df


class BiLSTM(nn.Module):
    """H=256, 3 layers"""
    def __init__(self, D, H=256, layers=3, drop=0.15):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(D, H), nn.LayerNorm(H), nn.GELU())
        self.lstm = nn.LSTM(H, H, layers, bidirectional=True,
                            batch_first=True, dropout=drop if layers > 1 else 0.0)
        self.norm = nn.LayerNorm(H * 2)
        self.head = nn.Sequential(
            nn.Linear(H*2, 128), nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(128, 32), nn.GELU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        x = self.proj(x)
        h, _ = self.lstm(x)
        return self.head(self.norm(h)).squeeze(-1)


def extreme_weighted_mae(pred, target):
    """
    pb102 스타일 적절한 가중: 극단값에 적당히 높은 가중
    """
    with torch.no_grad():
        q90 = torch.quantile(target, 0.90)
        q95 = torch.quantile(target, 0.95)
        q99 = torch.quantile(target, 0.99)
        mean_t = target.mean().clamp(min=1.0)

    # Base: proportional to target value
    w = (target + 1.0) / (mean_t + 1.0)

    # Moderate bonus (pb102 style)
    w = w + 0.15 * (target >= q90).float()
    w = w + 0.30 * (target >= q95).float()
    w = w + 0.60 * (target >= q99).float()

    # Late time bonus already handled in features (time_remaining)
    w = w / w.mean()
    return (w * torch.abs(pred - target)).mean()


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
        if col not in te_df.columns: te_df[col] = 0.0

    T = 25
    X_tr3 = tr_df[feat_cols].fillna(0).values.astype(np.float32).reshape(-1, T, len(feat_cols))
    y_tr2 = tr_df["avg_delay_minutes_next_30m"].values.astype(np.float32).reshape(-1, T)
    X_te3 = te_df[feat_cols].fillna(0).values.astype(np.float32).reshape(-1, T, len(feat_cols))
    D = X_tr3.shape[2]
    print(f"X_train: {X_tr3.shape}, D={D}")

    N_FOLDS = 5
    EPOCHS  = 30
    BS      = 128
    LR      = 3e-4

    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    oof  = np.zeros_like(y_tr2)
    test_preds = []
    cv_maes = []

    for fold, (tr, va) in enumerate(kf.split(X_tr3)):
        print(f"\n=== Fold {fold+1}/{N_FOLDS} ===")
        mu  = X_tr3[tr].mean(axis=(0,1), keepdims=True)
        sig = X_tr3[tr].std( axis=(0,1), keepdims=True) + 1e-8
        Xtr_n = (X_tr3[tr] - mu) / sig
        Xva_n = (X_tr3[va] - mu) / sig
        Xte_n = (X_te3    - mu) / sig

        ytr = torch.FloatTensor(np.log1p(y_tr2[tr].clip(0))).to(DEVICE)
        yva_raw = y_tr2[va]

        loader = DataLoader(
            list(zip(torch.FloatTensor(Xtr_n), ytr)),
            batch_size=BS, shuffle=True, num_workers=0
        )

        model = BiLSTM(D, H=256, layers=3, drop=0.15).to(DEVICE)
        opt   = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=1e-5)

        best_mae, best_state, patience = 999, None, 0
        for ep in range(EPOCHS):
            model.train()
            for xb, yb in loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                loss = extreme_weighted_mae(model(xb), yb)
                opt.zero_grad(); loss.backward(); opt.step()
            sched.step()

            # Validate
            model.eval()
            with torch.no_grad():
                va_pred = []
                for i in range(0, len(Xva_n), 256):
                    xb = torch.FloatTensor(Xva_n[i:i+256]).to(DEVICE)
                    va_pred.append(model(xb).cpu().numpy())
                va_pred = np.expm1(np.concatenate(va_pred)).clip(0)
            mae_val = np.mean(np.abs(va_pred - yva_raw))

            if mae_val < best_mae:
                best_mae = mae_val
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience = 0
            else:
                patience += 1

            if ep % 5 == 0 or ep == EPOCHS-1:
                max_pred = va_pred.max()
                print(f"  ep{ep+1:2d}: val_MAE={mae_val:.4f}  max_pred={max_pred:.1f}  best={best_mae:.4f}")

            if patience >= 6:
                print(f"  Early stop at ep{ep+1}")
                break

        # Test prediction with best model
        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            te_fold = []
            for i in range(0, len(Xte_n), 256):
                xb = torch.FloatTensor(Xte_n[i:i+256]).to(DEVICE)
                te_fold.append(model(xb).cpu().numpy())
            te_pred = np.expm1(np.concatenate(te_fold)).clip(0)

        # OOF
        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            oof_fold = []
            for i in range(0, len(Xva_n), 256):
                xb = torch.FloatTensor(Xva_n[i:i+256]).to(DEVICE)
                oof_fold.append(model(xb).cpu().numpy())
            oof[va] = np.expm1(np.concatenate(oof_fold)).clip(0)

        test_preds.append(te_pred)
        cv_maes.append(best_mae)
        print(f"Fold {fold+1} best MAE: {best_mae:.4f}")

    oof_mae = np.mean(np.abs(oof - y_tr2))
    print(f"\n=== LSTM v6 CV MAE: {np.mean(cv_maes):.4f} | OOF MAE: {oof_mae:.4f} ===")

    final = np.mean(test_preds, axis=0)
    flat  = final.flatten()
    print(f"Test: mean={flat.mean():.2f}  std={flat.std():.2f}  max={flat.max():.2f}")

    te_ids = te_df[["ID"]].reset_index(drop=True)
    id_to_idx = {row["ID"]: i*T + (i % T) for i, row in te_ids.iterrows()}
    # Proper flat mapping
    te_df_reset = te_df.reset_index(drop=True)
    id_map = {row["ID"]: idx for idx, row in te_df_reset.iterrows()}
    preds_flat = np.array([flat[id_map[rid]] for rid in sample["ID"]])

    sub = sample.copy()
    sub["avg_delay_minutes_next_30m"] = preds_flat
    sub.to_csv(OUTPUT_DIR / "submission.csv", index=False)
    print(f"Saved → {OUTPUT_DIR}/submission.csv")

    json.dump({"cv_mae": float(np.mean(cv_maes)), "oof_mae": float(oof_mae),
               "per_fold": [float(x) for x in cv_maes],
               "test_mean": float(flat.mean()), "test_max": float(flat.max())},
              open(OUTPUT_DIR / "summary.json", "w"), indent=2)
    print(f"Elapsed: {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
