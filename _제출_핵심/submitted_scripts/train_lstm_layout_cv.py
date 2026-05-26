"""
[제출 이력]
  단독 제출 없음. 3차 제출 앙상블 재료 (V1 tree와 50/50 blend → LB 10.3596, 악화)

Smart Warehouse - BiLSTM with Layout-stratified CV
Holds out ENTIRE layouts for validation (not random scenarios).
This mimics the test set where 50% of layouts are new.
Expected: higher CV (matches LB better), honest generalization estimate.
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import KFold
import json, time
from pathlib import Path

DATA_DIR   = Path("./open (1)")
OUTPUT_DIR = Path("./submission_output_lstm_layout")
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
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
    def __len__(self): return len(self.X)
    def __getitem__(self, i): return self.X[i], self.y[i]


class BiLSTM(nn.Module):
    def __init__(self, D, H=128, layers=2, drop=0.10):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(D, H), nn.LayerNorm(H))
        self.lstm = nn.LSTM(H, H, layers, bidirectional=True,
                            batch_first=True,
                            dropout=drop if layers > 1 else 0.0)
        self.norm = nn.LayerNorm(H * 2)
        self.head = nn.Sequential(
            nn.Linear(H * 2, 64), nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(64, 1))

    def forward(self, x):
        x = self.proj(x); h, _ = self.lstm(x)
        return self.head(self.norm(h)).squeeze(-1)


def target_weighted_mae(pred, target):
    """Emphasize high-delay timesteps: weight ∝ (y+1)/(mean_y+1)."""
    w = (target + 1.0) / (target.mean() + 1.0)
    w = w / w.mean()
    return (w * torch.abs(pred - target)).mean()


def train_one_seed(X_tr, y_log_tr, X_va, y_log_va, D, seed,
                   epochs=150, bs=64, patience=25, model_path=None):
    torch.manual_seed(seed); np.random.seed(seed)

    ld_tr = DataLoader(ScenDS(X_tr, y_log_tr), batch_size=bs, shuffle=True)
    ld_va = DataLoader(ScenDS(X_va, y_log_va), batch_size=bs, shuffle=False)

    model = BiLSTM(D).to(DEVICE)
    opt   = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    best_mae, no_imp, best_oof = 1e9, 0, None
    for ep in range(epochs):
        model.train()
        for xb, yb in ld_tr:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            target_weighted_mae(model(xb), yb).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        oof_log = []
        with torch.no_grad():
            for xb, _ in ld_va:
                oof_log.append(model(xb.to(DEVICE)).cpu().numpy())
        oof_log  = np.concatenate(oof_log)
        oof_orig = np.expm1(oof_log).clip(0)
        mae = np.mean(np.abs(oof_orig - np.expm1(y_log_va)))

        if mae < best_mae:
            best_mae, no_imp, best_oof = mae, 0, oof_orig.copy()
            if model_path: torch.save(model.state_dict(), model_path)
        else:
            no_imp += 1
            if no_imp >= patience: break

        if ep % 25 == 0:
            print(f"    ep {ep:3d} s{seed}: mae={mae:.3f}  best={best_mae:.3f}")

    if model_path: model.load_state_dict(torch.load(model_path))
    return best_mae, best_oof, model


def predict(model, X_te_n, bs=256):
    model.eval(); preds = []
    with torch.no_grad():
        for i in range(0, len(X_te_n), bs):
            xb = torch.FloatTensor(X_te_n[i:i+bs]).to(DEVICE)
            preds.append(model(xb).cpu().numpy())
    return np.expm1(np.concatenate(preds)).clip(0)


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
    # Build layout-level index for splitting
    scen_info = tr_df[["scenario_id","layout_id"]].drop_duplicates("scenario_id").reset_index(drop=True)

    # Stratify by layout_type so each fold has balanced type distribution
    layout_type_map = layout_df.set_index("layout_id")["layout_type"].to_dict()
    unique_layouts = scen_info["layout_id"].unique()
    layout_types   = np.array([layout_type_map.get(l, "unknown") for l in unique_layouts])

    # Scenario-level arrays
    X_all = tr_df[feat_cols].fillna(0).values.astype(np.float32).reshape(-1, T, len(feat_cols))
    y_all = tr_df["avg_delay_minutes_next_30m"].values.astype(np.float32).reshape(-1, T)
    scen_ids = scen_info["scenario_id"].values       # (10000,)
    scen_layouts = scen_info["layout_id"].values     # (10000,)

    D = X_all.shape[2]
    print(f"Shape: {X_all.shape}, D={D}")
    print(f"Unique layouts: {len(unique_layouts)}")

    # Build test tensors (no splitting needed for test prediction)
    test_scen_info = te_df[["ID","scenario_id","time_idx"]].copy()
    test_scen_ids  = te_df.iloc[::T]["scenario_id"].values
    X_test = te_df[feat_cols].fillna(0).values.astype(np.float32).reshape(-1, T, len(feat_cols))

    FOLD_SEEDS = [42, 123, 456]
    # Layout-stratified 5-fold: stratified by layout_type so each fold has balanced types
    from sklearn.model_selection import StratifiedKFold
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    layout_folds = list(skf.split(unique_layouts, layout_types))

    seen_maes, unseen_maes = [], []
    test_preds_folds = []

    for fold, (lt_tr, lt_va) in enumerate(layout_folds):
        va_layouts = set(unique_layouts[lt_va])
        tr_layouts = set(unique_layouts[lt_tr])

        tr_mask = np.array([l in tr_layouts for l in scen_layouts])
        va_mask = np.array([l in va_layouts  for l in scen_layouts])

        X_tr_raw = X_all[tr_mask]; y_tr = y_all[tr_mask]
        X_va_raw = X_all[va_mask]; y_va = y_all[va_mask]

        print(f"\n=== Fold {fold+1}/5 | train_scen={tr_mask.sum()} val_scen={va_mask.sum()} "
              f"({len(va_layouts)} unseen layouts) ===")

        mu  = X_tr_raw.mean(axis=(0,1), keepdims=True)
        sig = X_tr_raw.std( axis=(0,1), keepdims=True) + 1e-8
        X_tr_n = (X_tr_raw - mu) / sig
        X_va_n = (X_va_raw - mu) / sig
        X_te_n = (X_test   - mu) / sig

        y_log_tr = np.log1p(y_tr.clip(0))
        y_log_va = np.log1p(y_va.clip(0))

        seed_oofs, seed_tepreds = [], []
        for seed in FOLD_SEEDS:
            mp = OUTPUT_DIR / f"model_f{fold}_s{seed}.pt"
            _, best_oof, model = train_one_seed(
                X_tr_n, y_log_tr, X_va_n, y_log_va, D,
                seed=seed, model_path=mp)
            seed_oofs.append(best_oof)
            seed_tepreds.append(predict(model, X_te_n))

        fold_oof = np.mean(seed_oofs, axis=0)
        fold_te  = np.mean(seed_tepreds, axis=0)
        test_preds_folds.append(fold_te)

        mae = np.mean(np.abs(fold_oof - y_va))
        unseen_maes.append(mae)
        print(f"  Fold {fold+1} Unseen-layout CV MAE = {mae:.4f}")

    overall_unseen = np.mean(unseen_maes)
    print(f"\n=== Layout-stratified CV MAE (unseen layouts): {overall_unseen:.4f} ===")
    print(f"Elapsed: {(time.time()-t0)/60:.1f} min")
    print(f"Compare: standard CV ~8.93, layout CV = {overall_unseen:.4f}")
    print(f"CV-LB gap estimate: layout CV ≈ LB (expected ~10.0-10.5)")

    final = np.mean(test_preds_folds, axis=0)

    id_to_scen = dict(zip(test_scen_info["ID"], test_scen_info["scenario_id"]))
    id_to_ti   = dict(zip(test_scen_info["ID"], test_scen_info["time_idx"]))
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
    json.dump({"layout_cv_mae": float(overall_unseen),
               "per_fold": unseen_maes, "D": D},
              open(OUTPUT_DIR / "summary.json", "w"), indent=2)


if __name__ == "__main__":
    main()
