"""
Smart Warehouse - BiLSTM + Pseudo-labeling
테스트 시나리오에 앙상블 예측을 pseudo-label로 추가해 재학습.
train:test 가중치 = 1.0:0.5 (pseudo-label은 절반 신뢰)
+ target-weighted MAE: 고지연 샘플에 더 높은 gradient
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import KFold
import json, time
from pathlib import Path

DATA_DIR   = Path("./open (1)")
OUTPUT_DIR = Path("./submission_output_lstm_pseudo")
OUTPUT_DIR.mkdir(exist_ok=True)

# 앙상블 pseudo-label 경로
PSEUDO_PATH = Path("./submission_output_ensemble/submission.csv")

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


def to_tensor(df, feat_cols, T=25):
    n = len(df)
    assert n % T == 0
    return df[feat_cols].fillna(0).values.astype(np.float32).reshape(n // T, T, -1)


def to_y(df, T=25):
    return df["avg_delay_minutes_next_30m"].values.astype(np.float32).reshape(-1, T)


class ScenDS(Dataset):
    def __init__(self, X, y, w):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
        self.w = torch.FloatTensor(w)
    def __len__(self): return len(self.X)
    def __getitem__(self, i): return self.X[i], self.y[i], self.w[i]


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


def weighted_mae(pred, target, sample_w):
    """Sample-weighted MAE + target-weighted (emphasize high-delay)."""
    target_w = (target + 1.0) / (target.mean() + 1.0)  # (B, T)
    combined  = sample_w.unsqueeze(1) * target_w        # (B,1) * (B,T) = (B,T)
    combined  = combined / combined.mean()
    return (combined * torch.abs(pred - target)).mean()


def train_one_seed(X_tr, y_log_tr, w_tr, X_va, y_log_va, D, seed,
                   epochs=150, bs=64, patience=25, model_path=None):
    torch.manual_seed(seed); np.random.seed(seed)

    ld_tr = DataLoader(ScenDS(X_tr, y_log_tr, w_tr), batch_size=bs, shuffle=True)
    ld_va = DataLoader(ScenDS(X_va, y_log_va, np.ones(len(X_va))),
                       batch_size=bs, shuffle=False)

    model = BiLSTM(D).to(DEVICE)
    opt   = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    best_mae, no_imp, best_oof = 1e9, 0, None
    for ep in range(epochs):
        model.train()
        for xb, yb, wb in ld_tr:
            xb, yb, wb = xb.to(DEVICE), yb.to(DEVICE), wb.to(DEVICE)
            opt.zero_grad()
            weighted_mae(model(xb), yb, wb).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        oof_log = []
        with torch.no_grad():
            for xb, _, _ in ld_va:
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
    pseudo    = pd.read_csv(PSEUDO_PATH).set_index("ID")["avg_delay_minutes_next_30m"]

    print("Building features...")
    tr_df = make_features(train_df, layout_df)
    te_df = make_features(test_df,  layout_df)

    # Attach pseudo-labels to test
    te_df["avg_delay_minutes_next_30m"] = te_df["ID"].map(pseudo).values

    excl = {"ID","scenario_id","layout_id","avg_delay_minutes_next_30m","layout_type","__n__"}
    feat_cols = [c for c in tr_df.columns
                 if c not in excl and not pd.api.types.is_object_dtype(tr_df[c])]
    for col in feat_cols:
        if col not in te_df.columns: te_df[col] = 0.0

    T = 25
    X_train = to_tensor(tr_df, feat_cols, T)   # (10000, 25, D)
    y_train = to_y(tr_df, T)
    w_train = np.ones(len(X_train), dtype=np.float32)  # weight=1.0

    X_pseudo = to_tensor(te_df, feat_cols, T)  # (2000, 25, D)
    y_pseudo = to_y(te_df, T)
    w_pseudo = np.full(len(X_pseudo), 0.5, dtype=np.float32)  # weight=0.5

    X_test = X_pseudo.copy()  # same features for prediction
    test_scen_ids = te_df.iloc[::T]["scenario_id"].values

    D = X_train.shape[2]
    print(f"Train: {X_train.shape}  Pseudo: {X_pseudo.shape}  D={D}")

    FOLD_SEEDS = [42, 123, 456]
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_all = np.zeros_like(y_train)
    test_preds_folds = []

    for fold, (tr, va) in enumerate(kf.split(X_train)):
        print(f"\n=== Fold {fold+1}/5 ===")

        # Combine train fold + all pseudo data
        X_tr_raw = np.concatenate([X_train[tr], X_pseudo], axis=0)
        y_tr_raw = np.concatenate([y_train[tr], y_pseudo], axis=0)
        w_tr_raw = np.concatenate([w_train[tr], w_pseudo], axis=0)

        mu  = X_train[tr].mean(axis=(0,1), keepdims=True)  # normalize from real train only
        sig = X_train[tr].std( axis=(0,1), keepdims=True) + 1e-8

        X_tr_n = (X_tr_raw  - mu) / sig
        X_va_n = (X_train[va] - mu) / sig
        X_te_n = (X_test      - mu) / sig

        y_log_tr = np.log1p(y_tr_raw.clip(0))
        y_log_va = np.log1p(y_train[va].clip(0))

        seed_oofs, seed_tepreds = [], []
        for seed in FOLD_SEEDS:
            mp = OUTPUT_DIR / f"model_f{fold}_s{seed}.pt"
            _, best_oof, model = train_one_seed(
                X_tr_n, y_log_tr, w_tr_raw, X_va_n, y_log_va, D,
                seed=seed, model_path=mp)
            seed_oofs.append(best_oof)
            seed_tepreds.append(predict(model, X_te_n))

        fold_oof = np.mean(seed_oofs, axis=0)
        fold_te  = np.mean(seed_tepreds, axis=0)
        oof_all[va] = fold_oof
        test_preds_folds.append(fold_te)

        cv = np.mean(np.abs(fold_oof - y_train[va]))
        print(f"  Fold {fold+1} CV MAE = {cv:.4f}")

    overall_mae = np.mean(np.abs(oof_all.flatten() - y_train.flatten()))
    print(f"\n=== Overall CV MAE (pseudo-label): {overall_mae:.4f} ===")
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
