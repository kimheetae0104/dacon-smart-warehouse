"""
Stacking: LSTM v4 OOF → LightGBM meta-learner.
Step 1: Load saved LSTM v4 models, generate OOF predictions on train.
Step 2: Use LSTM OOF as an extra feature in tree model → re-train.
Step 3: Generate test predictions by averaging LSTM fold-models on test,
        then feed into tree meta-learner.
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, torch, torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import KFold
from lightgbm import LGBMRegressor
import json, time
from pathlib import Path

DATA_DIR   = Path("./open (1)")
LSTM4_DIR  = Path("./submission_output_lstm4")
OUTPUT_DIR = Path("./submission_output_stacking")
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


class BiLSTM(nn.Module):
    def __init__(self, D, H=128, layers=2, drop=0.10):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(D, H), nn.LayerNorm(H))
        self.lstm = nn.LSTM(H, H, layers, bidirectional=True,
                            batch_first=True, dropout=drop if layers > 1 else 0.0)
        self.norm = nn.LayerNorm(H * 2)
        self.head = nn.Sequential(nn.Linear(H*2, 64), nn.GELU(),
                                  nn.Dropout(drop), nn.Linear(64, 1))
    def forward(self, x):
        x = self.proj(x); h, _ = self.lstm(x)
        return self.head(self.norm(h)).squeeze(-1)


def lstm_predict_raw(model_path, X_norm, D, bs=256):
    """Load model, return (N, T) predictions in original space."""
    model = BiLSTM(D).to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X_norm), bs):
            xb = torch.FloatTensor(X_norm[i:i+bs]).to(DEVICE)
            preds.append(model(xb).cpu().numpy())
    return np.expm1(np.concatenate(preds)).clip(0)  # (N, T)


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
    X_train_3d = tr_df[feat_cols].fillna(0).values.astype(np.float32).reshape(-1, T, len(feat_cols))
    y_train_2d = tr_df["avg_delay_minutes_next_30m"].values.astype(np.float32).reshape(-1, T)
    X_test_3d  = te_df[feat_cols].fillna(0).values.astype(np.float32).reshape(-1, T, len(feat_cols))

    D = X_train_3d.shape[2]
    print(f"X_train: {X_train_3d.shape}, D={D}")

    FOLD_SEEDS = [42, 123, 456]
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    # ── Step 1: Generate LSTM OOF predictions ──────────────────────────────
    print("\n=== Step 1: LSTM OOF prediction ===")
    oof_lstm = np.zeros_like(y_train_2d)        # (10000, 25)
    test_lstm_folds = []

    for fold, (tr, va) in enumerate(kf.split(X_train_3d)):
        mu  = X_train_3d[tr].mean(axis=(0,1), keepdims=True)
        sig = X_train_3d[tr].std( axis=(0,1), keepdims=True) + 1e-8
        X_va_n = (X_train_3d[va] - mu) / sig
        X_te_n = (X_test_3d      - mu) / sig

        seed_va, seed_te = [], []
        for seed in FOLD_SEEDS:
            mp = LSTM4_DIR / f"model_f{fold}_s{seed}.pt"
            if not mp.exists():
                print(f"  WARNING: {mp} not found, skipping"); continue
            va_pred = lstm_predict_raw(mp, X_va_n, D)   # (N_va, 25)
            te_pred = lstm_predict_raw(mp, X_te_n, D)   # (N_te, 25)
            seed_va.append(va_pred); seed_te.append(te_pred)

        oof_lstm[va]   = np.mean(seed_va, axis=0)
        test_lstm_folds.append(np.mean(seed_te, axis=0))
        print(f"  Fold {fold+1}: OOF MAE = {np.mean(np.abs(oof_lstm[va] - y_train_2d[va])):.4f}")

    test_lstm = np.mean(test_lstm_folds, axis=0)   # (2000, 25)

    # Flatten to row-level predictions
    oof_lstm_flat   = oof_lstm.flatten()              # (250000,)
    test_lstm_flat  = test_lstm.flatten()             # (50000,)

    # ── Step 2: Build stacking features (LSTM pred + key raw features) ──
    print("\n=== Step 2: Building stacking feature table ===")
    # Use only high-signal features to keep LightGBM fast
    key_feats = [
        "order_inflow_15m","robot_active","robot_idle","robot_charging",
        "low_battery_ratio","battery_mean","congestion_score","max_zone_density",
        "blocked_path_15m","near_collision_15m","fault_count_15m","charge_queue_length",
        "avg_charge_wait","task_reassign_15m","pack_utilization",
        "time_idx","time_frac","time_remaining",
    ]
    key_feats = [c for c in key_feats if c in feat_cols]

    y_tr = tr_df["avg_delay_minutes_next_30m"].values.astype(np.float32)
    X_tr = np.column_stack([
        tr_df[key_feats].fillna(0).values.astype(np.float32),
        oof_lstm_flat[:, None]
    ])
    X_te = np.column_stack([
        te_df[key_feats].fillna(0).values.astype(np.float32),
        test_lstm_flat[:, None]
    ])
    print(f"  Stacking features: {X_tr.shape[1]} ({len(key_feats)} raw + 1 LSTM)")

    # ── Step 3: LightGBM meta-learner with 5-fold CV ─────────────────────
    print("\n=== Step 3: LightGBM meta-learner ===")
    kf2 = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_lgb  = np.zeros(len(X_tr))
    test_lgb_folds = []
    cv_maes = []

    from lightgbm import early_stopping, log_evaluation

    # Sub-sample training rows for speed (meta-learner needs only calibration signal)
    SAMPLE_FRAC = 0.2   # 50K of 250K rows

    lgb_params = dict(
        n_estimators=200, learning_rate=0.05, max_depth=4,
        num_leaves=15, subsample=0.8, colsample_bytree=0.8,
        min_child_samples=20, reg_lambda=1.0,
        objective="regression_l1", random_state=42, n_jobs=4, verbose=-1
    )

    for fold, (tr, va) in enumerate(kf2.split(X_tr)):
        # Sample a fraction of training rows for speed
        np.random.seed(fold)
        sample_mask = np.random.rand(len(tr)) < SAMPLE_FRAC
        tr_sampled = tr[sample_mask]
        print(f"  Starting fold {fold+1}: {len(tr_sampled)} train (sampled) / {len(va)} val rows...", flush=True)
        try:
            model = LGBMRegressor(**lgb_params)
            model.fit(X_tr[tr_sampled], np.log1p(y_tr[tr_sampled].clip(0)),
                      eval_set=[(X_tr[va], np.log1p(y_tr[va].clip(0)))],
                      callbacks=[early_stopping(50, verbose=False), log_evaluation(-1)])
            pred_log = model.predict(X_tr[va])
            pred     = np.expm1(pred_log).clip(0)
            oof_lgb[va] = pred
            mae = np.mean(np.abs(pred - y_tr[va]))
            cv_maes.append(mae)
            print(f"  Fold {fold+1}: MAE = {mae:.4f}  (iters={model.best_iteration_})", flush=True)
            test_lgb_folds.append(np.expm1(model.predict(X_te)).clip(0))
        except Exception as e:
            import traceback
            print(f"  ERROR in fold {fold+1}: {e}", flush=True)
            traceback.print_exc()

    overall_mae = np.mean(cv_maes)
    print(f"\nStacking CV MAE = {overall_mae:.4f}")
    print(f"Elapsed: {(time.time()-t0)/60:.1f} min")

    final = np.mean(test_lgb_folds, axis=0)

    # te_df is in same order as te_df loaded — map ID to row index
    te_ids = te_df[["ID"]].reset_index(drop=True)
    id_to_idx = {row["ID"]: i for i, row in te_ids.iterrows()}
    preds_flat = np.array([final[id_to_idx[rid]] for rid in sample["ID"]])

    sub = sample.copy()
    sub["avg_delay_minutes_next_30m"] = preds_flat
    sub.to_csv(OUTPUT_DIR / "submission.csv", index=False)

    print(f"Stacking: mean={preds_flat.mean():.2f} std={preds_flat.std():.2f} max={preds_flat.max():.2f}")
    print(f"Saved → {OUTPUT_DIR}/submission.csv")
    json.dump({"stacking_cv_mae": float(overall_mae), "per_fold": cv_maes},
              open(OUTPUT_DIR / "summary.json", "w"), indent=2)


if __name__ == "__main__":
    main()
