"""
Pseudo-label Transformer v1
===========================
현재 최고 3-model blend(CV=8.53) 예측값을 test 데이터의 pseudo-label로 사용
→ unseen layout 패턴 학습 기회 제공

핵심 아이디어:
- test의 50%가 unseen layout → 모델이 이 분포를 전혀 못 봄
- pseudo-label로 test를 훈련에 추가 → unseen layout 정보 주입
- Validation은 순수 real-label (OOF가 보존됨)
- Pseudo sample weight = 0.3 (노이즈 완화)
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import GroupKFold
import math, json, time
from pathlib import Path

DATA_DIR   = Path("./open (1)")
OUTPUT_DIR = Path("./submission_output_pseudo_trans_v1")
OUTPUT_DIR.mkdir(exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")

# 원본 Transformer v1과 동일한 피처셋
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
        x = self.input_proj(x)
        x = self.pos_enc(x)
        x = self.transformer(x)
        return self.head(x).squeeze(-1)


class WeightedDS(Dataset):
    """Dataset with per-sample weights for pseudo-label training"""
    def __init__(self, X, y, weights):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
        self.w = torch.FloatTensor(weights)
    def __len__(self): return len(self.X)
    def __getitem__(self, i): return self.X[i], self.y[i], self.w[i]


def train_model(X_tr, y_zs_tr, w_tr,
                X_va, y_va_raw,
                y_mean, y_std, D, seed,
                epochs=150, bs=64, patience=25, model_path=None):
    torch.manual_seed(seed)
    ld_tr = DataLoader(WeightedDS(X_tr, y_zs_tr, w_tr),
                       batch_size=bs, shuffle=True, drop_last=False)

    model = WarehouseTransformer(D).to(DEVICE)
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
            pred = model(xb)
            # Weighted MAE: pseudo samples get lower weight
            loss = torch.mean(wb * torch.abs(pred - yb))
            loss.backward(); opt.step()
        sched.step()

        model.eval()
        preds_z = []
        with torch.no_grad():
            for i in range(0, len(X_va), 256):
                xb = torch.FloatTensor(X_va[i:i+256]).to(DEVICE)
                preds_z.append(model(xb).cpu().numpy())
        preds_raw = (np.concatenate(preds_z, 0) * y_std + y_mean).clip(0)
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
            print(f"    ep {ep:3d}: mae={mae:.3f}  best={best_mae:.3f}")

    if model_path:
        model.load_state_dict(torch.load(model_path))
    return best_mae, best_oof, model


def predict(model, X, y_mean, y_std, bs=256):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            xb = torch.FloatTensor(X[i:i+bs]).to(DEVICE)
            preds.append(model(xb).cpu().numpy())
    return (np.concatenate(preds, 0) * y_std + y_mean).clip(0)


def main():
    t0 = time.time()
    print("Loading data...")
    train_df  = pd.read_csv(DATA_DIR / "train.csv")
    test_df   = pd.read_csv(DATA_DIR / "test.csv")
    layout_df = pd.read_csv(DATA_DIR / "layout_info.csv")
    sample    = pd.read_csv(DATA_DIR / "sample_submission.csv")

    # Pseudo-labels: 현재 최고 예측 (3-model optimal blend)
    pseudo_sub = pd.read_csv("./submission_3model_optimal.csv")
    print(f"Pseudo-labels: {len(pseudo_sub)} rows, mean={pseudo_sub['avg_delay_minutes_next_30m'].mean():.2f}")

    print("Building features...")
    tr_df = make_features(train_df, layout_df)
    te_df = make_features(test_df,  layout_df)

    # test에 pseudo-label 부여
    id_to_pred = dict(zip(pseudo_sub["ID"], pseudo_sub["avg_delay_minutes_next_30m"]))
    te_df["avg_delay_minutes_next_30m"] = te_df["ID"].map(id_to_pred).fillna(0)

    excl = {"ID","scenario_id","layout_id","avg_delay_minutes_next_30m","layout_type","__n__"}
    feat_cols = [c for c in tr_df.columns
                 if c not in excl and not pd.api.types.is_object_dtype(tr_df[c])]
    for col in feat_cols:
        if col not in te_df.columns: te_df[col] = 0.0

    T = 25
    X_all  = tr_df[feat_cols].fillna(0).values.astype(np.float32).reshape(len(train_df)//T, T, -1)
    y_all  = tr_df["avg_delay_minutes_next_30m"].values.astype(np.float32).reshape(-1, T)
    X_test = te_df[feat_cols].fillna(0).values.astype(np.float32).reshape(len(test_df)//T, T, -1)
    y_pseudo = te_df["avg_delay_minutes_next_30m"].values.astype(np.float32).reshape(-1, T)
    test_scen_ids = te_df.iloc[::T]["scenario_id"].values

    D = X_all.shape[2]
    print(f"Train: {X_all.shape} | Test: {X_test.shape} | D={D}")

    y_mean_val = float(y_all.mean())
    y_std_val  = float(y_all.std())
    print(f"Target: mean={y_mean_val:.2f}, std={y_std_val:.2f}")
    print(f"Pseudo mean={y_pseudo.mean():.2f}, max={y_pseudo.max():.2f}")

    # z-score normalization (real + pseudo)
    y_zs_real   = (y_all - y_mean_val) / y_std_val
    y_zs_pseudo = (y_pseudo - y_mean_val) / y_std_val

    scen_ids = tr_df.groupby("scenario_id")["scenario_id"].first().values
    gkf      = GroupKFold(n_splits=5)
    scen_idx = np.arange(len(X_all))

    oof_all = np.zeros_like(y_all)
    test_preds_all = []
    SEEDS = [42, 123, 777]
    PSEUDO_WEIGHT = 0.35  # pseudo sample weight (noise damping)

    for fold, (tr_s, va_s) in enumerate(gkf.split(scen_idx, y_all[:,0], scen_ids)):
        print(f"\n=== Fold {fold+1}/5 ===")

        # Normalization statistics from real train fold only
        mu  = X_all[tr_s].mean(axis=(0,1), keepdims=True)
        sig = X_all[tr_s].std(axis=(0,1), keepdims=True) + 1e-8

        X_tr_n = (X_all[tr_s] - mu) / sig
        X_va_n = (X_all[va_s] - mu) / sig
        X_te_n = (X_test - mu) / sig
        X_ps_n = (X_test - mu) / sig   # same as test

        # 훈련 데이터 = real + pseudo
        X_tr_aug = np.concatenate([X_tr_n, X_ps_n], axis=0)
        y_zs_aug = np.concatenate([y_zs_real[tr_s], y_zs_pseudo], axis=0)
        # weights: real=1.0, pseudo=PSEUDO_WEIGHT
        w_real   = np.ones((len(tr_s), T), dtype=np.float32)
        w_pseudo = PSEUDO_WEIGHT * np.ones((len(X_test), T), dtype=np.float32)
        w_aug    = np.concatenate([w_real, w_pseudo], axis=0)

        y_va_raw = y_all[va_s]
        fold_oof  = np.zeros_like(y_va_raw)
        fold_test = np.zeros((len(X_test), T))

        for seed in SEEDS:
            mp = OUTPUT_DIR / f"model_fold{fold}_seed{seed}.pt"
            best_mae, best_oof, model = train_model(
                X_tr_aug, y_zs_aug, w_aug,
                X_va_n, y_va_raw,
                y_mean_val, y_std_val, D, seed, model_path=mp)
            fold_oof  += best_oof / len(SEEDS)
            fold_test += predict(model, X_te_n, y_mean_val, y_std_val) / len(SEEDS)
            print(f"    Seed {seed}: best_mae={best_mae:.4f}")

        fold_mae = np.mean(np.abs(fold_oof - y_va_raw))
        print(f"  Fold {fold+1} ensemble CV = {fold_mae:.4f}")
        oof_all[va_s]  = fold_oof
        test_preds_all.append(fold_test)

    overall_mae = np.mean(np.abs(oof_all.flatten() - y_all.flatten()))
    print(f"\n=== Pseudo-label Transformer CV: {overall_mae:.4f} ===")
    print(f"Elapsed: {(time.time()-t0)/60:.1f} min")

    # OOF 저장
    np.save(OUTPUT_DIR / "oof_predictions.npy", oof_all.flatten())

    final = np.mean(test_preds_all, axis=0)
    np.save(OUTPUT_DIR / "test_predictions.npy", final.flatten())

    te_df2     = te_df[["ID","scenario_id","time_idx"]].copy()
    id_to_scen = dict(zip(te_df2["ID"], te_df2["scenario_id"]))
    id_to_ti   = dict(zip(te_df2["ID"], te_df2["time_idx"]))
    scen_to_i  = {s: i for i, s in enumerate(test_scen_ids)}

    preds_flat = np.array([
        final[scen_to_i[id_to_scen[rid]], int(id_to_ti[rid])]
        for rid in sample["ID"]
    ])
    print(f"Test: mean={preds_flat.mean():.2f} max={preds_flat.max():.2f}")

    sub = sample.copy()
    sub["avg_delay_minutes_next_30m"] = preds_flat.clip(0)
    sub.to_csv(OUTPUT_DIR / "submission_pseudo_trans.csv", index=False)

    json.dump({
        "cv_mae": float(overall_mae), "D": D, "seeds": SEEDS,
        "pseudo_weight": PSEUDO_WEIGHT,
        "architecture": "Transformer_PseudoLabel",
    }, open(OUTPUT_DIR / "summary.json", "w"), indent=2)

    # 3-model blend와 비교
    oof_v7    = np.load("./submission_output_v7_tree/oof_v7.npy")
    oof_lstm  = np.load("./submission_output_lstm_zscore/oof_predictions.npy")
    oof_trans = oof_all.flatten()
    y_flat    = y_all.flatten()

    # 최적 블렌드 재탐색
    best_cv, best_w = 1e9, None
    for wv in np.arange(0.30, 0.60, 0.05):
        for wl in np.arange(0.10, 0.35, 0.05):
            wt = round(1.0 - wv - wl, 2)
            if wt < 0.10: continue
            blend = wv*oof_v7 + wl*oof_lstm + wt*oof_trans
            cv = np.mean(np.abs(blend - y_flat))
            if cv < best_cv:
                best_cv, best_w = cv, (wv, wl, wt)
    print(f"\nNew optimal blend: V7×{best_w[0]:.2f}+LSTM×{best_w[1]:.2f}+PseudoTrans×{best_w[2]:.2f} = {best_cv:.4f}")

    # 최적 블렌드 submission 생성
    test_v7   = np.load("./submission_output_v7_tree/test_v7.npy")
    test_lstm = np.load("./submission_output_lstm_zscore/test_predictions.npy")

    tr_df2   = tr_df[["ID","scenario_id","time_idx"]].copy()
    # test_v7, test_lstm are in te_df order
    te_df_idx = te_df[["ID","scenario_id","time_idx"]].reset_index(drop=True)
    scen_to_i_full = {s: i for i, s in enumerate(test_scen_ids)}

    def get_test_preds_flat(arr_2d):
        return np.array([
            arr_2d[scen_to_i_full[id_to_scen[rid]], int(id_to_ti[rid])]
            for rid in sample["ID"]
        ])

    # test_v7, test_lstm are already flat (te_df order)
    v7_flat   = np.array([test_v7[scen_to_i_full[id_to_scen[rid]]*T + int(id_to_ti[rid])]
                          if scen_to_i_full[id_to_scen[rid]]*T + int(id_to_ti[rid]) < len(test_v7)
                          else 0.0 for rid in sample["ID"]])
    lstm_flat = np.array([test_lstm[scen_to_i_full[id_to_scen[rid]]*T + int(id_to_ti[rid])]
                          if scen_to_i_full[id_to_scen[rid]]*T + int(id_to_ti[rid]) < len(test_lstm)
                          else 0.0 for rid in sample["ID"]])

    blend_pred = best_w[0]*v7_flat + best_w[1]*lstm_flat + best_w[2]*preds_flat
    sb = sample.copy()
    sb["avg_delay_minutes_next_30m"] = blend_pred.clip(0)
    sb.to_csv(OUTPUT_DIR / "submission_optimal_blend.csv", index=False)
    print(f"Optimal blend test: mean={blend_pred.mean():.2f} max={blend_pred.max():.2f}")


if __name__ == "__main__":
    main()
