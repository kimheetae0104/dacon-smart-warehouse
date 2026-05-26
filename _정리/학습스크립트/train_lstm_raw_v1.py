"""
LSTM Raw MAE v1: log1p 없이 raw 타깃 직접 학습
핵심 변경:
1. log1p 제거 → raw MAE 직접 최적화 (tree 모델과 동일 스케일)
2. 교사 모델: V4 tree (CV=8.7840, 물리 피처 포함)
3. 물리 피처 추가: charger_util, robot_util, order_per_station
4. 저쪽 팀 BiLSTM 실패 원인이 log1p 스케일 문제일 가능성 → 해결

기대 효과:
- tree(raw)와 LSTM(raw)이 같은 스케일 → 진짜 다양성
- 극단값 log1p 압축 없앰 → 더 높은 예측값 가능
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, torch, torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import GroupKFold
import json, time
from pathlib import Path

DATA_DIR    = Path("./open (1)")
PSEUDO_PATH = Path("./submission_output_v4_tree/submission.csv")   # V4 tree가 teacher
OUTPUT_DIR  = Path("./submission_output_lstm_raw_v1")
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

    # lag/diff/lead
    for col in SEQ_COLS:
        if col not in df.columns: continue
        g = grp[col]
        lag1 = g.shift(1).fillna(0)
        lag2 = g.shift(2).fillna(0)
        df[f"{col}__lag1"]  = lag1
        df[f"{col}__lag2"]  = lag2
        df[f"{col}__diff1"] = df[col] - lag1
        df[f"{col}__lead1"] = g.shift(-1).fillna(0)

    # 롤링 통계
    for col in ["order_inflow_15m","robot_active","congestion_score",
                "charge_queue_length","fault_count_15m","pack_utilization",
                "robot_charging","battery_mean"]:
        if col not in df.columns: continue
        lag_vals = grp[col].shift(1)
        df[f"{col}__roll3"]    = lag_vals.transform(lambda x: x.rolling(3, min_periods=1).mean())
        df[f"{col}__rollmax3"] = lag_vals.transform(lambda x: x.rolling(3, min_periods=1).max())
        df[f"{col}__roll5"]    = lag_vals.transform(lambda x: x.rolling(5, min_periods=1).mean())
        df[f"{col}__rollmax5"] = lag_vals.transform(lambda x: x.rolling(5, min_periods=1).max())

    # 극단값 피처
    if "order_inflow_15m" in df.columns:
        g_order = grp["order_inflow_15m"]
        df["order_inflow__cummax"] = g_order.shift(1).transform(lambda x: x.expanding().max())
        roll5 = g_order.shift(1).transform(lambda x: x.rolling(5, min_periods=1).mean())
        df["order_inflow__spike"]  = (df["order_inflow_15m"] - roll5).clip(lower=0)

    if "order_inflow_15m" in df.columns and "congestion_score" in df.columns:
        df["order_congestion_stress"] = (
            df["order_inflow_15m"] * df["congestion_score"].clip(0,100) / 100.0)

    if "fault_count_15m" in df.columns and "order_inflow_15m" in df.columns:
        df["fault_order_interact"] = df["fault_count_15m"] * df["order_inflow_15m"]

    # ── 물리 피처 (V4 tree의 핵심) ──────────────────────────────
    if "charger_count" in df.columns:
        df["charger_util"]       = df["robot_charging"] / df["charger_count"].clip(lower=1)
        df["charge_queue_ratio"] = df["charge_queue_length"] / df["charger_count"].clip(lower=1)

    if "robot_total" in df.columns:
        df["robot_util"]     = df["robot_active"] / df["robot_total"].clip(lower=1)
        df["area_per_robot"] = df["floor_area_sqm"] / df["robot_total"].clip(lower=1)

    if "pack_station_count" in df.columns:
        df["order_per_station"] = df["order_inflow_15m"] / df["pack_station_count"].clip(lower=1)

    if "order_inflow_15m" in df.columns and "robot_active" in df.columns:
        eff = df["robot_active"] * (1 - df["congestion_score"].clip(0,100)/100)
        df["eff_cap"]   = eff
        df["cum_in"]    = grp["order_inflow_15m"].cumsum()
        df["cum_cap"]   = grp["eff_cap"].cumsum()
        df["queue_est"] = (df["cum_in"] - df["cum_cap"]).clip(lower=0)
        df["load_rt"]   = df["order_inflow_15m"] / eff.clip(lower=0.1)
        if "robot_total" in df.columns:
            df["queue_per_robot"] = df["queue_est"] / df["robot_total"].clip(lower=1)

    if "battery_mean" in df.columns:
        df["battery_below_44"] = (44.0 - df["battery_mean"]).clip(lower=0)
        if "charger_count" in df.columns:
            df["robot_crisis"] = df["battery_below_44"] * df["charge_queue_ratio"].fillna(0)

    # 시나리오 평균 통계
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
        return self.head(self.norm(h)).squeeze(-1)   # raw 출력 (log1p 없음)


def raw_weighted_mae(pred, target, sample_w):
    """raw 스케일 극단값 가중 MAE"""
    with torch.no_grad():
        q90 = torch.quantile(target, 0.90)
        q95 = torch.quantile(target, 0.95)
        q99 = torch.quantile(target, 0.99)
        mean_t = target.mean().clamp(min=1.0)

    w = (target + 1.0) / (mean_t + 1.0)
    w = w + 0.15 * (target >= q90).float()
    w = w + 0.30 * (target >= q95).float()
    w = w + 0.60 * (target >= q99).float()
    w = w / w.mean()
    w = w * sample_w
    w = w / w.mean()
    return (w * torch.abs(pred - target)).mean()


def main():
    t0 = time.time()

    if not PSEUDO_PATH.exists():
        print(f"ERROR: V4 tree 예측 파일 없음: {PSEUDO_PATH}")
        return

    print("Loading data...")
    train_df  = pd.read_csv(DATA_DIR / "train.csv")
    test_df   = pd.read_csv(DATA_DIR / "test.csv")
    layout_df = pd.read_csv(DATA_DIR / "layout_info.csv")
    sample    = pd.read_csv(DATA_DIR / "sample_submission.csv")

    pseudo_df  = pd.read_csv(PSEUDO_PATH)
    pseudo_map = dict(zip(pseudo_df["ID"], pseudo_df["avg_delay_minutes_next_30m"].values))
    print(f"Teacher (V4 tree): mean={pseudo_df['avg_delay_minutes_next_30m'].mean():.2f}, "
          f"max={pseudo_df['avg_delay_minutes_next_30m'].max():.2f}")

    print("Building features...")
    tr_df = make_features(train_df, layout_df)
    te_df = make_features(test_df,  layout_df)
    te_df["avg_delay_minutes_next_30m"] = te_df["ID"].map(pseudo_map).fillna(0.0)

    excl = {"ID","scenario_id","layout_id","avg_delay_minutes_next_30m","layout_type","__n__"}
    feat_cols = [c for c in tr_df.columns
                 if c not in excl and not pd.api.types.is_object_dtype(tr_df[c])]
    for col in feat_cols:
        if col not in te_df.columns: te_df[col] = 0.0

    T = 25
    X_tr3 = tr_df[feat_cols].fillna(0).values.astype(np.float32).reshape(-1, T, len(feat_cols))
    y_tr2 = tr_df["avg_delay_minutes_next_30m"].values.astype(np.float32).reshape(-1, T)
    X_te3 = te_df[feat_cols].fillna(0).values.astype(np.float32).reshape(-1, T, len(feat_cols))
    y_te2 = te_df["avg_delay_minutes_next_30m"].values.astype(np.float32).reshape(-1, T)
    D = X_tr3.shape[2]
    groups = tr_df["scenario_id"].values.reshape(-1, T)[:, 0]

    print(f"X_train: {X_tr3.shape}, X_test: {X_te3.shape}, D={D}")
    print(f"Target: mean={y_tr2.mean():.2f}  max={y_tr2.max():.2f}  (raw, no log1p)")

    PSEUDO_WEIGHT = 0.40
    w_tr = np.ones(len(X_tr3), dtype=np.float32)
    w_te = np.full(len(X_te3), PSEUDO_WEIGHT, dtype=np.float32)

    N_FOLDS = 5
    EPOCHS  = 40
    BS      = 128
    LR      = 1e-4    # raw 스케일이 크므로 조금 낮춤

    gkf = GroupKFold(n_splits=N_FOLDS)
    oof  = np.zeros_like(y_tr2)
    test_preds = []
    cv_maes = []

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X_tr3, y_tr2, groups)):
        print(f"\n=== Fold {fold+1}/{N_FOLDS} ===")

        X_aug = np.concatenate([X_tr3[tr_idx], X_te3], axis=0)
        y_aug = np.concatenate([y_tr2[tr_idx], y_te2], axis=0)    # raw (no log1p)
        w_aug = np.concatenate([w_tr[tr_idx], w_te], axis=0)

        mu  = X_tr3[tr_idx].mean(axis=(0,1), keepdims=True)
        sig = X_tr3[tr_idx].std( axis=(0,1), keepdims=True) + 1e-8
        X_aug_n = (X_aug - mu) / sig
        Xva_n   = (X_tr3[va_idx] - mu) / sig
        Xte_n   = (X_te3 - mu) / sig

        # raw 타깃 (log1p 없음)
        y_aug_raw = torch.FloatTensor(y_aug.clip(0)).to(DEVICE)
        w_aug_t   = torch.FloatTensor(w_aug[:, None].repeat(T, axis=1))
        yva_raw   = y_tr2[va_idx]

        dataset = list(zip(
            torch.FloatTensor(X_aug_n),
            y_aug_raw,
            w_aug_t
        ))
        loader = DataLoader(dataset, batch_size=BS, shuffle=True, num_workers=0)

        model = BiLSTM(D, H=256, layers=3, drop=0.15).to(DEVICE)
        opt   = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=1e-5)

        best_mae, best_state, patience = 999, None, 0
        for ep in range(EPOCHS):
            model.train()
            for xb, yb, wb in loader:
                xb, yb, wb = xb.to(DEVICE), yb.to(DEVICE), wb.to(DEVICE)
                pred = model(xb)
                loss = raw_weighted_mae(pred, yb, wb)
                opt.zero_grad(); loss.backward(); opt.step()
            sched.step()

            model.eval()
            with torch.no_grad():
                va_pred = []
                for i in range(0, len(Xva_n), 256):
                    xb = torch.FloatTensor(Xva_n[i:i+256]).to(DEVICE)
                    va_pred.append(model(xb).cpu().numpy())
                va_pred = np.concatenate(va_pred).clip(0)   # raw (no expm1)
            mae_val = np.mean(np.abs(va_pred - yva_raw))

            if mae_val < best_mae:
                best_mae = mae_val
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience = 0
            else:
                patience += 1

            if ep % 5 == 0 or ep == EPOCHS-1:
                print(f"  ep{ep+1:2d}: val_MAE={mae_val:.4f}  max_pred={va_pred.max():.1f}  best={best_mae:.4f}")

            if patience >= 7:
                print(f"  Early stop at ep{ep+1}")
                break

        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            te_fold = []
            for i in range(0, len(Xte_n), 256):
                xb = torch.FloatTensor(Xte_n[i:i+256]).to(DEVICE)
                te_fold.append(model(xb).cpu().numpy())
            te_pred = np.concatenate(te_fold).clip(0)   # raw (no expm1)

        with torch.no_grad():
            oof_fold = []
            for i in range(0, len(Xva_n), 256):
                xb = torch.FloatTensor(Xva_n[i:i+256]).to(DEVICE)
                oof_fold.append(model(xb).cpu().numpy())
            oof[va_idx] = np.concatenate(oof_fold).clip(0)

        test_preds.append(te_pred)
        cv_maes.append(best_mae)
        print(f"Fold {fold+1} best MAE: {best_mae:.4f}")

    oof_mae = np.mean(np.abs(oof - y_tr2))
    print(f"\n=== Raw LSTM v1 CV: {np.mean(cv_maes):.4f} | OOF MAE: {oof_mae:.4f} ===")

    final = np.mean(test_preds, axis=0)
    flat  = final.flatten()
    print(f"Test: mean={flat.mean():.2f}  std={flat.std():.2f}  max={flat.max():.2f}")

    te_df_reset = te_df.reset_index(drop=True)
    id_map = {row["ID"]: idx for idx, row in te_df_reset.iterrows()}
    preds_flat = np.array([flat[id_map[rid]] for rid in sample["ID"]])

    sub = sample.copy()
    sub["avg_delay_minutes_next_30m"] = preds_flat
    sub.to_csv(OUTPUT_DIR / "submission.csv", index=False)

    # V4 tree와 블렌드
    v4tree = pd.read_csv("./submission_output_v4_tree/submission.csv")
    blend_sub = sample.copy()
    blend_sub["avg_delay_minutes_next_30m"] = (
        0.5 * sub["avg_delay_minutes_next_30m"].values +
        0.5 * v4tree["avg_delay_minutes_next_30m"].values
    )
    blend_dir = Path("./submission_output_v4_blend")
    blend_dir.mkdir(exist_ok=True)
    blend_sub.to_csv(blend_dir / "V4tree_rawLSTM_50_50.csv", index=False)

    bv = blend_sub["avg_delay_minutes_next_30m"]
    corr = np.corrcoef(sub["avg_delay_minutes_next_30m"].values,
                       v4tree["avg_delay_minutes_next_30m"].values)[0,1]
    print(f"\nV4tree+rawLSTM blend: mean={bv.mean():.2f}  max={bv.max():.2f}  corr={corr:.4f}")

    json.dump({
        "cv_mae": float(np.mean(cv_maes)),
        "oof_mae": float(oof_mae),
        "per_fold": [float(x) for x in cv_maes],
        "test_mean": float(flat.mean()),
        "test_max":  float(flat.max()),
        "key": "raw_mae_no_log1p",
        "teacher": "V4_tree_CV8.7840",
        "physics_features": ["charger_util","robot_util","order_per_station","queue_per_robot"]
    }, open(OUTPUT_DIR / "summary.json", "w"), indent=2)

    print(f"Saved → {OUTPUT_DIR}/submission.csv")
    print(f"Elapsed: {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
