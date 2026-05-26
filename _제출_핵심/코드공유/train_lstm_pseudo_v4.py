"""
LSTM Pseudo-label v4: 개선된 teacher + 극단값 예측 피처 강화
- pseudo-label 소스: pb102_LSTM_v6_pseudo_v3_eq3 (best ensemble, max=105.22)
- 추가 피처: order_inflow 누적 스트레스 (극단값 핵심 예측인자, 1.7x 차이 확인)
- pseudo_weight: 0.45 (v3의 0.40보다 높여서 test 분포 더 적극 학습)
- loss: extreme_weighted_mae_with_sample_weight (v3와 동일)
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, torch, torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import KFold
import json, time
from pathlib import Path

DATA_DIR    = Path("./open (1)")
PSEUDO_PATH = Path("./submission_output_final_best/pb102_LSTM_v6_pseudo_v3_eq3/submission.csv")
OUTPUT_DIR  = Path("./submission_output_lstm_pseudo_v4")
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

    # 기본 lag/diff/lead 피처
    for col in SEQ_COLS:
        if col not in df.columns: continue
        g = grp[col]
        lag1 = g.shift(1).fillna(0)
        lag2 = g.shift(2).fillna(0)
        df[f"{col}__lag1"]  = lag1
        df[f"{col}__lag2"]  = lag2
        df[f"{col}__diff1"] = df[col] - lag1
        df[f"{col}__lead1"] = g.shift(-1).fillna(0)

    # 롤링 통계 (기존)
    for col in ["order_inflow_15m","robot_active","congestion_score",
                "charge_queue_length","fault_count_15m","pack_utilization"]:
        if col not in df.columns: continue
        lag_vals = grp[col].shift(1)
        df[f"{col}__roll3"]    = lag_vals.transform(lambda x: x.rolling(3, min_periods=1).mean())
        df[f"{col}__rollmax3"] = lag_vals.transform(lambda x: x.rolling(3, min_periods=1).max())

    # ─── 극단값 핵심 피처 (v4 신규) ───────────────────────────────
    # order_inflow가 극단 시나리오에서 1.7x 높음 → 누적 스트레스 피처 강화
    if "order_inflow_15m" in df.columns:
        g_order = grp["order_inflow_15m"]
        # 5-step rolling max (지속적 높은 주문 감지)
        df["order_inflow__rollmax5"] = g_order.shift(1).transform(
            lambda x: x.rolling(5, min_periods=1).max())
        # 누적 최대 (시나리오 전체에서 최고 주문량 기억)
        df["order_inflow__cummax"]   = g_order.shift(1).transform(
            lambda x: x.expanding().max())
        # 현재값이 롤링 평균보다 얼마나 높은지 (스파이크 감지)
        roll5_mean = g_order.shift(1).transform(
            lambda x: x.rolling(5, min_periods=1).mean())
        df["order_inflow__spike"]    = (df["order_inflow_15m"] - roll5_mean).clip(lower=0)

    # 복합 스트레스 지표: 주문 폭주 + 로봇 혼잡 동시 발생
    if "order_inflow_15m" in df.columns and "congestion_score" in df.columns:
        df["order_congestion_stress"] = (
            df["order_inflow_15m"] * df["congestion_score"].clip(0, 100) / 100.0)
        df["order_congestion_stress__cumsum"] = grp["order_congestion_stress"].cumsum()

    # fault × 주문량 상호작용 (장애 발생 중 주문 폭주)
    if "fault_count_15m" in df.columns and "order_inflow_15m" in df.columns:
        df["fault_order_interact"] = df["fault_count_15m"] * df["order_inflow_15m"]

    # 배터리 위기 + 충전 대기 동시 (로봇 가용성 위기)
    if "battery_mean" in df.columns and "charge_queue_length" in df.columns:
        df["robot_crisis"] = (
            (44.0 - df["battery_mean"]).clip(lower=0) * df["charge_queue_length"])
    # ─────────────────────────────────────────────────────────────

    if "order_inflow_15m" in df.columns and "robot_active" in df.columns:
        eff = df["robot_active"] * (1 - df["congestion_score"].clip(0,100)/100)
        df["eff_cap"]   = eff
        df["cum_in"]    = grp["order_inflow_15m"].cumsum()
        df["cum_cap"]   = grp["eff_cap"].cumsum()
        df["queue_est"] = (df["cum_in"] - df["cum_cap"]).clip(lower=0)
        df["load_rt"]   = df["order_inflow_15m"] / eff.clip(lower=0.1)

    if "battery_mean" in df.columns:
        df["battery_below_44"] = (44.0 - df["battery_mean"]).clip(lower=0)
    if "charge_queue_length" in df.columns and "robot_charging" in df.columns:
        df["charge_pressure"] = df["robot_charging"] + df["charge_queue_length"]
        df["charge_pressure_above"] = (df["charge_pressure"] - 1.5).clip(lower=0)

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
        return self.head(self.norm(h)).squeeze(-1)


def extreme_weighted_mae_with_sample_weight(pred, target, sample_w):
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
        print(f"ERROR: pseudo-label 소스 없음: {PSEUDO_PATH}")
        return

    print("Loading data...")
    train_df  = pd.read_csv(DATA_DIR / "train.csv")
    test_df   = pd.read_csv(DATA_DIR / "test.csv")
    layout_df = pd.read_csv(DATA_DIR / "layout_info.csv")
    sample    = pd.read_csv(DATA_DIR / "sample_submission.csv")

    pseudo_df  = pd.read_csv(PSEUDO_PATH)
    pseudo_map = dict(zip(pseudo_df["ID"], pseudo_df["avg_delay_minutes_next_30m"].values))
    print(f"Pseudo-label 소스 (pb102_LSTM_v6_pseudo_v3_eq3): "
          f"mean={pseudo_df['avg_delay_minutes_next_30m'].mean():.2f}, "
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
    X_tr3  = tr_df[feat_cols].fillna(0).values.astype(np.float32).reshape(-1, T, len(feat_cols))
    y_tr2  = tr_df["avg_delay_minutes_next_30m"].values.astype(np.float32).reshape(-1, T)
    X_te3  = te_df[feat_cols].fillna(0).values.astype(np.float32).reshape(-1, T, len(feat_cols))
    y_te2  = te_df["avg_delay_minutes_next_30m"].values.astype(np.float32).reshape(-1, T)
    D = X_tr3.shape[2]
    print(f"X_train: {X_tr3.shape}, X_test: {X_te3.shape}, D={D}")
    print(f"v3 대비 피처 수 변화: {D - 240:+d}")

    PSEUDO_WEIGHT = 0.45
    w_tr = np.ones(len(X_tr3), dtype=np.float32)
    w_te = np.full(len(X_te3), PSEUDO_WEIGHT, dtype=np.float32)

    N_FOLDS = 5
    EPOCHS  = 35
    BS      = 128
    LR      = 2e-4

    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    oof  = np.zeros_like(y_tr2)
    test_preds = []
    cv_maes = []

    for fold, (tr_idx, va_idx) in enumerate(kf.split(X_tr3)):
        print(f"\n=== Fold {fold+1}/{N_FOLDS} ===")

        X_aug = np.concatenate([X_tr3[tr_idx], X_te3], axis=0)
        y_aug = np.concatenate([y_tr2[tr_idx], y_te2], axis=0)
        w_aug = np.concatenate([w_tr[tr_idx], w_te], axis=0)

        mu  = X_tr3[tr_idx].mean(axis=(0,1), keepdims=True)
        sig = X_tr3[tr_idx].std( axis=(0,1), keepdims=True) + 1e-8
        X_aug_n = (X_aug - mu) / sig
        Xva_n   = (X_tr3[va_idx] - mu) / sig
        Xte_n   = (X_te3 - mu) / sig

        y_aug_log = torch.FloatTensor(np.log1p(y_aug.clip(0))).to(DEVICE)
        w_aug_t   = torch.FloatTensor(w_aug[:, None].repeat(T, axis=1))
        yva_raw   = y_tr2[va_idx]

        dataset = list(zip(
            torch.FloatTensor(X_aug_n),
            y_aug_log,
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
                loss = extreme_weighted_mae_with_sample_weight(pred, yb, wb)
                opt.zero_grad(); loss.backward(); opt.step()
            sched.step()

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
            te_pred = np.expm1(np.concatenate(te_fold)).clip(0)

        with torch.no_grad():
            oof_fold = []
            for i in range(0, len(Xva_n), 256):
                xb = torch.FloatTensor(Xva_n[i:i+256]).to(DEVICE)
                oof_fold.append(model(xb).cpu().numpy())
            oof[va_idx] = np.expm1(np.concatenate(oof_fold)).clip(0)

        test_preds.append(te_pred)
        cv_maes.append(best_mae)
        print(f"Fold {fold+1} best MAE: {best_mae:.4f}")

    oof_mae = np.mean(np.abs(oof - y_tr2))
    print(f"\n=== Pseudo-LSTM v4 CV: {np.mean(cv_maes):.4f} | OOF MAE: {oof_mae:.4f} ===")

    final = np.mean(test_preds, axis=0)
    flat  = final.flatten()
    print(f"Test: mean={flat.mean():.2f}  std={flat.std():.2f}  max={flat.max():.2f}")

    te_df_reset = te_df.reset_index(drop=True)
    id_map = {row["ID"]: idx for idx, row in te_df_reset.iterrows()}
    preds_flat = np.array([flat[id_map[rid]] for rid in sample["ID"]])

    sub = sample.copy()
    sub["avg_delay_minutes_next_30m"] = preds_flat
    sub.to_csv(OUTPUT_DIR / "submission.csv", index=False)
    print(f"Saved → {OUTPUT_DIR}/submission.csv")

    json.dump({
        "cv_mae": float(np.mean(cv_maes)),
        "oof_mae": float(oof_mae),
        "per_fold": [float(x) for x in cv_maes],
        "test_mean": float(flat.mean()),
        "test_max":  float(flat.max()),
        "pseudo_weight": PSEUDO_WEIGHT,
        "pseudo_source": "pb102_LSTM_v6_pseudo_v3_eq3 (best ensemble)",
        "new_features": ["order_inflow__rollmax5","order_inflow__cummax",
                         "order_inflow__spike","order_congestion_stress",
                         "order_congestion_stress__cumsum","fault_order_interact",
                         "robot_crisis"]
    }, open(OUTPUT_DIR / "summary.json", "w"), indent=2)
    print(f"Elapsed: {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
