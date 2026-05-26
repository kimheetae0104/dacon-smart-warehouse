"""
V5 LSTM: BiLSTM with v15 features + MPS acceleration
- v15 피처셋 (pack_saturation + missing indicator)
- MPS (M4 Pro GPU) 가속
- 5-fold scenario-level KFold
- OOF 저장 → v5 log track과 blend
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import KFold
import json, time, subprocess, sys
from pathlib import Path

def resolve_base():
    here = Path(__file__).resolve().parent
    if (here / "open (1)" / "train.csv").exists():
        return here
    raise FileNotFoundError("open (1)/train.csv not found")

BASE        = resolve_base()
DATA_DIR    = BASE / "open (1)"
OUTPUT_DIR  = Path(__file__).parent / "submission_output_v5_lstm"
STRESS_PATH = BASE / "internal_stress_scenario_ids.csv"
LOG_OOF_PATH = Path(__file__).parent / "submission_output_v5_log_tree" / "oof_for_validation.csv"
LOG_SUB_PATH = Path(__file__).parent / "submission_output_v5_log_tree" / "submission_log_only.csv"

OUTPUT_DIR.mkdir(exist_ok=True)

# M4 Pro MPS 우선, 없으면 CPU
if torch.backends.mps.is_available():
    DEVICE = "mps"
elif torch.cuda.is_available():
    DEVICE = "cuda"
else:
    DEVICE = "cpu"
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
    "robot_active","battery_mean","charge_queue_length",
    "fault_count_15m","robot_charging",
]


def make_features(df, layout_df):
    """v15와 동일"""
    df = df.copy()
    df["__n__"] = df["ID"].str.extract(r"(\d+)", expand=False).fillna("0").astype(int)
    df = df.sort_values(["scenario_id","__n__"]).reset_index(drop=True)
    df = df.merge(layout_df, on="layout_id", how="left")
    df["time_idx"]       = df.groupby("scenario_id").cumcount()
    df["time_frac"]      = df["time_idx"] / 24.0
    df["time_remaining"] = 24 - df["time_idx"]

    orig_num = [c for c in df.select_dtypes(include="number").columns
                if c not in {"avg_delay_minutes_next_30m","__n__","time_idx","time_frac","time_remaining"}]
    missing_flags = []
    for c in orig_num:
        if df[c].isna().any():
            df[f"{c}__is_missing"] = df[c].isna().astype(np.float32)
            missing_flags.append(f"{c}__is_missing")
    if missing_flags:
        df["missing_ratio"] = df[missing_flags].mean(axis=1)
        df["sc_missing_ratio"] = df.groupby("scenario_id")["missing_ratio"].transform("mean")

    num_cols = [c for c in df.select_dtypes(include="number").columns
                if c not in {"avg_delay_minutes_next_30m","__n__"}]
    for c in num_cols:
        if df[c].isna().any():
            df[c] = df[c].fillna(df[c].median())

    grp = df.groupby("scenario_id")

    for col in SEQ_COLS:
        if col not in df.columns: continue
        g = grp[col]
        lag1 = g.shift(1).fillna(0)
        df[f"{col}__lag1"]  = lag1
        df[f"{col}__diff1"] = df[col] - lag1
        df[f"{col}__lead1"] = g.shift(-1).fillna(0)

    for col in ["order_inflow_15m","robot_active","congestion_score",
                "charge_queue_length","fault_count_15m","pack_utilization",
                "robot_charging","battery_mean"]:
        if col not in df.columns: continue
        lag_vals = grp[col].shift(1)
        df[f"{col}__roll3"]    = lag_vals.transform(lambda x: x.rolling(3, min_periods=1).mean())
        df[f"{col}__rollmax3"] = lag_vals.transform(lambda x: x.rolling(3, min_periods=1).max())
        df[f"{col}__roll5"]    = lag_vals.transform(lambda x: x.rolling(5, min_periods=1).mean())

    for col in EXP_COLS:
        if col not in df.columns: continue
        df[f"{col}__expmean"] = (grp[col].shift(1).fillna(0)
                                 .transform(lambda x: x.ewm(alpha=0.3, adjust=False).mean()))

    if "order_inflow_15m" in df.columns and "robot_active" in df.columns:
        eff = df["robot_active"] * (1 - df["congestion_score"].clip(0,100)/100)
        df["eff_cap"]   = eff
        df["cum_in"]    = grp["order_inflow_15m"].cumsum()
        df["cum_cap"]   = grp["eff_cap"].cumsum()
        df["queue_est"] = (df["cum_in"] - df["cum_cap"]).clip(lower=0)
        df["load_rt"]   = df["order_inflow_15m"] / eff.clip(lower=0.1)

    if "charger_count" in df.columns:
        df["charger_util"]       = df["robot_charging"] / df["charger_count"].clip(lower=1)
        df["charge_queue_ratio"] = df["charge_queue_length"] / df["charger_count"].clip(lower=1)

    if "robot_total" in df.columns:
        df["robot_util"] = df["robot_active"] / df["robot_total"].clip(lower=1)

    if "pack_station_count" in df.columns:
        df["order_per_station"] = df["order_inflow_15m"] / df["pack_station_count"].clip(lower=1)

    if "battery_mean" in df.columns:
        df["battery_below_44"] = (44.0 - df["battery_mean"]).clip(lower=0)

    if "pack_utilization" in df.columns:
        pu = df["pack_utilization"].clip(0, 0.99)
        df["pack_saturation"] = 1.0 / (1.0 - pu).clip(lower=0.01)
        if "order_per_station" in df.columns:
            df["pack_sat_x_order"] = df["pack_saturation"] * df["order_per_station"]

    for col in SEQ_COLS:
        if col not in df.columns: continue
        df[f"{col}__sm"] = grp[col].transform("mean")

    if "layout_type" in df.columns:
        cats = sorted(layout_df["layout_type"].dropna().astype(str).unique())
        dum  = pd.get_dummies(pd.Categorical(df["layout_type"].astype(str), categories=cats),
                              prefix="lt", dummy_na=False).astype(np.float32)
        df = pd.concat([df, dum], axis=1)

    return df


def to_tensor(df, feat_cols, T=25):
    n = len(df)
    assert n % T == 0, f"n={n} not divisible by T={T}"
    return df[feat_cols].fillna(0).values.astype(np.float32).reshape(n // T, T, -1)


class ScenDS(Dataset):
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
    def __len__(self): return len(self.X)
    def __getitem__(self, i): return self.X[i], self.y[i]


class BiLSTM(nn.Module):
    def __init__(self, D, H=128, layers=2, drop=0.10):
        super().__init__()
        self.proj = nn.Linear(D, H)
        self.lstm = nn.LSTM(H, H, layers, bidirectional=True,
                            batch_first=True,
                            dropout=drop if layers > 1 else 0.0)
        self.norm = nn.LayerNorm(H * 2)
        self.head = nn.Sequential(
            nn.Linear(H * 2, 64), nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(64, 1))

    def forward(self, x):
        x = self.proj(x)
        h, _ = self.lstm(x)
        return self.head(self.norm(h)).squeeze(-1)


def train_fold(X_tr, y_log_tr, X_va, y_log_va, D, epochs=80, bs=64, patience=15):
    ld_tr = DataLoader(ScenDS(X_tr, y_log_tr), batch_size=bs, shuffle=True)
    ld_va = DataLoader(ScenDS(X_va, y_log_va), batch_size=bs, shuffle=False)

    model = BiLSTM(D).to(DEVICE)
    opt   = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    best_mae, no_imp, best_oof = 1e9, 0, None
    for ep in range(epochs):
        model.train()
        for xb, yb in ld_tr:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            torch.mean(torch.abs(model(xb) - yb)).backward()
            opt.step()
        sched.step()

        model.eval()
        preds = []
        with torch.no_grad():
            for xb, _ in ld_va:
                preds.append(model(xb.to(DEVICE)).cpu().numpy())
        oof_log = np.concatenate(preds, 0)
        oof_raw = np.expm1(oof_log).clip(0)
        mae = float(np.mean(np.abs(oof_raw - np.expm1(y_log_va))))

        if mae < best_mae:
            best_mae, no_imp, best_oof = mae, 0, oof_raw.copy()
        else:
            no_imp += 1
            if no_imp >= patience:
                break

        if ep % 20 == 0:
            print(f"      ep {ep:3d}: mae={mae:.3f}  best={best_mae:.3f}")

    return best_mae, best_oof, model


def predict_model(model, X_te_n, bs=256):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X_te_n), bs):
            xb = torch.FloatTensor(X_te_n[i:i+bs]).to(DEVICE)
            preds.append(model(xb).cpu().numpy())
    return np.expm1(np.concatenate(preds, 0)).clip(0)


def smae(sc_ids, y_true, pred, stress_path):
    if not stress_path.exists(): return None
    ids = set(pd.read_csv(stress_path)["scenario_id"].unique())
    mask = np.array([s in ids for s in sc_ids])
    return float(np.mean(np.abs(y_true[mask] - np.clip(pred[mask], 0, None)))) if mask.sum() else None


def run_validation(oof_csv, out_json):
    tl = Path(__file__).parent / "train_layout_map.csv"
    te = Path(__file__).parent / "test_layout_ids.csv"
    if not (tl.exists() and te.exists()): return None
    r = subprocess.run([
        sys.executable, str(Path(__file__).parent / "local_validation_metrics.py"),
        "--preds", str(oof_csv), "--stress-scenarios", str(STRESS_PATH),
        "--train-layout", str(tl), "--test-layout", str(te), "--out-json", str(out_json),
    ], capture_output=True, text=True)
    return json.loads(r.stdout) if r.returncode == 0 else None


def main():
    t0 = time.time()
    print("=" * 70)
    print(f"V5 LSTM (BiLSTM, device={DEVICE})")
    print("=" * 70)

    train_df  = pd.read_csv(DATA_DIR / "train.csv")
    test_df   = pd.read_csv(DATA_DIR / "test.csv")
    layout_df = pd.read_csv(DATA_DIR / "layout_info.csv")
    sample    = pd.read_csv(DATA_DIR / "sample_submission.csv")

    print("[1] Feature engineering...")
    tr_df = make_features(train_df, layout_df)
    te_df = make_features(test_df,  layout_df)

    excl = {"ID","scenario_id","layout_id","avg_delay_minutes_next_30m","layout_type","__n__"}
    feat_cols = [c for c in tr_df.columns
                 if c not in excl and not pd.api.types.is_object_dtype(tr_df[c])]
    for col in feat_cols:
        if col not in te_df.columns: te_df[col] = 0.0

    T = 25
    X_all  = to_tensor(tr_df, feat_cols, T)
    y_all  = tr_df["avg_delay_minutes_next_30m"].values.astype(np.float32).reshape(-1, T)
    X_test = to_tensor(te_df, feat_cols, T)
    scen_ids_tr = tr_df.iloc[::T]["scenario_id"].values
    test_scen_ids = te_df.iloc[::T]["scenario_id"].values
    D = X_all.shape[2]
    print(f"  Train: {X_all.shape}  Test: {X_test.shape}  D={D}")

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_all = np.zeros_like(y_all)
    test_preds = []

    print("[2] Training (5-fold)...")
    for fold, (tr_idx, va_idx) in enumerate(kf.split(X_all)):
        print(f"\n  === Fold {fold+1}/5 ===")
        mu  = X_all[tr_idx].mean(axis=(0,1), keepdims=True)
        sig = X_all[tr_idx].std( axis=(0,1), keepdims=True) + 1e-8
        X_tr_n = (X_all[tr_idx] - mu) / sig
        X_va_n = (X_all[va_idx] - mu) / sig
        X_te_n = (X_test        - mu) / sig

        y_log_tr = np.log1p(y_all[tr_idx].clip(0))
        y_log_va = np.log1p(y_all[va_idx].clip(0))

        best_mae, best_oof, model = train_fold(X_tr_n, y_log_tr, X_va_n, y_log_va, D)
        oof_all[va_idx] = best_oof
        test_preds.append(predict_model(model, X_te_n))

        cv = float(np.mean(np.abs(best_oof - y_all[va_idx])))
        print(f"  Fold {fold+1}: CV={cv:.4f}  max_pred={best_oof.max():.1f}")

    oof_flat = oof_all.flatten()
    y_flat   = y_all.flatten()
    cv_mae   = float(np.mean(np.abs(oof_flat - y_flat)))
    print(f"\n  LSTM overall CV: {cv_mae:.4f}")
    print(f"  OOF max pred: {oof_flat.max():.1f}")

    # OOF stress MAE
    sc_ids_flat = np.repeat(scen_ids_tr, T)
    lstm_stress = smae(sc_ids_flat, y_flat, oof_flat, STRESS_PATH)
    print(f"  LSTM stress MAE: {lstm_stress:.4f}" if lstm_stress else "  LSTM stress: N/A")

    # test prediction → sample 순서 정렬
    final = np.mean(test_preds, axis=0)   # (2000, 25)
    id_to_scen = dict(zip(te_df["ID"], te_df["scenario_id"]))
    id_to_ti   = dict(zip(te_df["ID"], te_df["time_idx"]))
    scen_to_i  = {s: i for i, s in enumerate(test_scen_ids)}
    test_lstm_ordered = np.array([
        final[scen_to_i[id_to_scen[rid]], int(id_to_ti[rid])]
        for rid in sample["ID"]
    ])

    sub_lstm = sample.copy()
    sub_lstm["avg_delay_minutes_next_30m"] = test_lstm_ordered.clip(0)
    sub_lstm.to_csv(OUTPUT_DIR / "submission_lstm_only.csv", index=False)
    print(f"  LSTM test: mean={test_lstm_ordered.mean():.4f}  max={test_lstm_ordered.max():.4f}")

    # v5 log OOF / test 로드 + blend 탐색
    print("\n[3] Blend 탐색 (v5 log × (1-α) + LSTM × α)...")
    log_oof_df = pd.read_csv(LOG_OOF_PATH)
    oof_log = log_oof_df["pred_raw"].values
    log_sub = pd.read_csv(LOG_SUB_PATH)
    test_log_ordered = log_sub["avg_delay_minutes_next_30m"].values

    print(f"  {'alpha':>5}  stress_mae  max_pred")
    best_alpha, best_sv, best_blend_oof = None, float("inf"), None
    for alpha in np.arange(0.10, 0.61, 0.10):
        bo = (1 - alpha) * oof_log + alpha * oof_flat
        sv = smae(log_oof_df["scenario_id"].values, log_oof_df["y_true_raw"].values, bo, STRESS_PATH)
        marker = " ★" if sv < best_sv else ""
        print(f"  {alpha:.2f}   {sv:.4f}    {bo.max():.1f}{marker}")
        if sv < best_sv:
            best_sv, best_alpha, best_blend_oof = sv, alpha, bo.copy()

    print(f"\n  Best alpha={best_alpha:.2f}  stress={best_sv:.4f}  (internal best: 12.2585)")

    # 검증
    oof_val_df = pd.DataFrame({
        "scenario_id":   log_oof_df["scenario_id"].values,
        "scenario_step": log_oof_df["scenario_step"].values,
        "y_true_raw":    log_oof_df["y_true_raw"].values,
        "pred_raw":      best_blend_oof,
    })
    oof_val_df.to_csv(OUTPUT_DIR / "oof_blend_for_validation.csv", index=False)
    metrics = run_validation(OUTPUT_DIR / "oof_blend_for_validation.csv",
                             OUTPUT_DIR / "metric_result.json")
    if metrics:
        print(f"\n  stress_mae: {metrics['stress_mae']:.4f}  (internal best: 12.2585)")
        print(f"  hybrid_mae: {metrics['hybrid_mae']:.4f}  (internal best: 9.0621)")
        print(f"  q99_bias:   {metrics.get('q99_bias','N/A')}")
        print(f"  pred_max:   {metrics.get('pred_max','N/A')}")

    # 제출 파일
    blend_test = (1 - best_alpha) * test_log_ordered + best_alpha * test_lstm_ordered
    sub = sample.copy()
    sub["avg_delay_minutes_next_30m"] = blend_test.clip(0)
    sub.to_csv(OUTPUT_DIR / "submission.csv", index=False)
    assert sub["avg_delay_minutes_next_30m"].isna().sum() == 0
    assert len(sub) == len(sample)
    print(f"\n  submission: mean={blend_test.mean():.4f}  max={blend_test.max():.4f}  ✅")

    elapsed = (time.time() - t0) / 60
    summary = {
        "version": "v5_lstm+v5_log_blend",
        "device": DEVICE,
        "best_alpha": float(best_alpha),
        "stress_mae_blend": best_sv,
        "lstm_stress_mae": lstm_stress,
        "lstm_cv_mae": cv_mae,
        "n_features": D,
        "elapsed_min": elapsed,
        "baselines": {"internal_best_stress": 12.258472101290236, "internal_best_hybrid": 9.062095712312988},
        "full_metrics": metrics,
    }
    with open(OUTPUT_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 70)
    delta = best_sv - 12.258472101290236
    verdict = "✅ 개선 → 제출 후보" if delta < 0 else f"⚠️ 미개선 ({delta:+.4f})"
    print(f"  최종: stress {best_sv:.4f} (log+raw 대비 {delta:+.4f}) → {verdict}")
    print(f"  elapsed: {elapsed:.1f} min")
    print("=" * 70)


if __name__ == "__main__":
    main()
