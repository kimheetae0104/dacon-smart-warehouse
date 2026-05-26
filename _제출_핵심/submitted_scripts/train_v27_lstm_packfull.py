"""
V27 LSTM + pack_full features
v5_lstm.py 기반 + pack_full_consec / pack_full_cumsum / sc 통계 추가
(v12에서 tree에만 적용됐던 pack 피처를 LSTM에 적용)
이후 v26 best rule 포스트프로세싱 적용
baseline: V11(blend) stress=9.7296  overall=8.4578
goal:     standalone LSTM stress < 9.70 → post-proc 후 v26(9.6520) 돌파
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import KFold
import json, time, subprocess, sys
from pathlib import Path
import numba

BASE     = Path(__file__).resolve().parent
DATA_DIR = BASE / "open (1)"
OUTPUT_DIR = BASE / "submission_output_v27_lstm_packfull"
STRESS_PATH = BASE / "stress_scenario_ids.csv"

OUTPUT_DIR.mkdir(exist_ok=True)

if torch.backends.mps.is_available():
    DEVICE = "mps"
elif torch.cuda.is_available():
    DEVICE = "cuda"
else:
    DEVICE = "cpu"
print(f"Device: {DEVICE}")

V26_STRESS  = 9.6520
V26_OVERALL = 8.5665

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


@numba.jit(nopython=True)
def _consec_threshold(arr, thr=0.99):
    result = np.zeros(len(arr), dtype=np.float32)
    count = 0
    for i in range(len(arr)):
        if arr[i] >= thr:
            count += 1
        else:
            count = 0
        result[i] = count
    return result


def add_pack_full_features(df):
    """v12_pack_duration의 11개 피처를 DF에 추가"""
    df = df.copy()
    pu = df["pack_utilization"].values.astype(np.float64)
    pack_full = (pu >= 0.99).astype(np.float32)
    df["pack_full"] = pack_full

    df["pack_full_consec"] = df.groupby("scenario_id")["pack_utilization"].transform(
        lambda x: pd.Series(_consec_threshold(x.values.astype(np.float64), 0.99), index=x.index))

    df["pack_full_cumsum"] = df.groupby("scenario_id")["pack_full"].cumsum()
    df["pack_full_sc_mean"] = df.groupby("scenario_id")["pack_full"].transform("mean")
    df["pack_full_sc_count"] = df.groupby("scenario_id")["pack_full"].transform("sum")

    df["pack_full_max_consec_sc"] = df.groupby("scenario_id")["pack_utilization"].transform(
        lambda x: float(_consec_threshold(x.values.astype(np.float64), 0.99).max()))

    df["pack_full_x_order"] = df["pack_full"] * df["order_inflow_15m"]
    df["pack_full_x_order__sc_mean"] = df.groupby("scenario_id")["pack_full_x_order"].transform("mean")
    df["pack_full_x_robots"] = df["pack_full"] * df["robot_active"]

    pack_near = ((pu >= 0.90) & (pu < 0.99)).astype(np.float32)
    df["pack_near_full"] = pack_near
    df["pack_near_full_sc_mean"] = df.groupby("scenario_id")["pack_near_full"].transform("mean")

    # pack 진입/이탈 시그널
    df["pack_full_entering"] = df.groupby("scenario_id")["pack_full"].transform(
        lambda x: x.diff().clip(lower=0).fillna(0))
    df["pack_full_leaving"] = df.groupby("scenario_id")["pack_full"].transform(
        lambda x: (-x.diff()).clip(lower=0).fillna(0))
    return df


def make_features(df, layout_df):
    """v5_lstm.py make_features + pack_full 추가"""
    df = df.copy()
    df["__n__"] = df["ID"].str.extract(r"(\d+)", expand=False).fillna("0").astype(int)
    df = df.sort_values(["scenario_id", "__n__"]).reset_index(drop=True)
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
        pu_clip = df["pack_utilization"].clip(0, 0.99)
        df["pack_saturation"] = 1.0 / (1.0 - pu_clip).clip(lower=0.01)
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

    # ── pack_full 피처 추가 (신규) ──────────────────────────────────────
    df = add_pack_full_features(df)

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

    best_mae, no_imp, best_oof, best_state = 1e9, 0, None, None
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
            best_mae, no_imp = mae, 0
            best_oof = oof_raw.copy()
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_imp += 1
            if no_imp >= patience:
                break

        if ep % 20 == 0:
            print(f"      ep {ep:3d}: mae={mae:.3f}  best={best_mae:.3f}")

    model.load_state_dict(best_state)
    return best_mae, best_oof, model


def predict_model(model, X_te_n, bs=256):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X_te_n), bs):
            xb = torch.FloatTensor(X_te_n[i:i+bs]).to(DEVICE)
            preds.append(model(xb).cpu().numpy())
    return np.expm1(np.concatenate(preds, 0)).clip(0)


def smae_fn(sc_ids, y_true, pred, stress_ids_set):
    mask = np.array([s in stress_ids_set for s in sc_ids])
    if mask.sum() == 0: return None
    return float(np.mean(np.abs(y_true[mask] - np.clip(pred[mask], 0, None))))


def run_validation(oof_csv, out_json):
    tl = BASE / "train_layout_map.csv"
    te = BASE / "test_layout_ids.csv"
    if not (tl.exists() and te.exists()): return None
    r = subprocess.run([
        sys.executable, str(BASE / "local_validation_metrics.py"),
        "--preds", str(oof_csv),
        "--stress-scenarios", str(STRESS_PATH),
        "--train-layout", str(tl),
        "--test-layout", str(te),
        "--out-json", str(out_json),
    ], capture_output=True, text=True, cwd=str(BASE))
    if r.returncode != 0:
        print("  [validation error]", r.stderr[:300])
        return None
    try:
        return json.loads(r.stdout)
    except Exception:
        for line in r.stdout.strip().split("\n"):
            try: return json.loads(line)
            except: pass
        return None


def post_process_uplift(pred_oof, y_true_oof, scen_ids_oof, pred_test, scen_ids_test,
                        stress_ids_set):
    """v26 best rule과 동일한 그리드 탐색으로 최적 업리프트 찾기"""
    sm_mask = np.array([s in stress_ids_set for s in scen_ids_oof])

    # scenario-level sc_pred_max 계산 (OOF)
    oof_df = pd.DataFrame({"scenario_id": scen_ids_oof, "pred_raw": pred_oof})
    oof_df["sc_pred_max"] = oof_df.groupby("scenario_id")["pred_raw"].transform("max")
    proxy_vals_oof = oof_df["sc_pred_max"].values

    V27_STRESS_BASE = float(np.mean(np.abs(y_true_oof[sm_mask] - np.clip(pred_oof[sm_mask],0,None))))
    V27_OVERALL_BASE = float(np.mean(np.abs(y_true_oof - np.clip(pred_oof,0,None))))
    print(f"  V27 base: stress={V27_STRESS_BASE:.4f}  overall={V27_OVERALL_BASE:.4f}")

    best = {"stress_mae": V27_STRESS_BASE, "overall_mae": V27_OVERALL_BASE,
            "proxy_thr": None, "proxy_q": None,
            "pred_lo": None, "pred_hi": None, "scale": None, "rows": 0}

    for pq in [0.90, 0.92, 0.95, 0.97]:
        proxy_thr = float(np.quantile(proxy_vals_oof, pq))
        for pred_lo in [15, 20, 25]:
            for pred_hi in [40, 45, 55]:
                if pred_lo >= pred_hi: continue
                for scale in [1.20, 1.30, 1.50, 1.70, 2.00]:
                    apply_mask = (
                        (proxy_vals_oof >= proxy_thr) &
                        (pred_oof >= pred_lo) &
                        (pred_oof <= pred_hi)
                    )
                    pred_new = pred_oof.copy()
                    pred_new[apply_mask] = pred_oof[apply_mask] * scale
                    sm = float(np.mean(np.abs(y_true_oof[sm_mask] - np.clip(pred_new[sm_mask],0,None))))
                    om = float(np.mean(np.abs(y_true_oof - np.clip(pred_new,0,None))))
                    if om > V27_OVERALL_BASE + 0.10: continue
                    if sm < best["stress_mae"]:
                        best = {"stress_mae": sm, "overall_mae": om,
                                "proxy_thr": proxy_thr, "proxy_q": pq,
                                "pred_lo": pred_lo, "pred_hi": pred_hi,
                                "scale": scale,
                                "rows": int(apply_mask.sum())}

    if best["proxy_thr"] is not None:
        print(f"  Best uplift rule: sc_pred_max≥{best['proxy_thr']:.3f}(q={best['proxy_q']}) "
              f"pred∈[{best['pred_lo']},{best['pred_hi']}] scale={best['scale']} rows={best['rows']}")
        print(f"  After uplift: stress={best['stress_mae']:.4f}  overall={best['overall_mae']:.4f}")
        print(f"  vs v26: stress {best['stress_mae']-V26_STRESS:+.4f}  overall {best['overall_mae']-V26_OVERALL:+.4f}")
    else:
        print(f"  No uplift improvement found. stress={best['stress_mae']:.4f}  overall={best['overall_mae']:.4f}")

    # Apply OOF
    apply_oof = (
        (proxy_vals_oof >= best["proxy_thr"]) &
        (pred_oof >= best["pred_lo"]) &
        (pred_oof <= best["pred_hi"])
    ) if best["proxy_thr"] is not None else np.zeros(len(pred_oof), dtype=bool)
    oof_final = pred_oof.copy()
    if apply_oof.any():
        oof_final[apply_oof] = pred_oof[apply_oof] * best["scale"]

    # Apply test
    sub_df = pd.DataFrame({"scenario_id": scen_ids_test, "pred_raw": pred_test})
    sub_df["sc_pred_max"] = sub_df.groupby("scenario_id")["pred_raw"].transform("max")
    proxy_vals_test = sub_df["sc_pred_max"].values
    apply_test = (
        (proxy_vals_test >= best["proxy_thr"]) &
        (pred_test >= best["pred_lo"]) &
        (pred_test <= best["pred_hi"])
    ) if best["proxy_thr"] is not None else np.zeros(len(pred_test), dtype=bool)
    test_final = pred_test.copy()
    if apply_test.any():
        test_final[apply_test] = pred_test[apply_test] * best["scale"]

    return oof_final, test_final, best


def main():
    t0 = time.time()
    print("=" * 70)
    print(f"V27 LSTM + pack_full features (device={DEVICE})")
    print("=" * 70)

    train_df  = pd.read_csv(DATA_DIR / "train.csv")
    test_df   = pd.read_csv(DATA_DIR / "test.csv")
    layout_df = pd.read_csv(DATA_DIR / "layout_info.csv")
    sample    = pd.read_csv(DATA_DIR / "sample_submission.csv")

    stress_ids = set(pd.read_csv(STRESS_PATH)["scenario_id"].unique())

    print("[1] Feature engineering (pack_full 포함)...")
    tr_df = make_features(train_df, layout_df)
    te_df = make_features(test_df,  layout_df)

    excl = {"ID","scenario_id","layout_id","avg_delay_minutes_next_30m",
            "layout_type","__n__"}
    feat_cols = [c for c in tr_df.columns
                 if c not in excl and not pd.api.types.is_object_dtype(tr_df[c])]
    for col in feat_cols:
        if col not in te_df.columns:
            te_df[col] = 0.0

    # Check new features added
    new_pack_feats = [c for c in feat_cols if "pack_full" in c or "pack_near" in c]
    print(f"  New pack features: {new_pack_feats}")

    T = 25
    X_all  = to_tensor(tr_df, feat_cols, T)
    y_all  = tr_df["avg_delay_minutes_next_30m"].values.astype(np.float32).reshape(-1, T)
    X_test = to_tensor(te_df, feat_cols, T)
    scen_ids_tr   = tr_df.iloc[::T]["scenario_id"].values
    test_scen_ids = te_df.iloc[::T]["scenario_id"].values
    D = X_all.shape[2]
    print(f"  Train: {X_all.shape}  Test: {X_test.shape}  D={D} (v5_lstm D=~350+, new D=~{D})")

    # ── 2. 5-fold LSTM 학습 ──────────────────────────────────────────────
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_all  = np.zeros_like(y_all)
    test_preds = []

    print("\n[2] Training (5-fold BiLSTM)...")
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

        cv  = float(np.mean(np.abs(best_oof - y_all[va_idx])))
        print(f"  Fold {fold+1}: CV={cv:.4f}  max_pred={best_oof.max():.1f}")

    oof_flat = oof_all.flatten()   # (250000,)
    y_flat   = y_all.flatten()
    cv_mae   = float(np.mean(np.abs(oof_flat - y_flat)))
    print(f"\n  LSTM CV overall: {cv_mae:.4f}")

    sc_ids_flat = np.repeat(scen_ids_tr, T)
    lstm_stress = smae_fn(sc_ids_flat, y_flat, oof_flat, stress_ids)
    print(f"  LSTM stress_mae: {lstm_stress:.4f}" if lstm_stress else "  LSTM stress: N/A")
    print(f"  vs V11 base:     {lstm_stress - 9.7296:+.4f}" if lstm_stress else "")

    # test 예측 (sample 순서)
    final_test = np.mean(test_preds, axis=0)   # (2000, 25)
    id_to_scen = dict(zip(te_df["ID"], te_df["scenario_id"]))
    id_to_ti   = dict(zip(te_df["ID"], te_df["time_idx"]))
    scen_to_i  = {s: i for i, s in enumerate(test_scen_ids)}
    test_pred_ordered = np.array([
        final_test[scen_to_i[id_to_scen[rid]], int(id_to_ti[rid])]
        for rid in sample["ID"]
    ])
    test_scen_ordered = np.array([id_to_scen[rid] for rid in sample["ID"]])

    # ── 3. OOF 저장 (raw) ───────────────────────────────────────────────
    print("\n[3] OOF 저장 (raw)...")
    oof_raw_df = pd.DataFrame({
        "scenario_id":   sc_ids_flat,
        "scenario_step": tr_df["time_idx"].values + 1,  # 1-indexed
        "y_true_raw":    y_flat,
        "pred_raw":      oof_flat,
    })
    oof_raw_df.to_csv(OUTPUT_DIR / "oof_raw.csv", index=False)

    # ── 4. 포스트프로세싱 ─────────────────────────────────────────────────
    print("\n[4] 포스트프로세싱 (v26 style)...")
    oof_final, test_final, best_rule = post_process_uplift(
        oof_flat, y_flat, sc_ids_flat,
        test_pred_ordered, test_scen_ordered,
        stress_ids
    )

    # ── 5. 최종 OOF 저장 및 검증 ─────────────────────────────────────────
    print("\n[5] 최종 OOF 저장 및 검증...")
    oof_val_df = pd.DataFrame({
        "scenario_id":   sc_ids_flat,
        "scenario_step": tr_df["time_idx"].values + 1,
        "y_true_raw":    y_flat,
        "pred_raw":      oof_final,
    })
    oof_val_df.to_csv(OUTPUT_DIR / "oof_for_validation.csv", index=False)
    metrics = run_validation(OUTPUT_DIR / "oof_for_validation.csv",
                             OUTPUT_DIR / "metric_result.json")
    if metrics:
        sm = metrics["stress_mae"]
        om = metrics["overall_mae"]
        hm = metrics["hybrid_mae"]
        print(f"  stress_mae:  {sm:.4f}  (v26: {V26_STRESS})  {sm-V26_STRESS:+.4f} {'✅' if sm<V26_STRESS else '❌'}")
        print(f"  overall_mae: {om:.4f}  (v26: {V26_OVERALL})  {om-V26_OVERALL:+.4f}")
        print(f"  hybrid_mae:  {hm:.4f}")
        stress_final = sm
    else:
        stress_final = best_rule["stress_mae"]
        print(f"  ⚠ 검증 실패 → raw: stress={stress_final:.4f}")

    # ── 6. Submission 생성 ───────────────────────────────────────────────
    print("\n[6] Submission 생성...")
    sub_out = sample.copy()
    sub_out["avg_delay_minutes_next_30m"] = np.clip(test_final, 0, None)
    sub_out.to_csv(OUTPUT_DIR / "submission.csv", index=False)
    assert sub_out["avg_delay_minutes_next_30m"].isna().sum() == 0
    assert len(sub_out) == 50000
    print(f"  submission: mean={test_final.mean():.4f}  max={test_final.max():.4f}  ✅")

    elapsed = (time.time() - t0) / 60
    verdict = "✅ 개선" if stress_final < V26_STRESS else "❌ 미개선"

    summary = {
        "version": "v27_lstm_packfull",
        "device": DEVICE,
        "n_features": D,
        "lstm_cv_mae": cv_mae,
        "lstm_stress_mae": lstm_stress,
        "stress_mae_final": stress_final,
        "v26_stress_mae": V26_STRESS,
        "delta_v26": stress_final - V26_STRESS,
        "best_uplift_rule": best_rule,
        "elapsed_min": elapsed,
        "full_metrics": metrics,
    }
    with open(OUTPUT_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 70)
    print("V27 완료")
    print("=" * 70)
    print(f"  LSTM standalone: stress={lstm_stress:.4f}  overall={cv_mae:.4f}")
    print(f"  After uplift:    stress={stress_final:.4f}  {stress_final-V26_STRESS:+.4f} {verdict}")
    print(f"  elapsed:         {elapsed:.1f} min")


if __name__ == "__main__":
    main()
