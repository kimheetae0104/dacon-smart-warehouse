"""
Low-value Over-prediction Analysis
===================================
[0-5] bucket: N=75049, bias=+2.8, MAE=2.97
If we can halve the bias: save ~75049 * 1.4 / 250000 = 0.42 MAE

Strategy: Identify features that distinguish y<5 samples
and apply post-processing calibration for "calm" scenarios.
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from pathlib import Path

DATA_DIR = Path("./open (1)")

def main():
    # Load data
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    df = train_df.copy()
    df["__n__"] = df["ID"].str.extract(r"(\d+)", expand=False).fillna("0").astype(int)
    df = df.sort_values(["scenario_id","__n__"]).reset_index(drop=True)
    y = df["avg_delay_minutes_next_30m"].values

    # Load best OOF blend
    oof_files = {
        "V7": "./submission_output_v7_tree/oof_v7.npy",
    }

    # Try to find best available OOF
    blend_oof = None
    for name, path in oof_files.items():
        if Path(path).exists():
            blend_oof = np.load(path)
            print(f"Loaded {name} OOF: CV={np.abs(blend_oof-y).mean():.4f}")
            break

    # Also try V8
    v8_path = "./submission_output_v8_tree/oof_v8.npy"
    if Path(v8_path).exists():
        v8_oof = np.load(v8_path)
        print(f"V8 OOF: CV={np.abs(v8_oof-y).mean():.4f}")
        blend_oof = v8_oof

    # Try the 4-model blend from submission
    # We need to reconstruct the blend
    model_paths = {
        "V7_tree":    "./submission_output_v7_tree/oof_v7.npy",
        "LSTM":       "./submission_output_lstm_zscore/oof_predictions.npy",
        "Trans_V1":   "./submission_output_transformer_v1/oof_predictions.npy",
        "Trans_V3":   "./submission_output_transformer_v3_log/oof_predictions.npy",
    }

    loaded = {}
    for name, path in model_paths.items():
        if Path(path).exists():
            loaded[name] = np.load(path)

    if len(loaded) >= 2:
        # Use best known blend: V7×0.35+LSTM×0.15+TV1×0.15+TV3×0.35
        if "V7_tree" in loaded and "Trans_V3" in loaded:
            if "LSTM" in loaded and "Trans_V1" in loaded:
                blend_oof = (0.35*loaded["V7_tree"] + 0.15*loaded["LSTM"] +
                            0.15*loaded["Trans_V1"] + 0.35*loaded["Trans_V3"])
            else:
                blend_oof = 0.5*loaded["V7_tree"] + 0.5*loaded["Trans_V3"]
            print(f"4-model blend OOF: CV={np.abs(blend_oof-y).mean():.4f}")

    if blend_oof is None:
        print("No OOF found!"); return

    print(f"\n=== Current Bias Analysis ===")
    bins = [0, 5, 15, 30, 60, 100, 200, 800]
    for i in range(len(bins)-1):
        mask = (y >= bins[i]) & (y < bins[i+1])
        if mask.sum() == 0: continue
        pred = blend_oof[mask]; true = y[mask]
        mae = np.abs(pred - true).mean(); bias = (pred - true).mean()
        print(f"[{bins[i]:4d}-{bins[i+1]:4d}]: N={mask.sum():6d}, bias={bias:+.2f}, MAE={mae:.4f}")

    # Analyze [0-5] group specifically
    low_mask = y < 5
    print(f"\n=== y<5 Analysis ===")
    print(f"N samples: {low_mask.sum()}")
    print(f"Mean y: {y[low_mask].mean():.3f}")
    print(f"Mean pred: {blend_oof[low_mask].mean():.3f}")
    print(f"Bias: {(blend_oof[low_mask] - y[low_mask]).mean():.3f}")
    print(f"MAE: {np.abs(blend_oof[low_mask] - y[low_mask]).mean():.3f}")

    # Distribution of predictions for y<5 samples
    preds_low = blend_oof[low_mask]
    print(f"\nPrediction distribution for y<5 samples:")
    for threshold in [2, 4, 6, 8, 10, 15, 20]:
        pct = (preds_low < threshold).mean() * 100
        print(f"  pred < {threshold}: {pct:.1f}%")

    # What features distinguish y<5 from y>5?
    print(f"\n=== Feature Analysis: y<5 vs y>5 ===")
    feature_cols = [c for c in df.columns if c not in
                   ['ID','scenario_id','avg_delay_minutes_next_30m','__n__']]

    # Available numeric features
    numeric_cols = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()

    # Top distinguishing features
    from scipy import stats
    differences = []
    for col in numeric_cols[:50]:  # Check first 50 numeric features
        try:
            v_low = df.loc[low_mask, col].dropna()
            v_high = df.loc[~low_mask, col].dropna()
            if len(v_low) < 10 or len(v_high) < 10: continue
            # Normalized difference
            diff = (v_low.mean() - v_high.mean()) / (v_low.std() + v_high.std() + 1e-8)
            differences.append((col, diff, v_low.mean(), v_high.mean()))
        except:
            pass

    differences.sort(key=lambda x: abs(x[1]), reverse=True)
    print("Most distinguishing features (y<5 vs y>=5):")
    for col, diff, mean_low, mean_high in differences[:15]:
        print(f"  {col:40s}: low={mean_low:.3f}, high={mean_high:.3f}, diff={diff:+.3f}")

    # Can we build a simple rule to reduce over-prediction for y<5?
    # Hypothesis: samples with y<5 have very low pack_utilization or order_inflow
    print("\n=== Rule-based Correction Analysis ===")

    # Key features for "calm" detection
    calm_features = ['pack_utilization', 'order_inflow_15m', 'congestion_score',
                     'robot_util', 'charger_util']
    available_calm = [f for f in calm_features if f in df.columns]
    print(f"Available calm features: {available_calm}")

    if available_calm:
        for thresh_pct in [0.1, 0.2, 0.3, 0.4]:
            # "Calm" if ALL features below threshold percentile
            calm_mask = np.ones(len(df), dtype=bool)
            for feat in available_calm:
                thresh = np.percentile(df[feat].fillna(0), thresh_pct * 100)
                calm_mask &= (df[feat].fillna(0) < thresh)

            if calm_mask.sum() == 0: continue

            y_calm = y[calm_mask]
            pred_calm = blend_oof[calm_mask]
            actual_low_in_calm = (y_calm < 5).mean()
            mae_orig = np.abs(pred_calm - y_calm).mean()

            # Apply scaling: multiply predictions by 0.3 for calm samples
            for scale in [0.1, 0.2, 0.3, 0.5]:
                new_pred = blend_oof.copy()
                new_pred[calm_mask] *= scale
                mae_new = np.abs(new_pred - y).mean()
                print(f"  calm@p{thresh_pct*100:.0f} (N={calm_mask.sum()}, {actual_low_in_calm*100:.0f}%y<5): scale={scale} → CV={mae_new:.4f}")

    # Prediction histogram for y<5 samples
    print(f"\n=== Under what conditions does pred deviate from y for y<5? ===")
    low_df = df[low_mask].copy()
    low_df['pred'] = blend_oof[low_mask]
    low_df['error'] = low_df['pred'] - y[low_mask]

    print("Worst over-predictions (pred >> y) in y<5 bucket:")
    worst = low_df.nlargest(10, 'error')[['pred','avg_delay_minutes_next_30m','error'] + available_calm[:3]]
    print(worst.to_string())

    # Time step analysis: do early time steps have worse over-prediction?
    print(f"\n=== Time step analysis for y<5 ===")
    low_df['time_idx'] = low_df['__n__']
    for t in range(0, 25, 5):
        mask_t = low_df['time_idx'] == t
        if mask_t.sum() < 10: continue
        bias_t = low_df.loc[mask_t, 'error'].mean()
        mae_t = low_df.loc[mask_t, 'error'].abs().mean()
        print(f"  t={t:2d}: N={mask_t.sum()}, bias={bias_t:+.2f}, MAE={mae_t:.2f}")

    # Scenario-level analysis
    print(f"\n=== Scenario-level: do some scenarios have consistently y<5? ===")
    sc_y_mean = df.groupby('scenario_id')['avg_delay_minutes_next_30m'].mean()
    sc_pred_mean = df.copy()
    sc_pred_mean['pred'] = blend_oof
    sc_pred_agg = sc_pred_mean.groupby('scenario_id')['pred'].mean()

    # Scenarios where mean y < 5
    low_sc = sc_y_mean[sc_y_mean < 5].index
    high_sc = sc_y_mean[sc_y_mean >= 5].index
    print(f"Scenarios with mean_y < 5: {len(low_sc)} ({len(low_sc)/len(sc_y_mean)*100:.1f}%)")
    print(f"Scenarios with mean_y >= 5: {len(high_sc)} ({len(high_sc)/len(sc_y_mean)*100:.1f}%)")

    if len(low_sc) > 0:
        pred_low_sc = sc_pred_agg[low_sc]
        y_low_sc = sc_y_mean[low_sc]
        print(f"Mean pred for low scenarios: {pred_low_sc.mean():.2f}")
        print(f"Mean y for low scenarios: {y_low_sc.mean():.2f}")
        print(f"Scenario-level over-prediction: +{(pred_low_sc - y_low_sc).mean():.2f}")

    # What if we apply scenario-level correction?
    # For scenarios with sc_mean_y < threshold, scale down predictions
    print("\n=== Scenario-level correction (use scenario mean prediction as proxy) ===")
    df['pred'] = blend_oof
    sc_pred_mean_val = df.groupby('scenario_id')['pred'].mean()
    df['sc_pred_mean'] = df['scenario_id'].map(sc_pred_mean_val)

    for pred_thresh in [3, 4, 5, 6, 8]:
        for scale in [0.2, 0.4, 0.6]:
            sc_low_mask_train = df['sc_pred_mean'] < pred_thresh
            new_pred = blend_oof.copy()
            new_pred[sc_low_mask_train] *= scale
            cv = np.abs(new_pred - y).mean()
            print(f"  sc_pred_mean<{pred_thresh}, scale={scale}: CV={cv:.4f} (N={sc_low_mask_train.sum()})")

    # Time-based correction: if prediction at t=24 (final) is low, all are calm
    print("\n=== Final time-step prediction as proxy for calm scenario ===")
    # Get t=24 predictions
    t24_mask = df['__n__'] == 24
    t24_preds = {}
    for idx, row in df[t24_mask].iterrows():
        t24_preds[row['scenario_id']] = blend_oof[idx]
    df['t24_pred'] = df['scenario_id'].map(t24_preds)

    for pred_thresh in [2, 3, 5, 8, 10]:
        for scale in [0.3, 0.5, 0.7]:
            calm_sc = df['t24_pred'] < pred_thresh
            new_pred = blend_oof.copy()
            new_pred[calm_sc] *= scale
            cv = np.abs(new_pred - y).mean()
            n_samples = calm_sc.sum()
            y_in_calm_pct = (y[calm_sc] < 5).mean() * 100 if calm_sc.sum() > 0 else 0
            print(f"  t24_pred<{pred_thresh} (N={n_samples}, {y_in_calm_pct:.0f}%y<5), scale={scale}: CV={cv:.4f}")


if __name__ == "__main__":
    main()
