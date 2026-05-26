"""
Final Ensemble Analysis
=======================
모든 모델 OOF를 로드하여 최적 앙상블 탐색
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, json
from pathlib import Path
from itertools import product

DATA_DIR = Path("./open (1)")

def main():
    # 훈련 데이터 정렬 y 로드
    train_df  = pd.read_csv(DATA_DIR / "train.csv")
    sample    = pd.read_csv(DATA_DIR / "sample_submission.csv")
    df = train_df.copy()
    df["__n__"] = df["ID"].str.extract(r"(\d+)", expand=False).fillna("0").astype(int)
    df = df.sort_values(["scenario_id","__n__"]).reset_index(drop=True)
    y = df["avg_delay_minutes_next_30m"].values

    # 모델 OOF 로드 (존재하는 것만)
    models = {}
    model_paths = {
        "V7_tree":    ("./submission_output_v7_tree/oof_v7.npy",
                       "./submission_output_v7_tree/test_v7.npy"),
        "LSTM_zscore":("./submission_output_lstm_zscore/oof_predictions.npy",
                       "./submission_output_lstm_zscore/test_predictions.npy"),
        "Trans_V1":   ("./submission_output_transformer_v1/oof_predictions.npy",
                       "./submission_output_transformer_v1/test_predictions.npy"),
        "Trans_V3":   ("./submission_output_transformer_v3_log/oof_predictions.npy",
                       "./submission_output_transformer_v3_log/test_predictions.npy"),
        "V8_tree":    ("./submission_output_v8_tree/oof_v8.npy",
                       "./submission_output_v8_tree/test_v8.npy"),
    }

    for name, (oof_p, test_p) in model_paths.items():
        if Path(oof_p).exists() and Path(test_p).exists():
            models[name] = {
                "oof":  np.load(oof_p),
                "test": np.load(test_p)
            }
            cv = np.abs(models[name]["oof"] - y).mean()
            print(f"Loaded {name}: CV={cv:.4f}, max={models[name]['oof'].max():.1f}")
        else:
            print(f"Not found: {name}")

    if not models:
        print("No models loaded!"); return

    model_names = list(models.keys())
    print(f"\nAvailable models: {model_names}")

    # Individual performance
    print("\n=== Individual CV ===")
    for name in model_names:
        cv = np.abs(models[name]["oof"] - y).mean()
        print(f"  {name}: {cv:.4f}")

    # Pairwise correlation
    print("\n=== Pairwise Correlation (OOF) ===")
    for i, n1 in enumerate(model_names):
        for j, n2 in enumerate(model_names):
            if i < j:
                corr = np.corrcoef(models[n1]["oof"], models[n2]["oof"])[0,1]
                print(f"  {n1} vs {n2}: {corr:.4f}")

    # Grid search for best blend
    print("\n=== Blend Search ===")
    best_cv, best_w = 1e9, None

    if len(model_names) == 2:
        n1, n2 = model_names
        for w1 in np.arange(0.1, 1.0, 0.05):
            w2 = 1.0 - w1
            blend = w1*models[n1]["oof"] + w2*models[n2]["oof"]
            cv = np.abs(blend - y).mean()
            if cv < best_cv:
                best_cv, best_w = cv, {n1: w1, n2: w2}
    elif len(model_names) == 3:
        n1, n2, n3 = model_names
        for w1 in np.arange(0.15, 0.65, 0.05):
            for w2 in np.arange(0.10, 0.45, 0.05):
                w3 = round(1.0 - w1 - w2, 2)
                if w3 < 0.10 or w3 > 0.55: continue
                blend = w1*models[n1]["oof"] + w2*models[n2]["oof"] + w3*models[n3]["oof"]
                cv = np.abs(blend - y).mean()
                if cv < best_cv:
                    best_cv, best_w = cv, {n1: w1, n2: w2, n3: w3}
    elif len(model_names) >= 4:
        n1, n2, n3, n4 = model_names[:4]
        for w1 in np.arange(0.20, 0.55, 0.05):
            for w2 in np.arange(0.05, 0.30, 0.05):
                for w3 in np.arange(0.05, 0.35, 0.05):
                    w4 = round(1.0 - w1 - w2 - w3, 2)
                    if w4 < 0.05 or w4 > 0.40: continue
                    blend = w1*models[n1]["oof"] + w2*models[n2]["oof"] + w3*models[n3]["oof"] + w4*models[n4]["oof"]
                    cv = np.abs(blend - y).mean()
                    if cv < best_cv:
                        best_cv, best_w = cv, {n1: w1, n2: w2, n3: w3, n4: w4}
        # Also include 5th model if available
        if len(model_names) >= 5:
            n5 = model_names[4]
            for w1 in np.arange(0.20, 0.55, 0.05):
                for w2 in np.arange(0.05, 0.25, 0.05):
                    for w3 in np.arange(0.05, 0.30, 0.05):
                        for w4 in np.arange(0.05, 0.25, 0.05):
                            w5 = round(1.0 - w1 - w2 - w3 - w4, 2)
                            if w5 < 0.05 or w5 > 0.30: continue
                            blend = (w1*models[n1]["oof"] + w2*models[n2]["oof"] +
                                    w3*models[n3]["oof"] + w4*models[n4]["oof"] + w5*models[n5]["oof"])
                            cv = np.abs(blend - y).mean()
                            if cv < best_cv:
                                best_cv, best_w = cv, {n1:w1, n2:w2, n3:w3, n4:w4, n5:w5}

    print(f"Best blend CV: {best_cv:.4f}")
    print(f"Best weights: {best_w}")

    # Bias analysis for best blend
    best_blend_oof = sum(best_w[n]*models[n]["oof"] for n in best_w)
    print("\n=== Best Blend Bias Analysis ===")
    bins = [0, 5, 15, 30, 60, 100, 200, 800]
    for i in range(len(bins)-1):
        mask = (y >= bins[i]) & (y < bins[i+1])
        if mask.sum() == 0: continue
        pred = best_blend_oof[mask]; true = y[mask]
        mae = np.abs(pred - true).mean(); bias = (pred - true).mean()
        max_p = pred.max()
        print(f"[{bins[i]:4d}-{bins[i+1]:4d}]: N={mask.sum():6d}, "
              f"bias={bias:+.1f}, MAE={mae:.2f}, max_pred={max_p:.1f}")

    # Generate submission
    te_idx = {row["ID"]: idx for idx, row in df.iterrows() if row["ID"] in set(sample["ID"])}

    # For test predictions, need to map properly
    # Assumes test arrays are in the same order as test_df sorted by scenario_id, time_idx
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    te_df = test_df.copy()
    te_df["__n__"] = te_df["ID"].str.extract(r"(\d+)", expand=False).fillna("0").astype(int)
    te_df = te_df.sort_values(["scenario_id","__n__"]).reset_index(drop=True)
    id_to_te_idx = {row["ID"]: idx for idx, row in te_df.iterrows()}

    # Build test blend
    best_blend_test = sum(best_w[n]*models[n]["test"] for n in best_w)
    pred_flat = np.array([best_blend_test[id_to_te_idx[rid]] for rid in sample["ID"]])

    sub = sample.copy()
    sub["avg_delay_minutes_next_30m"] = pred_flat.clip(0)
    sub.to_csv("./submission_final_ensemble.csv", index=False)
    print(f"\nTest: mean={pred_flat.mean():.2f} max={pred_flat.max():.2f}")
    print(f"Submission saved: submission_final_ensemble.csv")

    json.dump({
        "best_cv": float(best_cv),
        "weights": {k: float(v) for k, v in best_w.items()},
        "models": list(model_names),
    }, open("./ensemble_final_summary.json", "w"), indent=2)


if __name__ == "__main__":
    main()
