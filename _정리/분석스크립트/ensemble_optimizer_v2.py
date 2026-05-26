import numpy as np
import pandas as pd
import os
import glob
from scipy.optimize import minimize
from pathlib import Path

def main():
    print("Loading actual targets...")
    train_df = pd.read_csv("open (1)/train.csv")
    train_df["__n__"] = train_df["ID"].str.extract(r"(\d+)", expand=False).fillna("0").astype(int)
    train_df = train_df.sort_values(["scenario_id", "__n__"]).reset_index(drop=True)
    y_true = train_df["avg_delay_minutes_next_30m"].values

    test_df = pd.read_csv("open (1)/test.csv")
    test_df["__n__"] = test_df["ID"].str.extract(r"(\d+)", expand=False).fillna("0").astype(int)
    test_df = test_df.sort_values(["scenario_id", "__n__"]).reset_index(drop=True)
    test_ids = test_df["ID"].values

    sample_sub = pd.read_csv("open (1)/sample_submission.csv")

    oof_files = {
        "v7_tree":      ("submission_output_v7_tree/oof_v7.npy", "submission_output_v7_tree/test_v7.npy"),
        "v14_meta":     ("submission_output_v14_meta/oof_v14.npy", "submission_output_v14_meta/test_v14.npy"),
        "v15_extreme":  ("submission_output_v15_extreme/oof_v15.npy", "submission_output_v15_extreme/test_v15.npy"),
        "lstm_zscore":  ("submission_output_lstm_zscore/oof_predictions.npy", "submission_output_lstm_zscore/test_predictions.npy"),
        "transformer3": ("submission_output_transformer_v3_log/oof_predictions.npy", "submission_output_transformer_v3_log/test_predictions.npy"),
        "corrector":    ("submission_output_extreme_corrector/oof_final.npy", "submission_output_extreme_corrector/test_final.npy"),
        "phase1_gbdt":  ("Antigravity스마트창고/output_phase1/oof_phase1.npy", "Antigravity스마트창고/output_phase1/test_phase1.npy"),
        "phase2_ft":    ("Antigravity스마트창고/output_phase2/oof_phase2.npy", "Antigravity스마트창고/output_phase2/test_phase2.npy"),
        "phase3_seq":   ("Antigravity스마트창고/output_phase3/oof_phase3.npy", "Antigravity스마트창고/output_phase3/test_phase3.npy"),
    }

    oofs = {}
    tests = {}
    for name, (oof_p, test_p) in oof_files.items():
        if os.path.exists(oof_p) and os.path.exists(test_p):
            oofs[name] = np.load(oof_p)
            tests[name] = np.load(test_p)
            mae = np.abs(oofs[name] - y_true).mean()
            print(f"Loaded {name:15s} | Local MAE: {mae:.5f}")
        else:
            print(f"Skipping {name:15s} (File not found)")

    if len(oofs) < 2:
        print("Not enough OOFs found to ensemble.")
        return
    
    names = list(oofs.keys())
    m_oof = np.stack([oofs[k] for k in names], axis=1)
    m_test = np.stack([tests[k] for k in names], axis=1)

    # 1. Simple Average
    avg_oof = m_oof.mean(axis=1)
    print(f"\nSimple Average MAE: {np.abs(avg_oof - y_true).mean():.5f}")

    # 2. Optimal Weights (Minimize MAE)
    def objective(w):
        pred = m_oof.dot(w)
        return np.abs(pred - y_true).mean()

    w0 = np.ones(len(names)) / len(names)
    bounds = [(0, 1) for _ in names]
    cons = [{'type': 'eq', 'fun': lambda w: w.sum() - 1}]
    
    res = minimize(objective, w0, method='SLSQP', bounds=bounds, constraints=cons)
    opt_w = res.x
    opt_oof = m_oof.dot(opt_w)
    
    print(f"\nOptimal Weighted MAE: {np.abs(opt_oof - y_true).mean():.5f}")
    print("Optimal Weights:")
    for n, w in zip(names, opt_w):
        print(f"  {n:15s}: {w:.4f}")

    # 3. Create Submission with Optimal Weights
    opt_test = m_test.dot(opt_w)
    
    pred_dict = {tid: val for tid, val in zip(test_ids, opt_test)}
    sub_vals = np.array([pred_dict.get(tid, 0) for tid in sample_sub["ID"]])
    
    sample_sub["avg_delay_minutes_next_30m"] = sub_vals.clip(0)
    out_file = f"submission_optimal_ensemble_{np.abs(opt_oof - y_true).mean():.4f}.csv"
    sample_sub.to_csv(out_file, index=False)
    print(f"\nSaved optimal ensemble to -> {out_file}")

if __name__ == "__main__":
    main()
