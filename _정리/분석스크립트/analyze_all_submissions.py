"""
Analyze all available submissions: correlation, stats, and ensemble candidates.
Run this after all models are trained to select the best ensemble.
"""
import numpy as np, pandas as pd
from pathlib import Path
from itertools import combinations

submissions = {
    "V1_tree":       ("submission_output/submission.csv",              8.89),
    "LSTM1":         ("submission_output_lstm/submission.csv",         8.92),
    "LSTM4":         ("submission_output_lstm4/submission.csv",        8.93),
    "LSTM5":         ("submission_output_lstm5/submission.csv",        8.96),
    "Pseudo_LSTM":   ("submission_output_lstm_pseudo/submission.csv",  8.91),
    "Stacking":      ("submission_output_stacking/submission.csv",     None),   # update CV
    "Layout_CV":     ("submission_output_lstm_layout/submission.csv",  None),   # update CV
    "V1+LSTM1":      ("submission_output_ensemble/submission.csv",     None),   # LB=10.19
    "3way":          ("submission_output_ensemble_3way/submission.csv",None),
}

# Load available
available = {}
for name, (path, cv) in submissions.items():
    p = Path(path)
    if p.exists():
        df = pd.read_csv(p)
        available[name] = {
            "pred": df["avg_delay_minutes_next_30m"].values,
            "cv": cv,
            "mean": df["avg_delay_minutes_next_30m"].mean(),
            "std": df["avg_delay_minutes_next_30m"].std(),
            "max": df["avg_delay_minutes_next_30m"].max(),
        }

print("=== Available Submissions ===")
print(f"{'Name':15s} {'CV':8s} {'mean':8s} {'std':8s} {'max':8s}")
for name, info in available.items():
    cv_str = f"{info['cv']:.4f}" if info['cv'] else "  N/A  "
    print(f"{name:15s} {cv_str:8s} {info['mean']:8.2f} {info['std']:8.2f} {info['max']:8.2f}")

print("\n=== Pairwise Correlations ===")
names = list(available.keys())
corr_matrix = {}
for n1, n2 in combinations(names, 2):
    c = np.corrcoef(available[n1]["pred"], available[n2]["pred"])[0,1]
    corr_matrix[(n1,n2)] = c
    if c < 0.97:  # Only show non-redundant pairs
        print(f"  {n1:15s} x {n2:15s}: {c:.4f}")

print("\n=== Best 2-way Ensembles (by diversity = 1-correlation) ===")
ranked = sorted([(n1,n2,c) for (n1,n2),c in corr_matrix.items()], key=lambda x: x[2])
for n1, n2, c in ranked[:5]:
    i1 = available[n1]; i2 = available[n2]
    # Equal weight blend
    blend = 0.5 * i1["pred"] + 0.5 * i2["pred"]
    print(f"  {n1:15s} + {n2:15s}: corr={c:.4f}  blend_mean={blend.mean():.2f}  blend_max={blend.max():.2f}")

print("\n=== Best 3-way Ensembles (lowest avg pairwise corr) ===")
if len(names) >= 3:
    triplets = []
    for n1, n2, n3 in combinations(names, 3):
        avg_corr = (corr_matrix.get((n1,n2), corr_matrix.get((n2,n1),1)) +
                    corr_matrix.get((n1,n3), corr_matrix.get((n3,n1),1)) +
                    corr_matrix.get((n2,n3), corr_matrix.get((n3,n2),1))) / 3
        blend = (available[n1]["pred"] + available[n2]["pred"] + available[n3]["pred"]) / 3
        triplets.append((n1, n2, n3, avg_corr, blend.mean(), blend.max()))
    triplets.sort(key=lambda x: x[3])
    for n1, n2, n3, avg_corr, bm, bmax in triplets[:5]:
        print(f"  {n1}+{n2}+{n3}: avg_corr={avg_corr:.4f}  blend_mean={bm:.2f}  blend_max={bmax:.2f}")
