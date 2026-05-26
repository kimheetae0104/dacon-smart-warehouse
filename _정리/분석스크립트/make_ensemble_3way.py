"""
3-way ensemble: V1 tree + LSTM1 + Pseudo-LSTM.
Weights by inverse-CV^2. Also saves as input for pseudo-label round 2.
"""
import numpy as np, pandas as pd
from pathlib import Path

submissions = [
    # (path, cv_mae, label)
    ("submission_output/submission.csv",              8.89,  "V1_tree"),
    ("submission_output_lstm/submission.csv",         8.92,  "LSTM1"),
    ("submission_output_lstm_pseudo/submission.csv",  8.9066, "LSTM_pseudo"),
]

submissions = [(p, cv, lbl) for p, cv, lbl in submissions if Path(p).exists()]

dfs = []
for path, cv, lbl in submissions:
    df = pd.read_csv(path)
    dfs.append((df, cv, lbl))
    print(f"{lbl} ({path}): mean={df['avg_delay_minutes_next_30m'].mean():.2f}"
          f"  std={df['avg_delay_minutes_next_30m'].std():.2f}"
          f"  max={df['avg_delay_minutes_next_30m'].max():.2f}  cv={cv}")

weights = np.array([1.0 / cv**2 for _, cv, _ in dfs])
weights /= weights.sum()
print(f"\nWeights: {dict(zip([lbl for _,_,lbl in dfs], [f'{w:.3f}' for w in weights]))}")

pred = sum(w * df["avg_delay_minutes_next_30m"].values
           for (df, _, _), w in zip(dfs, weights))

base = dfs[0][0].copy()
base["avg_delay_minutes_next_30m"] = pred

out = Path("submission_output_ensemble_3way")
out.mkdir(exist_ok=True)
base.to_csv(out / "submission.csv", index=False)
print(f"\n3-way ensemble: mean={pred.mean():.2f}  std={pred.std():.2f}  max={pred.max():.2f}")
print(f"Saved → {out}/submission.csv")
print(f"\nAlso saved as pseudo-label source for round 2.")
