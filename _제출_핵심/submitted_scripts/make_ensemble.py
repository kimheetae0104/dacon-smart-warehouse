"""
[제출 이력]
  2차 제출: V1 tree + LSTM1 50/50 blend → LB 10.1897 (최고점)

Blend multiple submission files.
Weights are proportional to (1/CV)^2 so lower CV = higher weight.
Add/remove entries as needed.
"""
import numpy as np, pandas as pd
from pathlib import Path

submissions = [
    # (path, cv_mae)
    ("submission_output/submission.csv",            8.89),  # V1 tree ensemble
    ("submission_output_lstm/submission.csv",       8.92),  # LSTM v1
    # ("submission_output_lstm4/submission.csv",    8.93),  # LSTM v4 multi-seed
    # ("submission_output_lstm5/submission.csv",    8.96),  # LSTM v5 asym
    # ("submission_output_lstm_pseudo/submission.csv", 8.87),  # LSTM pseudo-label (update CV after run)
    # ("submission_output_stacking/submission.csv",    8.80),  # Stacking (update CV after run)
    # ("submission_output_lstm_layout/submission.csv", 9.50),  # Layout-stratified CV (update after run)
]
# Only include entries where the file exists
submissions = [(p, cv) for p, cv in submissions if Path(p).exists()]

dfs = []
for path, cv in submissions:
    df = pd.read_csv(path)
    dfs.append((df, cv))
    print(f"{path}: mean={df['avg_delay_minutes_next_30m'].mean():.2f}  std={df['avg_delay_minutes_next_30m'].std():.2f}  cv={cv}")

# Weight by inverse-CV^2
weights = np.array([1.0 / cv**2 for _, cv in dfs])
weights /= weights.sum()
print(f"\nWeights: {[f'{w:.3f}' for w in weights]}")

pred = sum(w * df["avg_delay_minutes_next_30m"].values
           for (df, _), w in zip(dfs, weights))

base = dfs[0][0].copy()
base["avg_delay_minutes_next_30m"] = pred

out = Path("submission_output_ensemble")
out.mkdir(exist_ok=True)
base.to_csv(out / "submission.csv", index=False)
print(f"\nEnsemble: mean={pred.mean():.2f}  std={pred.std():.2f}  max={pred.max():.2f}")
print(f"Saved → {out}/submission.csv")
