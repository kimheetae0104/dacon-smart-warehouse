"""
Analyze OOF predictions from V1 tree ensemble and LSTM v1 to understand
where each model fails and what ensemble strategies might help.
"""
import numpy as np, pandas as pd
from pathlib import Path

DATA_DIR = Path("./open (1)")

# Load true labels
train_df = pd.read_csv(DATA_DIR / "train.csv")
y_true = train_df["avg_delay_minutes_next_30m"].values

print(f"True label stats:")
print(f"  mean={y_true.mean():.2f}  median={np.median(y_true):.2f}  std={y_true.std():.2f}")
print(f"  p75={np.percentile(y_true,75):.2f}  p90={np.percentile(y_true,90):.2f}")
print(f"  p95={np.percentile(y_true,95):.2f}  p99={np.percentile(y_true,99):.2f}")
print(f"  max={y_true.max():.2f}")
print(f"  pct>50: {(y_true>50).mean()*100:.1f}%  pct>100: {(y_true>100).mean()*100:.1f}%")

# Load OOF predictions if available
v1_oof_path  = Path("submission_output/oof_preds.npy")
lstm_oof_path = Path("submission_output_lstm/oof_preds.npy")

if v1_oof_path.exists():
    y_v1  = np.load(v1_oof_path).flatten()
    print(f"\nV1 OOF:   mean={y_v1.mean():.2f}  std={y_v1.std():.2f}  max={y_v1.max():.2f}")
    print(f"  V1 MAE = {np.mean(np.abs(y_v1 - y_true)):.4f}")

    # Breakdown by true label quantile
    for lo, hi, lbl in [(0,25,"q0-25"),(25,50,"q25-50"),(50,75,"q50-75"),(75,100,"q75-100")]:
        q_lo = np.percentile(y_true, lo)
        q_hi = np.percentile(y_true, hi) if hi < 100 else y_true.max()+1
        mask = (y_true >= q_lo) & (y_true < q_hi)
        mae  = np.mean(np.abs(y_v1[mask] - y_true[mask]))
        print(f"  V1  {lbl} (y={q_lo:.0f}..{q_hi:.0f}): n={mask.sum()}  MAE={mae:.2f}")
else:
    print("\nNo V1 OOF file found")

if lstm_oof_path.exists():
    y_lstm = np.load(lstm_oof_path).flatten()
    print(f"\nLSTM OOF: mean={y_lstm.mean():.2f}  std={y_lstm.std():.2f}  max={y_lstm.max():.2f}")
    print(f"  LSTM MAE = {np.mean(np.abs(y_lstm - y_true)):.4f}")
else:
    print("\nNo LSTM OOF file found")

# Load test submission stats
print("\n--- Test prediction stats ---")
for name, path in [
    ("V1",    "submission_output/submission.csv"),
    ("LSTM1", "submission_output_lstm/submission.csv"),
    ("Trans", "submission_output_transformer/submission.csv"),
    ("Ens",   "submission_output_ensemble/submission.csv"),
]:
    p = Path(path)
    if p.exists():
        df = pd.read_csv(p)
        y = df["avg_delay_minutes_next_30m"].values
        print(f"  {name:<8}: mean={y.mean():.2f}  std={y.std():.2f}  "
              f"p90={np.percentile(y,90):.2f}  max={y.max():.2f}")
