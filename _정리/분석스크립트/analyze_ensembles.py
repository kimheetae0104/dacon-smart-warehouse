"""
Ensemble analysis tool - run after make_ensemble_final.py to identify best combo.
Compares predictions vs current best (V1+LSTM1 at LB=10.1897)
"""
import numpy as np, pandas as pd, json
from pathlib import Path

BASE = Path("/Users/gimhuitae/공모전/스마트창고공모전DACON")
OUTPUT_DIR = BASE / "submission_output_final_best"

def load_pred(path):
    p = BASE / path
    if not p.exists(): return None
    return pd.read_csv(p)["avg_delay_minutes_next_30m"].values

def load_cv(json_path, key=None):
    p = BASE / json_path
    if not p.exists(): return None
    with open(p) as f: d = json.load(f)
    if key: return d.get(key)
    return d.get("cv_mae") or d.get("oof_mae") or d.get("hybrid_mae") or d.get("ensemble_hybrid_score")

# Load references
current_best = load_pred("submission_output_ensemble/submission.csv")  # LB=10.1897
v1_tree = load_pred("submission_output/submission.csv")                 # LB=10.3959

print("=" * 80)
print("ENSEMBLE ANALYSIS: Looking for improvements over LB=10.1897 (V1+LSTM1)")
print("=" * 80)
print()

if current_best is not None:
    print(f"Current best (LB=10.1897): mean={current_best.mean():.2f}, std={current_best.std():.2f}, max={current_best.max():.2f}, p95={np.percentile(current_best,95):.2f}")
print()

# Load all ensemble combos
if not OUTPUT_DIR.exists():
    print(f"ERROR: {OUTPUT_DIR} does not exist. Run make_ensemble_final.py first.")
    exit(1)

combos = {}
for d in sorted(OUTPUT_DIR.iterdir()):
    if d.is_dir():
        f = d / "submission.csv"
        if f.exists():
            pred = pd.read_csv(f)["avg_delay_minutes_next_30m"].values
            combos[d.name] = pred

# Load individual models
models = {
    "pb102_tree":     load_pred("submission_output_pb102/submission.csv"),
    "LSTM_v6":        load_pred("submission_output_lstm_v6/submission.csv"),
    "LSTM_pseudo_v2": load_pred("submission_output_lstm_pseudo_v2/submission.csv"),
    "LSTM_v1":        load_pred("submission_output_lstm/submission.csv"),
    "LSTM_extreme":   load_pred("submission_output_lstm_extreme/submission.csv"),
}

cv_scores = {
    "pb102_tree": load_cv("submission_output_pb102/cv_results.json", "ensemble_hybrid_score"),
    "LSTM_v6": load_cv("submission_output_lstm_v6/summary.json"),
    "LSTM_pseudo_v2": load_cv("submission_output_lstm_pseudo_v2/summary.json"),
    "LSTM_v1": 8.92,
    "LSTM_extreme": load_cv("submission_output_lstm_extreme/summary.json"),
}

print("INDIVIDUAL MODELS:")
print(f"{'Name':30s}  {'CV':>7}  {'mean':>7} {'max':>8}  corr_vs_best")
print("-" * 75)
for name, pred in models.items():
    if pred is None: continue
    cv = cv_scores.get(name)
    cv_str = f"{cv:.4f}" if cv else "  N/A  "
    corr = np.corrcoef(current_best, pred)[0,1] if current_best is not None else float('nan')
    print(f"  {name:28s}  {cv_str}  {pred.mean():7.2f} {pred.max():8.2f}  {corr:.4f}")
print()

print("ENSEMBLE COMBOS:")
print(f"{'Name':50s}  {'mean':>7} {'std':>7} {'max':>8} {'p95':>7}  corr_vs_best")
print("-" * 100)
for name, pred in sorted(combos.items()):
    corr = np.corrcoef(current_best, pred)[0,1] if current_best is not None else float('nan')
    print(f"  {name:48s}  {pred.mean():7.2f} {pred.std():7.2f} {pred.max():8.2f} {np.percentile(pred,95):7.2f}  {corr:.4f}")

print()
print("=" * 80)
print("DIVERSITY SCORE (lower corr = more diverse from current best = potentially better)")
print("Best candidates (corr < 0.97 AND mean close to 19-20):")
for name, pred in sorted(combos.items()):
    if current_best is None: break
    corr = np.corrcoef(current_best, pred)[0,1]
    if corr < 0.975 and 17 < pred.mean() < 22:
        print(f"  ★ {name}: corr={corr:.4f}, mean={pred.mean():.2f}, max={pred.max():.2f}")

print()
print("RECOMMENDATION:")
# Prefer models with:
# 1. Lower correlation with current best (more diversity)
# 2. Reasonable mean prediction (17-22)
# 3. Reasonable max prediction (not too low, not too extreme)
best_corr = 1.0
best_name = None
for name, pred in combos.items():
    if current_best is None: break
    corr = np.corrcoef(current_best, pred)[0,1]
    if 17 < pred.mean() < 22 and 40 < pred.max() < 300:
        if corr < best_corr:
            best_corr = corr
            best_name = name

if best_name:
    p = combos[best_name]
    print(f"  TOP PICK: {best_name}")
    print(f"  Stats: mean={p.mean():.2f}, std={p.std():.2f}, max={p.max():.2f}, corr={best_corr:.4f}")
    print(f"  File: {OUTPUT_DIR}/{best_name}/submission.csv")

print()
print("Compare with current best:")
if current_best is not None:
    print(f"  V1+LSTM1 [LB=10.1897]: mean={current_best.mean():.2f}, max={current_best.max():.2f}")
