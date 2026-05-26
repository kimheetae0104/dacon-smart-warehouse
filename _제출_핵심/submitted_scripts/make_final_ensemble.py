"""
[제출 이력]
  2차 제출: V1 tree + LSTM1 50/50 blend → LB 10.1897 (최고점)
  3차 제출: V1 tree + Layout_CV 50/50 blend → LB 10.3596 (악화)

Final ensemble: combines all completed models.
Tests multiple combinations and reports stats for submission decision.
"""
import numpy as np, pandas as pd
from pathlib import Path
import json


def resolve_base():
    here = Path(__file__).resolve().parent
    candidates = [here, here.parent]
    scored = []
    for base in candidates:
        score = sum([
            (base / "open (1)" / "sample_submission.csv").exists(),
            (base / "submission_output" / "submission.csv").exists(),
            (base / "submission_output_lstm" / "submission.csv").exists(),
            (base / "submission_output_stacking" / "submission.csv").exists(),
        ])
        if score:
            scored.append((score, base))
    if scored:
        return max(scored, key=lambda x: x[0])[1]
    raise FileNotFoundError("Could not find project base containing open (1)/sample_submission.csv")


BASE = resolve_base()
OUT_BASE = Path(__file__).resolve().parent

def load(path, cv=None):
    p = BASE / path
    if not p.exists(): return None, None
    df = pd.read_csv(p)["avg_delay_minutes_next_30m"].values
    return df, cv

# All models
models = {
    "V1_tree":    ("submission_output/submission.csv",              8.89),
    "LSTM1":      ("submission_output_lstm/submission.csv",         8.92),
    "Stacking":   ("submission_output_stacking/submission.csv",     8.87),
    "Layout_CV":  ("submission_output_lstm_layout/submission.csv",  None),
    "Pseudo":     ("submission_output_lstm_pseudo/submission.csv",  8.91),
    "LSTM5":      ("submission_output_lstm5/submission.csv",        8.96),
}

available = {}
for name, (path, cv) in models.items():
    pred, _ = load(path, cv)
    if pred is not None:
        available[name] = {"pred": pred, "cv": cv,
                           "mean": pred.mean(), "std": pred.std(), "max": pred.max()}
        cv_str = f"{cv:.4f}" if cv else "  N/A"
        print(f"{name:12s}: cv={cv_str}  mean={pred.mean():.2f}  max={pred.max():.2f}")

print()

# Create combinations
combos = [
    ("V1+LSTM1",      ["V1_tree","LSTM1"],                 [8.89,8.92]),
    ("V1+Stack",      ["V1_tree","Stacking"],              [8.89,8.87]),
    ("V1+Layout",     ["V1_tree","Layout_CV"],             [8.89,None]),
    ("V1+LSTM1+Stack",["V1_tree","LSTM1","Stacking"],      [8.89,8.92,8.87]),
    ("V1+LSTM1+Layout",["V1_tree","LSTM1","Layout_CV"],    [8.89,8.92,None]),
    ("V1+Stack+Layout",["V1_tree","Stacking","Layout_CV"], [8.89,8.87,None]),
    ("V1+L1+St+Lay",  ["V1_tree","LSTM1","Stacking","Layout_CV"], [8.89,8.92,8.87,None]),
]

sample = pd.read_csv(BASE / "open (1)/sample_submission.csv")
results = []

for name, model_names, cvs in combos:
    pairs = [
        (m, cv, available[m]["pred"])
        for m, cv in zip(model_names, cvs)
        if m in available
    ]
    preds = [pred for _, _, pred in pairs]
    if len(preds) < len(model_names): continue  # skip if model not ready

    # Weight by inverse-CV^2 (use 9.0 for unknown)
    weights = np.array([1.0 / (cv**2) if cv else 1.0 / (9.0**2) for _, cv, _ in pairs], dtype=float)
    weights /= weights.sum()

    blend = sum(w * p for w, p in zip(weights, preds))
    results.append({"name": name, "pred": blend,
                    "mean": blend.mean(), "std": blend.std(), "max": blend.max()})
    print(f"{name:20s}: mean={blend.mean():.2f}  std={blend.std():.2f}  max={blend.max():.2f}")

print()
print("Saving all combinations...")
for r in results:
    out = OUT_BASE / f"submission_output_final_{r['name'].replace('+','_').replace(' ','_')}"
    out.mkdir(exist_ok=True)
    sub = sample.copy()
    sub["avg_delay_minutes_next_30m"] = r["pred"]
    sub.to_csv(out / "submission.csv", index=False)
    print(f"  Saved: {out.name}")
