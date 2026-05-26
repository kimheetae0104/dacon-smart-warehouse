"""
Final ensemble builder - runs after all models complete.
Combines pb102 tree + all LSTM variants for best LB.
"""
import numpy as np, pandas as pd
from pathlib import Path
import json

BASE = Path("/Users/gimhuitae/공모전/스마트창고공모전DACON")

def load_pred(path):
    p = BASE / path
    if not p.exists():
        return None
    return pd.read_csv(p)["avg_delay_minutes_next_30m"].values

def load_cv(json_path, key="cv_mae"):
    p = BASE / json_path
    if not p.exists():
        return None
    with open(p) as f:
        d = json.load(f)
    return d.get(key) or d.get("oof_mae")

def stats(name, p):
    print(f"  {name:40s}: mean={p.mean():.2f}  std={p.std():.2f}  max={p.max():.2f}  p95={np.percentile(p,95):.2f}")

sample = pd.read_csv(BASE / "open (1)/sample_submission.csv")

print("=== Loading all models ===")
models = {
    # Tree models
    "V1_tree":        load_pred("submission_output/submission.csv"),
    "pb102_tree":     load_pred("submission_output_pb102/submission.csv"),
    # LSTM variants
    "LSTM_v1":        load_pred("submission_output_lstm/submission.csv"),
    "LSTM_v5":        load_pred("submission_output_lstm5/submission.csv"),
    "LSTM_v6":        load_pred("submission_output_lstm_v6/submission.csv"),
    "LSTM_extreme":   load_pred("submission_output_lstm_extreme/submission.csv"),
    "LSTM_pseudo":    load_pred("submission_output_lstm_pseudo/submission.csv"),
    "LSTM_pseudo_v2": load_pred("submission_output_lstm_pseudo_v2/submission.csv"),
    "LSTM_pseudo_v3": load_pred("submission_output_lstm_pseudo_v3/submission.csv"),
    "Stacking":       load_pred("submission_output_stacking/submission.csv"),
    # Current best
    "V1_LSTM1":       load_pred("submission_output_ensemble/submission.csv"),
}

cv_scores = {
    "V1_tree":        8.89,   # known
    "pb102_tree":     None,   # load from summary
    "LSTM_v1":        8.92,   # known
    "LSTM_v5":        8.96,
    "LSTM_v6":        load_cv("submission_output_lstm_v6/summary.json"),
    "LSTM_extreme":   load_cv("submission_output_lstm_extreme/summary.json"),
    "LSTM_pseudo":    load_cv("submission_output_lstm_pseudo/summary.json"),
    "LSTM_pseudo_v2": load_cv("submission_output_lstm_pseudo_v2/summary.json"),
    "LSTM_pseudo_v3": load_cv("submission_output_lstm_pseudo_v3/summary.json"),
    "Stacking":       8.87,
}

# Load pb102 cv from summary if available
pb102_summary = BASE / "submission_output_pb102/summary.json"
if pb102_summary.exists():
    with open(pb102_summary) as f:
        d = json.load(f)
    cv_scores["pb102_tree"] = d.get("hybrid_mae") or d.get("cv_mae") or d.get("seen_mae")

available = {k: v for k, v in models.items() if v is not None}
print(f"Available: {list(available.keys())}")

for name, pred in available.items():
    cv = cv_scores.get(name)
    cv_str = f"  CV={cv:.4f}" if cv else ""
    stats(f"{name}{cv_str}", pred)

print("\n=== Correlations with V1+LSTM1 (current best LB=10.1897) ===")
base = available.get("V1_LSTM1")
if base is not None:
    for name, pred in available.items():
        if name == "V1_LSTM1": continue
        c = np.corrcoef(base, pred)[0,1]
        print(f"  V1_LSTM1 x {name:35s}: corr={c:.4f}")

print("\n=== Pairwise correlations (low corr = diverse) ===")
keys = list(available.keys())
for i in range(len(keys)):
    for j in range(i+1, len(keys)):
        c = np.corrcoef(available[keys[i]], available[keys[j]])[0,1]
        if c < 0.98:
            print(f"  {keys[i]:25s} x {keys[j]:25s}: {c:.4f}")

print("\n=== Building ensembles ===")
output_dir = BASE / "submission_output_final_best"
output_dir.mkdir(exist_ok=True)

combos = []

# ─── pb102 combinations ───────────────────────────────────────────────
if "pb102_tree" in available:
    pb = available["pb102_tree"]

    # pb102 + LSTM_v1 (replaces V1_tree + LSTM_v1)
    if "LSTM_v1" in available:
        p = 0.5 * pb + 0.5 * available["LSTM_v1"]
        combos.append(("pb102+LSTM1_50_50", p))

    # pb102 + LSTM_v6 (new best LSTM)
    if "LSTM_v6" in available:
        p = 0.5 * pb + 0.5 * available["LSTM_v6"]
        combos.append(("pb102+LSTM_v6_50_50", p))

        # pb102 60% + LSTM_v6 40%
        p = 0.6 * pb + 0.4 * available["LSTM_v6"]
        combos.append(("pb102+LSTM_v6_60_40", p))

    # pb102 + LSTM_v1 + LSTM_v6
    if "LSTM_v1" in available and "LSTM_v6" in available:
        p = (pb + available["LSTM_v1"] + available["LSTM_v6"]) / 3
        combos.append(("pb102+LSTM1+LSTM_v6_eq3", p))

        # Weighted by inverse CV
        p = 0.40 * pb + 0.30 * available["LSTM_v1"] + 0.30 * available["LSTM_v6"]
        combos.append(("pb102+LSTM1+LSTM_v6_w", p))

    # pb102 + LSTM_v1 + LSTM_extreme (extreme boost)
    if "LSTM_v1" in available and "LSTM_extreme" in available:
        p = 0.5 * pb + 0.4 * available["LSTM_v1"] + 0.1 * available["LSTM_extreme"]
        combos.append(("pb102+LSTM1+extreme_5_4_1", p))

    # pb102 + LSTM_v6 + extreme
    if "LSTM_v6" in available and "LSTM_extreme" in available:
        p = 0.5 * pb + 0.4 * available["LSTM_v6"] + 0.1 * available["LSTM_extreme"]
        combos.append(("pb102+LSTM_v6+extreme_5_4_1", p))

    # pb102 + pseudo_v2 (pseudo-labeling LSTM with pb102 as teacher)
    if "LSTM_pseudo_v2" in available:
        p = 0.5 * pb + 0.5 * available["LSTM_pseudo_v2"]
        combos.append(("pb102+pseudo_v2_50_50", p))

        # Also try 40/60 (trust pseudo_v2 more if it has good CV)
        p = 0.4 * pb + 0.6 * available["LSTM_pseudo_v2"]
        combos.append(("pb102+pseudo_v2_40_60", p))

    # pb102 + LSTM_v6 + pseudo_v2
    if "LSTM_v6" in available and "LSTM_pseudo_v2" in available:
        p = (pb + available["LSTM_v6"] + available["LSTM_pseudo_v2"]) / 3
        combos.append(("pb102+LSTM_v6+pseudo_v2_eq3", p))

        p = 0.35*pb + 0.33*available["LSTM_v6"] + 0.32*available["LSTM_pseudo_v2"]
        combos.append(("pb102+LSTM_v6+pseudo_v2_w", p))

    # pb102 + pseudo_v3 (best ensemble pseudo + extreme)
    if "LSTM_pseudo_v3" in available:
        p = 0.5 * pb + 0.5 * available["LSTM_pseudo_v3"]
        combos.append(("pb102+pseudo_v3_50_50", p))

    # pb102 + LSTM_v6 + pseudo_v3
    if "LSTM_v6" in available and "LSTM_pseudo_v3" in available:
        p = (pb + available["LSTM_v6"] + available["LSTM_pseudo_v3"]) / 3
        combos.append(("pb102+LSTM_v6+pseudo_v3_eq3", p))

    # All pseudo: pb102 + pseudo_v2 + pseudo_v3
    if "LSTM_pseudo_v2" in available and "LSTM_pseudo_v3" in available:
        p = (pb + available["LSTM_pseudo_v2"] + available["LSTM_pseudo_v3"]) / 3
        combos.append(("pb102+pseudo_v2+pseudo_v3_eq3", p))

    # Grand ensemble: pb102 + v6 + pseudo_v2 + pseudo_v3
    if "LSTM_v6" in available and "LSTM_pseudo_v2" in available and "LSTM_pseudo_v3" in available:
        p = (pb + available["LSTM_v6"] + available["LSTM_pseudo_v2"] + available["LSTM_pseudo_v3"]) / 4
        combos.append(("pb102+v6+pv2+pv3_eq4", p))

    # pb102 + V1_tree
    if "V1_tree" in available:
        p = 0.5 * pb + 0.5 * available["V1_tree"]
        combos.append(("pb102+V1tree_50_50", p))

    # pb102 + V1_tree + LSTM_v1
    if "V1_tree" in available and "LSTM_v1" in available:
        tree_blend = 0.5 * pb + 0.5 * available["V1_tree"]
        p = 0.5 * tree_blend + 0.5 * available["LSTM_v1"]
        combos.append(("pb102+V1tree_+LSTM1", p))

    # pb102 + V1_tree + LSTM_v6
    if "V1_tree" in available and "LSTM_v6" in available:
        tree_blend = 0.5 * pb + 0.5 * available["V1_tree"]
        p = 0.5 * tree_blend + 0.5 * available["LSTM_v6"]
        combos.append(("pb102+V1tree_+LSTM_v6", p))

    # pb102 + Stacking
    if "Stacking" in available and "LSTM_v1" in available:
        p = (pb + available["Stacking"] + available["LSTM_v1"]) / 3
        combos.append(("pb102+Stack+LSTM1", p))

# ─── V1-based combinations (baseline comparison) ─────────────────────
if "V1_tree" in available and "LSTM_v6" in available:
    p = 0.5 * available["V1_tree"] + 0.5 * available["LSTM_v6"]
    combos.append(("V1tree+LSTM_v6_50_50", p))

# ─── All available ─────────────────────────────────────────────────────
good_models = [v for k, v in available.items()
               if k not in {"LSTM_extreme", "V1_LSTM1"}]  # exclude outlier/duplicate
if len(good_models) >= 3:
    p = np.mean(good_models, axis=0)
    combos.append(("ALL_good_equal", p))

all_preds = list(available.values())
if len(all_preds) >= 3:
    p = np.mean(all_preds, axis=0)
    combos.append(("ALL_equal_including_extreme", p))

print(f"\n{'Combo Name':45s}  mean   std    max   p95")
print("-" * 80)
for name, pred in combos:
    print(f"  {name:43s}: mean={pred.mean():.2f}  std={pred.std():.2f}  max={pred.max():.2f}  p95={np.percentile(pred,95):.2f}")
    out = output_dir / f"{name.replace('+','_').replace('(','').replace(')','').replace('/','_')}"
    out.mkdir(exist_ok=True)
    sub = sample.copy()
    sub["avg_delay_minutes_next_30m"] = pred
    sub.to_csv(out / "submission.csv", index=False)

print(f"\n=== Saved {len(combos)} ensemble combinations to {output_dir} ===")

# Print comparison with current best
print("\n=== Reference: Current best (V1+LSTM1, LB=10.1897) ===")
if base is not None:
    stats("V1_LSTM1 [LB=10.1897]", base)

print("\n=== RECOMMENDATION ===")
print("  Priority order for tomorrow's submission:")
print()

scored = []
if "pb102_tree" in available and "LSTM_pseudo_v2" in available:
    p = 0.5 * available["pb102_tree"] + 0.5 * available["LSTM_pseudo_v2"]
    cv_est = (cv_scores.get("pb102_tree") or 9.20) * 0.5 + (cv_scores.get("LSTM_pseudo_v2") or 9.0) * 0.5
    scored.append((cv_est, "pb102+pseudo_v2_50_50 ← [TOP PRIORITY: layout-aware tree + pseudo-LSTM]"))
if "pb102_tree" in available and "LSTM_v6" in available:
    p = 0.5 * available["pb102_tree"] + 0.5 * available["LSTM_v6"]
    cv_est = (cv_scores.get("pb102_tree") or 9.20) * 0.5 + (cv_scores.get("LSTM_v6") or 9.2) * 0.5
    scored.append((cv_est, "pb102+LSTM_v6_50_50   ← [#2: layout-aware tree + bigger LSTM]"))
if "pb102_tree" in available and "LSTM_v1" in available:
    p = 0.5 * available["pb102_tree"] + 0.5 * available["LSTM_v1"]
    scored.append((9.06, "pb102+LSTM1_50_50      ← [#3: layout-aware tree + LSTM_v1 (safe bet)]"))
if "pb102_tree" in available and "LSTM_v6" in available and "LSTM_pseudo_v2" in available:
    p = (available["pb102_tree"] + available["LSTM_v6"] + available["LSTM_pseudo_v2"]) / 3
    scored.append((9.10, "pb102+LSTM_v6+pseudo_v2_eq3 ← [#4: 3-model ensemble]"))

for cv_est, name in scored:
    print(f"  [{cv_est:.2f}] {name}")
print()
print("  Submit to: submission_output_final_best/[combo_name]/submission.csv")
