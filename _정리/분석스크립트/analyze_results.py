"""
Analyze and compare results with previous submissions
"""

import json
import pandas as pd
from pathlib import Path

OUTPUT_DIR = Path("./submission_output")

print("=" * 80)
print("RESULT ANALYSIS")
print("=" * 80)

# Load CV results
cv_results_path = OUTPUT_DIR / "cv_results.json"
with open(cv_results_path, 'r') as f:
    cv_results = json.load(f)

print("\nCross-Validation Results:")
print("-" * 80)

best_model = None
best_cv_mae = float('inf')

for model_name, scores in cv_results.items():
    print(f"{model_name:20s}: cv_mae={scores['cv_mae']:.5f}")

    if scores['cv_mae'] < best_cv_mae:
        best_cv_mae = scores['cv_mae']
        best_model = model_name

print(f"\nBest model: {best_model} (cv_mae={best_cv_mae:.5f})")

# Load model config
config_path = OUTPUT_DIR / "model_config.json"
with open(config_path, 'r') as f:
    config = json.load(f)

print("\nFinal Ensemble Weights:")
print("-" * 80)
for model in config['models']:
    print(f"{model['name']:20s}: {model['weight']:.3f}")

print(f"\nTotal features: {config['feature_count']}")

# Load submission
submission_path = OUTPUT_DIR / "submission.csv"
submission = pd.read_csv(submission_path)

print("\nSubmission Statistics:")
print("-" * 80)
pred = submission['avg_delay_minutes_next_30m']
print(f"Mean: {pred.mean():.3f}")
print(f"Median: {pred.median():.3f}")
print(f"Std: {pred.std():.3f}")
print(f"Min: {pred.min():.3f}")
print(f"Max: {pred.max():.3f}")

# Comparison with previous submission
print("\n" + "=" * 80)
print("COMPARISON WITH PREVIOUS SUBMISSION")
print("=" * 80)
print("\nPrevious best (v9):")
print("  LB Score: 10.44088")
print("  CV (Stress): 10.916")

print("\nCurrent submission:")
print(f"  CV MAE: {best_cv_mae:.5f}")
print(f"  Expected LB improvement: ~0.15~0.25 points")
print(f"  Target range: 10.2~10.3")

print("\n" + "=" * 80)
print("✓ Analysis complete!")
print("=" * 80)
print(f"\nSubmission file: {submission_path}")
print(f"Ready for upload to DACON")
