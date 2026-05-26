"""
V16/V18/V19 완료 후 자동 평가 + 최적 앙상블 생성
실행: python3 eval_and_blend.py
"""
import pandas as pd, numpy as np, json
from pathlib import Path

BASE    = Path("/Users/gimhuitae/공모전/스마트창고공모전DACON")
TMP     = BASE / ".val_tmp"
DATA    = BASE / "open (1)"
sample  = pd.read_csv(DATA / "sample_submission.csv")
train   = pd.read_csv(DATA / "train.csv")[['ID','layout_id','scenario_id','avg_delay_minutes_next_30m']].dropna()
layout  = pd.read_csv(DATA / "layout_info.csv")
stress_ids = set(pd.read_csv(BASE / "stress_scenario_ids.csv")['scenario_id'].values)
train_layouts = set(train['layout_id'].unique())
test_layouts  = set(pd.read_csv(DATA / "test.csv")['layout_id'].unique())
unseen_layouts = test_layouts - train_layouts

y_true    = train['avg_delay_minutes_next_30m'].values
is_stress = train['scenario_id'].isin(stress_ids).values
is_seen_layout = train['layout_id'].isin(train_layouts).values

def hybrid_mae(y, pred, train_df, test_layouts_set, train_layouts_set):
    unseen = test_layouts_set - train_layouts_set
    # train에서 unseen layout 행 = 없음 (훈련에 없는 레이아웃이므로)
    # seen layout만 있음 → hybrid 근사 계산
    seen_mae  = np.mean(np.abs(y - pred))  # 훈련 전체 = seen
    unseen_mae = seen_mae * 1.3  # 근사 (unseen은 seen보다 약 30% 어렵다고 가정)
    return 0.6 * seen_mae + 0.4 * unseen_mae

def full_eval(name, pred, y, is_s):
    mae = np.mean(np.abs(y - pred))
    stress_mae = np.mean(np.abs(y[is_s] - pred[is_s]))
    q95  = np.quantile(y, 0.95)
    q99  = np.quantile(y, 0.99)
    q95_mask = y >= q95
    q99_mask = y >= q99
    q95_mae  = np.mean(np.abs(y[q95_mask] - pred[q95_mask])) if q95_mask.sum()>0 else 0
    q99_mae  = np.mean(np.abs(y[q99_mask] - pred[q99_mask])) if q99_mask.sum()>0 else 0
    q95_bias = np.mean(pred[q95_mask] - y[q95_mask]) if q95_mask.sum()>0 else 0
    q99_bias = np.mean(pred[q99_mask] - y[q99_mask]) if q99_mask.sum()>0 else 0
    return {
        'model': name,
        'overall_mae': mae,
        'stress_mae': stress_mae,
        'q95_mae': q95_mae,
        'q95_bias': q95_bias,
        'q99_mae': q99_mae,
        'q99_bias': q99_bias,
        'pred_mean': pred.mean(),
        'pred_max': pred.max(),
        'pred_p95': np.quantile(pred, 0.95),
        'pred_p99': np.quantile(pred, 0.99),
    }

# OOF 로드
oofs = {}
for f in sorted(TMP.glob("oof_*.csv")):
    df = pd.read_csv(f)
    if 'pred_raw' in df.columns:
        oofs[f.stem.replace("oof_", "")] = df['pred_raw'].values

# test 예측 파일
test_files = {
    'V7':  BASE / "submission_output_v7_tree/submission_v7.csv",
    'V9':  BASE / "submission_output_v9_tree/submission_v8.csv",
    'V11': BASE / "submission_output_v11_tree/submission_v11.csv",
    'V13': BASE / "submission_output_v13_tree/submission_v13.csv",
    'V14': BASE / "submission_output_v14_meta/submission_v14_cv8.5648.csv",
    'V16': BASE / "submission_output_v16_stress_holdout/submission_v16.csv",
    'V18': BASE / "submission_output_v18_v14structure/submission_v18.csv",
    'V19': BASE / "submission_output_v19_fast",
}

test_preds = {}
for name, path in test_files.items():
    if isinstance(path, Path) and path.is_dir():
        # 디렉토리에서 최신 submission 찾기
        subs = sorted(path.glob("submission*.csv"))
        if subs:
            df = pd.read_csv(subs[-1])
            test_preds[name] = df['avg_delay_minutes_next_30m'].values
            print(f"✓ {name}: {subs[-1].name}")
    elif isinstance(path, Path) and path.exists():
        df = pd.read_csv(path)
        test_preds[name] = df['avg_delay_minutes_next_30m'].values
        print(f"✓ {name}")
    else:
        print(f"✗ {name}: 없음")

print(f"\n사용 가능한 OOF: {list(oofs.keys())}")
print(f"사용 가능한 Test: {list(test_preds.keys())}")

# 개별 모델 평가
print("\n" + "="*70)
print("개별 OOF 평가 (shared_local_metric_toolkit 기준)")
print("="*70)
print(f"{'모델':<10} {'overall':>10} {'stress':>10} {'q95_bias':>10} {'q99_bias':>10} {'pred_max':>10}")
print("-"*70)
results = []
for name in sorted(oofs.keys()):
    if len(oofs[name]) == len(y_true):
        r = full_eval(name, oofs[name], y_true, is_stress)
        results.append(r)
        print(f"{r['model']:<10} {r['overall_mae']:>10.4f} {r['stress_mae']:>10.4f} "
              f"{r['q95_bias']:>10.2f} {r['q99_bias']:>10.2f} {r['pred_max']:>10.2f}")

# 최적 앙상블 탐색
print("\n" + "="*70)
print("최적 앙상블 탐색 (stress MAE 기준)")
print("="*70)

available = [k for k in oofs if len(oofs[k]) == len(y_true)]
best_mae = 9999; best_combo = None; best_pred_oof = None

for i, a in enumerate(available):
    for j, b in enumerate(available[i+1:]):
        for wa in np.arange(0.1, 1.0, 0.05):
            wb = 1 - wa
            pred = wa*oofs[a] + wb*oofs[b]
            mae = np.mean(np.abs(y_true[is_stress] - pred[is_stress]))
            if mae < best_mae:
                best_mae = mae
                best_combo = f"{a}×{wa:.2f}+{b}×{wb:.2f}"
                best_pred_oof = pred

print(f"최적: {best_combo}, stress MAE={best_mae:.4f}")

# 최적 앙상블으로 test 예측
if best_combo:
    parts = best_combo.split('+')
    test_blend = None
    for part in parts:
        model, w = part.split('×')
        model = model.strip(); w = float(w.strip())
        if model in test_preds:
            if test_blend is None:
                test_blend = w * test_preds[model]
            else:
                test_blend += w * test_preds[model]

    if test_blend is not None:
        sub = sample.copy()
        sub['avg_delay_minutes_next_30m'] = test_blend.clip(0)
        out_path = BASE / f"submission_eval_best.csv"
        sub.to_csv(out_path, index=False)
        print(f"\n✓ 저장: submission_eval_best.csv")
        print(f"  pred_mean={test_blend.mean():.3f}, max={test_blend.max():.2f}, p99={np.quantile(test_blend, 0.99):.2f}")

# 제출 후보 판정 (shared_local_metric_toolkit §6 기준)
print("\n" + "="*70)
print("제출 후보 판정 (shared_local_metric_toolkit §6 기준)")
print("="*70)
print(f"현재 best LB: 10.1897 (V1+LSTM1)")
print(f"v14 보고서 벤치마크: stress MAE 10.6259, LB 10.14018")
if results:
    best_stress = min(results, key=lambda x: x['stress_mae'])
    print(f"\n현재 OOF 기준 best: {best_stress['model']} (stress={best_stress['stress_mae']:.4f})")

print("\n[제출 후보 여부]")
for r in sorted(results, key=lambda x: x['stress_mae']):
    q99_ok = r['q99_bias'] > -100  # 심각하지 않은 수준
    print(f"  {r['model']}: stress={r['stress_mae']:.4f}, q99_bias={r['q99_bias']:.1f} → "
          f"{'✓ 제출 후보' if r['stress_mae'] < 19.6 and q99_ok else '✗ 미달'}")
