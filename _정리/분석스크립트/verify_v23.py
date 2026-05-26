"""
V23 완료 후 자동 검증 스크립트
실행: python3 verify_v23.py
"""
import numpy as np, pandas as pd, json
from pathlib import Path

BASE = Path("/Users/gimhuitae/공모전/스마트창고공모전DACON")
OUTPUT_DIR = BASE / "submission_output_v23_clean"
TMP_DIR    = BASE / ".val_tmp"
DATA_DIR   = BASE / "open (1)"

PASS = "✅"; FAIL = "❌"; WARN = "⚠️"

def check(name, condition, detail=""):
    status = PASS if condition else FAIL
    print(f"  {status} {name}" + (f"  ({detail})" if detail else ""))
    return condition

print("=" * 60)
print("  V23 검증 체크리스트")
print("=" * 60)

errors = []

# 1. 결과 파일 존재 확인
result_path = OUTPUT_DIR / "result.json"
if not check("result.json 존재", result_path.exists()):
    print("  → V23 아직 미완료"); errors.append("미완료"); exit(1)

with open(result_path) as f:
    result = json.load(f)

print(f"\n[1] 기본 지표")
cv_mae = result["cv_mae"]
stress_mae = result["stress_oof_mae"]
exp_lb = result["expected_lb"]
n_feat = result["features"]
log_w = result["log_weight"]
time_min = result["time_min"]

check("CV MAE < 9.0", cv_mae < 9.0, f"{cv_mae:.4f}")
check("Stress MAE < V14(10.6259)", stress_mae < 10.6259, f"{stress_mae:.4f}")
check("예상 LB < 10.14018", exp_lb < 10.14018, f"{exp_lb:.4f}")

# V14 비교
print(f"\n[2] V14 대비 비교")
print(f"  V14 CV:         8.5648  → V23: {cv_mae:.4f}  {'개선' if cv_mae < 8.5648 else '악화'}")
print(f"  V14 stress_mae: 10.6259 → V23: {stress_mae:.4f}  {'개선' if stress_mae < 10.6259 else '악화'}")
print(f"  V14 예상 LB:    10.1421 → V23: {exp_lb:.4f}  {'개선' if exp_lb < 10.1421 else '악화'}")

# 2. 제출 파일 검증
print(f"\n[3] 제출 파일 검증")
sub_files = list(OUTPUT_DIR.glob("submission_v23*.csv"))
if not check("제출 파일 존재", len(sub_files) > 0):
    errors.append("제출파일없음")
else:
    sub_path = sub_files[0]
    sub = pd.read_csv(sub_path)
    sample = pd.read_csv(DATA_DIR / "sample_submission.csv")

    check("행 수 일치(50000)", len(sub) == 50000, f"{len(sub)}")
    check("컬럼 정상", list(sub.columns) == ["ID","avg_delay_minutes_next_30m"])

    # ID 순서 검증 (핵심!)
    id_match = (sub["ID"].values == sample["ID"].values).all()
    check("ID 순서 = sample_submission 순서", id_match)
    if not id_match:
        errors.append("ID순서불일치")
        mismatch_idx = np.where(sub["ID"].values != sample["ID"].values)[0]
        print(f"    불일치 예시: sub={sub['ID'].iloc[mismatch_idx[0]]}, sample={sample['ID'].iloc[mismatch_idx[0]]}")

    # 예측값 통계
    preds = sub["avg_delay_minutes_next_30m"].values
    pred_mean = preds.mean()
    pred_max = preds.max()
    pred_p99 = np.quantile(preds, 0.99)
    print(f"\n[4] 예측값 통계 (V14 비교)")
    print(f"  mean:  {pred_mean:.2f}  (V14: 19.41)  {'OK' if pred_mean < 22 else WARN + ' 과예측 의심'}")
    print(f"  max:   {pred_max:.2f}   (V14: 73.95)  {'OK' if pred_max < 100 else WARN + ' 과예측 의심'}")
    print(f"  p99:   {pred_p99:.2f}   (V14: 53.67)  {'OK' if pred_p99 < 80 else WARN + ' 과예측 의심'}")
    check("예측 mean < 22 (과예측 없음)", pred_mean < 22, f"{pred_mean:.2f}")
    check("예측 max < 100", pred_max < 100, f"{pred_max:.2f}")
    check("결측값 없음", not sub["avg_delay_minutes_next_30m"].isna().any())
    check("음수 없음", (preds >= 0).all(), f"min={preds.min():.4f}")

# 3. OOF 파일 검증
print(f"\n[5] OOF 파일 검증")
oof_path = TMP_DIR / "oof_V23.csv"
if check("OOF 파일 존재", oof_path.exists()):
    oof = pd.read_csv(oof_path)
    check("OOF 행 수(250000)", len(oof) == 250000, f"{len(oof)}")

    stress_ids = set(pd.read_csv(BASE / "stress_scenario_ids.csv")["scenario_id"].values)
    is_stress = oof["scenario_id"].isin(stress_ids)
    oof_stress_mae = np.abs(oof.loc[is_stress, "y_true_raw"] - oof.loc[is_stress, "pred_raw"]).mean()
    check("OOF stress MAE 일치", abs(oof_stress_mae - stress_mae) < 0.01,
          f"oof={oof_stress_mae:.4f} result={stress_mae:.4f}")

print(f"\n[6] 기타 정보")
print(f"  Features: {n_feat}")
print(f"  Log weight: {log_w:.2f}")
print(f"  학습 시간: {time_min:.1f}분")
print(f"  테스트 pred mean: {result.get('test_pred_mean', 'N/A')}")
print(f"  테스트 pred max: {result.get('test_pred_max', 'N/A')}")

print("\n" + "=" * 60)
if errors:
    print(f"  {FAIL} 오류 발견: {errors}")
    print("  → 제출 전 반드시 수정 필요!")
else:
    print(f"  {PASS} 모든 검증 통과! 제출 가능")
    if stress_mae < 10.6259:
        print(f"  → V14 대비 stress_mae 개선: {10.6259 - stress_mae:.4f}점 향상")
        print(f"  → 예상 LB: {exp_lb:.4f} (V14: 10.1421)")
print("=" * 60)
