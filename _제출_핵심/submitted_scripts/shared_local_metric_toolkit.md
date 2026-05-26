# 공통 로컬 검증 지표 적용 가이드

작성일: 2026-04-22

## 목적

팀원별 모델이 서로 다른 코드로 학습되더라도 같은 기준으로 비교하기 위한 공통 로컬 지표 가이드다.

현재 추천 비교 기준:

1. stress MAE
2. hybrid MAE
3. overall OOF MAE
4. q95/q99 tail MAE
5. prediction distribution

---

## 1. 예측 파일 표준 형식

팀원 모델은 먼저 아래 형식의 예측 CSV를 만들어야 한다.

| 컬럼 | 설명 |
|------|------|
| `scenario_id` | 시나리오 ID |
| `scenario_step` | 시나리오 내 타임스텝 |
| `y_true_raw` | 실제 타깃, 원본 분 단위 |
| `pred_raw` | 예측값, 원본 분 단위 |

예시:

```csv
scenario_id,scenario_step,y_true_raw,pred_raw
1,1,12.5,11.8
1,2,13.0,12.6
```

주의:

- `log1p`로 학습했더라도 평가 파일에는 반드시 `expm1` 복원 후 raw 분 단위로 저장한다.
- stress holdout을 평가하려면 해당 stress 시나리오는 학습에서 제외되어 있어야 한다.
- 제출용 full-fit 모델 예측으로 stress를 평가하면 안 된다.

---

## 2. 추가 입력 파일

### Stress scenario 파일

필수 컬럼:

| 컬럼 | 설명 |
|------|------|
| `scenario_id` | stress holdout으로 볼 시나리오 ID |

권장 기준:

- adversarial/test-like score 상위 500개 시나리오
- 총 12,500행 평가

### Train layout 파일

필수 컬럼:

| 컬럼 | 설명 |
|------|------|
| `scenario_id` | 시나리오 ID |
| `scenario_step` | 타임스텝 |
| `layout_id` | 레이아웃 ID |

### Test layout 파일

필수 컬럼:

| 컬럼 | 설명 |
|------|------|
| `layout_id` | test에 등장하는 레이아웃 ID |

---

## 3. 실행 방법

공통 스크립트는 아래 입력을 받아 지표를 JSON으로 출력한다.

```bash
python local_validation_metrics.py \
  --preds oof_or_holdout_predictions.csv \
  --stress-scenarios stress_scenarios.csv \
  --train-layout train_layout.csv \
  --test-layout test_layout.csv \
  --out-json metric_result.json
```

최소 실행:

```bash
python local_validation_metrics.py \
  --preds oof_or_holdout_predictions.csv
```

최소 실행에서는 `overall_mae`, tail 지표, 예측 분포만 계산된다.

---

## 4. 출력 지표 해석

### overall_mae

전체 예측 행 기준 MAE다. 일반 OOF 성능을 확인하는 용도다.

### stress_mae

stress scenario에 해당하는 행만 본 MAE다.

현재 가장 중요한 1순위 지표다.

해석:

- 낮을수록 좋다.
- 같은 stress scenario set, 같은 holdout 제외 조건에서만 비교 가능하다.
- 현재 기준으로 v13은 10.6505, v14는 10.6259 수준이었다.

### hybrid_mae

layout 일반화 확인용 지표다.

계산식:

```text
hybrid = seen_layout_mae * 0.6 + unseen_layout_mae * 0.4
```

해석:

- stress가 비슷하면 hybrid가 낮은 모델을 우선한다.
- stress가 좋아져도 hybrid가 크게 나빠지면 제출 리스크가 있다.

### q95/q99 MAE와 bias

극단 지연 구간을 얼마나 과소예측하는지 확인한다.

해석:

- `bias`가 큰 음수면 고지연을 낮게 예측한다는 뜻이다.
- tail MAE만 좋아지고 stress가 나빠지면 제출 후보로 보지 않는다.

### prediction distribution

예측값 분포 sanity check다.

중요 항목:

- `pred_mean`
- `pred_p95`
- `pred_p99`
- `pred_max`

예측 max가 지나치게 낮으면 tail 압축 가능성이 높다.

---

## 5. 비교 시 반드시 맞춰야 하는 조건

아래 조건이 다르면 지표를 직접 비교하면 안 된다.

1. stress scenario set이 같은가
2. stress rows가 학습에서 제외됐는가
3. 평가값이 raw 분 단위인가
4. 같은 `(scenario_id, scenario_step)` row 기준인가
5. layout_id 매핑 기준이 같은가
6. full-fit 제출 예측이 아니라 holdout/OOF 예측인가

특히 stress MAE가 9점대처럼 매우 낮게 나오면 먼저 위 조건을 확인해야 한다.

---

## 6. 제출 후보 판정 규칙

권장 규칙:

| 상황 | 판단 |
|------|------|
| stress 개선 + hybrid 보합/개선 | 제출 후보 |
| stress 소폭 개선 + hybrid 큰 악화 | 보류 |
| OOF 개선 + stress 악화 | 제외 |
| tail 개선 + stress 악화 | 제외 |
| weak LSTM이 diversity만 있음 | 큰 비중 금지 |

현재 기준:

- stress가 0.02 이상 개선되면 제출 후보로 볼 수 있다.
- stress가 0.01 미만 개선이면 hybrid와 prediction distribution을 같이 본다.
- 새 track은 baseline 대비 stress가 0.03 이상 좋아질 때만 큰 비중으로 채택한다.

---

## 7. 공유 시 권장 보고 양식

팀원별 결과 공유는 아래 표 형식을 권장한다.

| 모델 | overall MAE | stress MAE | hybrid MAE | q95 MAE | q99 MAE | pred max | 비고 |
|------|------------:|-----------:|-----------:|--------:|--------:|---------:|------|
| model_a |  |  |  |  |  |  |  |

추가로 반드시 적을 것:

- stress holdout을 학습에서 제외했는지
- log1p 모델이면 expm1 복원 후 평가했는지
- 사용한 앙상블 비율
- 예측 max와 top 1% 분포가 이전 고득점 제출과 비슷한지

---

## 8. 한 줄 결론

공통 비교는 `stress MAE`를 1순위로 보고, `hybrid MAE`로 layout 일반화 리스크를 확인한다. OOF만 좋거나 tail만 좋은 모델은 제출 후보로 보지 않는다.
