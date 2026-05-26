# DACON 스마트창고 대회 - 작업 보고서

작성일: 2026-04-20  
목표: avg_delay_minutes_next_30m 예측 MAE 최소화 → LB 6.0 이하

---

## 1. 현재 결과 요약

| 버전 | 파일 | LB MAE | 예측 std | 주요 특징 | 상태 |
|------|------|--------|---------|---------|------|
| V1 | train_ensemble.py | **10.3959** | 15.71 | 기준 모델 (정상) | 제출 완료 |
| V2 | train_improved.py | 미제출 | 2.10 | SEQ_COLS 버그 | 폐기 |
| V4 | train_v4.py | 미제출 | 1.29 | SEQ_COLS 버그 + calibration | 폐기 |
| V5 | train_v5.py | 미제출 | 2.04 | SEQ_COLS 버그 | 폐기 |
| **V6** | **train_v6.py** | **학습 중** | **TBD** | **버그 수정 + 시나리오 집계** | 진행 중 |

---

## 2. 데이터 분석 결과

### 2-1. 타겟 분포
```
mean = 18.96, median = 9.03, std = 27.35
min = 0, max = 715.86
q90 = 45.24, q95 = 60.79, q99 = 120.85
```
- 심한 우편향 분포 (median ≪ mean)
- 70%가 15 이하 → 모델이 중앙값으로 수렴하면 MAE ≈ 14.6

### 2-2. 핵심 분석 결과

| 예측 방법 | MAE |
|---------|-----|
| 전체 median(9.03) 예측 | 14.61 |
| Layout 평균 예측 | 15.43 |
| **시나리오 평균 예측** | **5.15** ← 이론적 목표 |
| Ridge 회귀 (12개 피처) | 11.84 |
| V1 (LightGBM ensemble) | 10.40 (LB) |

- **시나리오 평균 MAE = 5.15**: 각 시나리오의 평균 지연을 정확히 예측하면 6.0 이하 달성 가능
- **타겟 자기상관 r = 0.007**: 이전 타임스텝 타겟으로 다음 예측 불가 (autoregressive 접근법 무효)
- **최대 상관 단일 피처**: robot_idle (r = -0.44), robot_charging (r = 0.32), low_battery_ratio (r = 0.34)

### 2-3. 시나리오 간/내 분산 구조
```
시나리오 간: std of means = 21.78  (큰 차이 존재)
시나리오 내: mean of stds = 6.69   (내부 변동도 존재)
```
→ 핵심 신호는 시나리오 수준, 즉 "이 시나리오는 전반적으로 혼잡한가?"

---

## 3. 발견한 핵심 버그 3가지

### 버그 1: 잘못된 SEQ_COLS 컬럼명 (V2~V5 전체)

```python
# V2~V5 (잘못됨) → 데이터에 존재하지 않는 컬럼
SEQ_COLS = ['avg_trip_duration', 'charge_cycle_count', 'battery_avg', 
            'queue_depth', 'avg_processing_time', ...]

# V1/V6 (올바름) → 실제 데이터 컬럼명
SEQ_COLS = ['battery_mean', 'charge_queue_length', 'avg_charge_wait', 
            'congestion_score', 'blocked_path_15m', ...]
```

**영향**: 22개 SEQ_COLS 중 5개가 없는 컬럼 → 해당 lag/rolling 피처 전부 0 → 예측 std 15→2로 붕괴

### 버그 2: NaN 처리 방식 차이

```python
# V2~V5 (잘못됨): NaN 유지
return df[feat_cols].astype(np.float32)  # NaN 그대로

# V1/V6 (올바름): fillna(0)
return feat.fillna(0.0)
```

**영향**: t=0에서 모든 lag 피처가 NaN → LightGBM NaN 처리가 예측 분산 붕괴  
**증거**: 동일 피처, fillna(0) 적용 시 std=17.10 vs NaN 유지 시 std=2.36

### 버그 3: Early Stopping 오작동 (V2~V5)

- Seen/Unseen Layout CV에서 분포 이동으로 early stopping이 iter=1~37에서 조기 종료
- Random hold-out 보정에서도 lgbm_raw가 best_iter=1 (정상 학습 불가)
- 결과: 100 iteration으로 clamp → 심각한 underfitting

**근본 원인**: MAE 목표 + 극단 우편향 타겟 + 검증 분포 이동 → 첫 트리 후 즉시 overfitting 신호

---

## 4. 버전별 상세 내역

### V1 (train_ensemble.py) — LB 10.3959 ✅
- 피처: 364개 (22 SEQ_COLS × 6 = 132 lag + ratio + layout)
- 모델: LGBM raw/log + XGB raw + CatBoost log (4개)
- 학습: 고정 600~700 iterations, early stopping 없음
- 샘플 가중치: q90/q95/q99 bonus + late time_idx bonus
- CV: random 5-fold GroupKFold (MAE 8.89, LB와 1.5 갭)
- **정상 작동**: fillna(0) 사용, 예측 std=15.71

### V2 (train_improved.py) — 폐기
- 시도: lag3/4, EWMA, cummax 피처 추가 (635개)
- **버그 1 존재**: 잘못된 SEQ_COLS → 실제는 222개만 유효
- **버그 2 존재**: NaN 처리 → 예측 std=2.10
- 결론: 제출해도 V1보다 나쁠 가능성 높음

### V3 (train_v3.py) — 실행 안 함
- Seen/Unseen Layout CV 사용 → early stopping iter=1~37
- `recommended_iters = CV_best_iter × 1.1` → 40 iterations로 underfitting
- 올바른 SEQ_COLS 사용하지만 early stopping 버그로 실패

### V4 (train_v4.py) — 폐기
- random hold-out calibration → best_iter=1 (lgbm_raw)
- 537 피처 (올바른 SEQ_COLS)
- **버그 2 존재**: NaN → std=1.29

### V5 (train_v5.py) — 폐기
- 537 피처, 고정 700 iterations
- **버그 2 존재**: NaN → std=2.04
- V1의 fillna(0)만 적용했어도 std~15 나왔을 것

### V6 (train_v6.py) — 현재 학습 중 🔄
- **버그 1/2 수정**: 올바른 SEQ_COLS + fillna(0)
- 피처: 422개
  - lag1/lag2/diff1/rollmean3/rollmax3/dev_roll3 (V1 수준)
  - 시나리오 집계 피처 추가: 22 SEQ_COLS × 4 통계 = 88개 (핵심 혁신)
  - ratio/pressure/onset 피처
- 모델: LGBM raw/log/huber + CatBoost log (4개 × 4 seeds = 16모델)
- 고정 700/900 iterations

---

## 5. 시나리오 집계 피처 전략

### 아이디어
테스트 데이터에는 2000개 시나리오 × 25 타임스텝이 동시에 주어짐.  
타겟 없이 피처만으로 시나리오 전체 집계가 가능 → leakage 없음.

```python
# 각 시나리오의 25개 타임스텝 피처를 집계
for col in SEQ_COLS:
    stats = df.groupby('scenario_id')[col].agg(['mean', 'max', 'std', 'min'])
    # congestion_score__s_mean, congestion_score__s_max, ...
```

### 근거
- 시나리오 평균 예측 시 MAE = **5.15** (V1 LB=10.40 대비 절반)
- 시나리오 간 분산이 크므로 (std of means = 21.78) 시나리오 수준 특성이 핵심
- 고혼잡 시나리오: s_mean(congestion_score) 높음 → delay 높음 예측 가능

---

## 6. 10 이하 달성 로드맵

### 현재 상태
- V1 LB: 10.3959
- 퍼블릭 10.2 코드 LB: 10.2 (참조 기준)
- 이론적 하한: ~5.15 (시나리오 평균 예측 기준)

### 단계별 접근

**Step 1 — 버그 수정 (V6, 진행 중)**
- 올바른 SEQ_COLS + fillna(0)
- 예상 LB: 10.2 수준 (10.2 코드 재현)

**Step 2 — 시나리오 집계 추가 (V6에 포함)**
- 시나리오 전체 피처 집계 (mean/max/std/min)
- 예상 LB: 9.0~9.5 범위 목표

**Step 3 — 추가 개선 (향후)**
- XGBoost 추가 (raw + log 모델 다양성)
- 더 많은 seeds (4→6)
- Pseudo-labeling (예측값으로 테스트 데이터 보강)
- 시나리오 집계 × 시간 위치 피처 교차

---

## 7. 핵심 교훈

1. **SEQ_COLS 컬럼명**: 실제 데이터 컬럼명과 일치해야 함. 존재하지 않는 컬럼은 모두 0이 되어 lag 피처 무효화.

2. **fillna(0) 필수**: LightGBM의 NaN 처리가 이 데이터에서 예측 분산 붕괴를 유발. V1 방식대로 0으로 채워야 정상 작동.

3. **Early stopping 불신**: 이 데이터의 MAE 목표 + 우편향 분포 + 검증 분포 이동 조합에서 early stopping은 iter=1~37에서 오작동. 고정 iteration 사용이 안전.

4. **시나리오 집계가 핵심 신호**: 시나리오 평균 MAE=5.15. 개별 타임스텝이 아닌 시나리오 수준 특성을 피처로 잡는 것이 성능 도약의 열쇠.

5. **퍼블릭 10.2 코드 구조**: lag1/lag2/diff1/rollmean3_prev/dev_rollmean3_prev + 22개 SEQ_COLS + ratio/threshold 피처 + raw/log 혼합 앙상블 + 높은 타겟 업웨이팅이 기반.

---

## 8. 제출 파일 현황

| 파일 | 상태 | 비고 |
|------|------|------|
| submission_output/submission.csv | LB 제출 완료 (10.3959) | V1 |
| submission_output_v6/submission.csv | 학습 중 | V6 (다음 제출 후보) |

---

*V6 학습 완료 후 예측 std가 10+ 이면 즉시 제출. std < 5이면 추가 디버깅 필요.*
