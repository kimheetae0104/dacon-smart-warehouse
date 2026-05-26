# LB 개선 설계 문서

작성일: 2026-04-22  
현재 LB: 10.14018  
목표 LB: 8.0 이하  
환경: MacBook M4 Pro 24GB RAM  
제약: 하루 1회 제출

---

## 1. 핵심 문제 진단

### 1-1. 분포 갭 (가장 큰 원인)
- Adversarial validation AUC = **1.0000**
- Train mean prob: 0.0001 / Test mean prob: 0.9962
- 의미: train/test 분포가 완전히 다름 → test에 일반화 어려움
- **원인 피처 진단 필요**: adversarial 모델 feature importance로 어떤 피처가 갭을 만드는지 먼저 파악

### 1-2. Layout 갭
- Test layout 100개 중 50개가 unseen layout
- 물리 피처(eff_cap, charger_util 등)로 일부 보완 중이나 미완

### 1-3. Tail 예측 약점
- 타깃: mean 18.96, max 715.86, p99 120.85 (극심한 heavy tail)
- log1p 모델은 tail 압축, raw 모델은 단독으로 약함

### 1-4. 검증 한계
- Stress holdout test-like score 최대 0.036 (test mean 0.9962 대비)
- **LB-로컬 상관 추적 필수**: 제출할 때마다 (stress MAE → LB) 기록해 보정

---

## 2. LB-로컬 상관 추적 방법

매 제출 시 아래 테이블에 기록:

| 버전 | stress MAE | hybrid MAE | LB | stress→LB 비율 |
|------|----------:|----------:|----:|---------------:|
| v13  | 10.6505 | 8.4172 | 10.15795 | 0.955 |
| v14  | 10.6259 | 8.2658 | 10.14018 | 0.955 |
| v15  | (측정 후) | | | |

현재 비율: LB ≈ stress MAE × 0.955  
→ LB 8.0 달성 = stress MAE **8.38** 이하 필요

> **비율 재보정 기준**: sample reweighting 등 학습 전략이 바뀌면 OOF 기반 stress MAE의 의미가 달라질 수 있음.
> 새 전략 첫 제출 이후 비율이 0.92~0.98 범위를 벗어나면 재보정 후 이후 Phase 목표 수치 업데이트.

---

## 3. 개선 전략

### Phase 0: 원인 진단 (코드 실행, 제출 없음)
**adversarial feature importance 분석**

1. adversarial 모델(train=0, test=1)의 피처 중요도 상위 20개 추출
2. 중요도 높은 피처 = train/test 갭을 만드는 피처
3. 판단:
   - 해당 피처 **제거** 또는 **layout 정규화 변환** 적용
   - 또는 해당 피처들의 분포를 직접 확인해 원인 이해
4. 예상 소요 시간: 30분

---

### Phase 1: Pack Saturation + 결측 처리 강화 (v15)
**목표: stress MAE < 10.2 → LB < 9.75**
(피처 3개 추가 수준이므로 큰 개선 기대는 어렵지만, 어떤 개선이든 제출 기회 활용)

#### 3-1. Pack Saturation 피처 (v14 보고서 권장)
```python
pack_saturation = 1 / clip(1 - pack_utilization, 0.01, None)
pack_saturation_x_order_pressure = pack_saturation * order_per_station
pack_saturation__expmean_prev = ewm(pack_saturation, alpha=0.3)
```
가설: 포장 스테이션 가동률이 1에 가까울수록 지연이 비선형 급증

#### 3-2. 결측치 처리 강화
현재: 단순 median 채우기 → 한계: 정상 상황처럼 보여 신호 손실

변경:
- 원본 결측 컬럼마다 `{col}__is_missing` indicator 피처 추가
- 결측 패턴이 특정 시나리오에 집중되는지 확인 후 시나리오 레벨 결측 비율 피처 추가
  ```python
  df['missing_ratio'] = df.isnull().mean(axis=1)
  df['sc_missing_ratio'] = df.groupby('scenario_id')['missing_ratio'].transform('mean')
  ```

#### 3-3. Adversarial 상위 피처 제거/변환
Phase 0 진단 결과 적용

---

### Phase 2: Sample Reweighting + Unseen Layout CV (v16)
**목표: stress MAE 9.5 이하 → LB < 9.1**
**(누적 구조: v15 피처셋 전체 유지 + reweighting + CV 전략 변경)**

#### 3-4. Sample Reweighting
학습 시 어려운 샘플에 가중치 부여:
- Stress 시나리오 (test-like score 상위 500개): weight 3.0
- Unseen layout 시나리오: weight 2.0
- 나머지: weight 1.0

#### 3-5. Unseen Layout 포함 CV
각 fold에 unseen layout 시나리오가 반드시 validation에 포함되도록 stratified split 변경

#### 3-6. 타깃 변환 전략
현재 log1p 외 추가 실험:
- `sqrt(y)` 변환 → tail 압축이 log보다 약해 큰 값 예측 개선 가능
- Huber loss (delta=10~30) → tail 이상값에 덜 민감

---

### Phase 3: Adversarial Reweighting (v17)
**목표: stress MAE 9.0 이하 → LB < 8.6**
**(누적 구조: v16 피처셋 + CV 전략 유지 + adversarial reweighting 추가)**

- test-like score를 직접 sample weight로 변환:
  ```python
  weight_i = softmax(test_like_score_i * temperature)
  ```
- Temperature 탐색: 5, 10, 20
- Phase 0 결과에서 갭 원인 피처를 제거하고 학습

---

### Phase 4: 앙상블 다양성 극대화 (v18)
**목표: stress MAE 8.5 이하 → LB < 8.1**
**(누적 구조: v17 트리 모델 유지 + LSTM 재학습 + 최적 blend 탐색)**

- LSTM 재학습 (M4 Pro MPS 가속, epoch/depth 강화)
- 트리(log/raw 2-track) + LSTM 최적 비율 재탐색
- Pseudo-labeling 조건:
  - 사용 대상: v17 예측값 중 예측 분산이 낮은 상위 50% 시나리오만
  - leakage 방지: pseudo-label 시나리오는 별도 fold로 분리, OOF stress 계산에서 제외
  - 비율: train:pseudo = 4:1 혼합부터 시작

---

## 4. 검증 프로토콜 (매 실험 필수)

### 실행 명령
```bash
python local_validation_metrics.py \
  --preds oof_predictions.csv \
  --stress-scenarios stress_scenario_ids.csv \
  --train-layout train_layout_map.csv \
  --test-layout test_layout_ids.csv \
  --out-json metric_result.json
```

### 제출 기준 (통일)
**이전 버전 대비 stress MAE가 낮아지고 hybrid MAE가 크게 악화되지 않으면 제출**

| 조건 | 행동 |
|------|------|
| stress 개선 + hybrid 보합/개선 | 제출 |
| stress 개선 + hybrid 크게 악화 (0.3+ 악화) | 보류 |
| stress 악화 또는 동일 | 보류 (추가 실험) |

---

## 5. 버그 방지 체크리스트 (제출 전 필수)

### ID 매핑
```python
id_map = {row["ID"]: idx for idx, row in te_df.reset_index(drop=True).iterrows()}
test_pred_ordered = np.array([test_pred[id_map[rid]] for rid in sample["ID"]])
sub = sample.copy()
sub["avg_delay_minutes_next_30m"] = test_pred_ordered.clip(0)
assert sub["avg_delay_minutes_next_30m"].isna().sum() == 0
assert len(sub) == len(sample)
```

### 추가 체크리스트
- [ ] 예측값에 음수 없는지 (clip(0) 확인)
- [ ] NaN 없는지
- [ ] 예측 max가 100 이상 존재하는지 (tail 압축 여부)
- [ ] train 피처 엔지니어링과 test 피처 엔지니어링이 동일 로직으로 적용됐는지
- [ ] rolling/ewm 계산 시 train-test leakage 없는지 (shift(1) 적용 확인)
- [ ] sample_weight가 fit() 호출에 실제 전달됐는지
- [ ] OOF 예측이 validation fold에서만 수집됐는지
- [ ] 앙상블 블렌드 가중치 합이 1.0인지
- [ ] 제출 파일 컬럼명이 `avg_delay_minutes_next_30m`인지

---

## 6. 실험 로드맵

**모든 Phase 제출 기준 동일**: 이전 버전 대비 stress 개선 + hybrid 크게 악화 없음

| 단계 | 실험 내용 | 목표 stress | 목표 LB | 비교 대상 |
|------|---------|----------:|--------:|----------|
| Phase 0 | adversarial 피처 분석 | - | - | 제출 없음 |
| v15 | pack_saturation + 결측 강화 + 원인 피처 제거 | < 10.2 | < 9.75 | v14 |
| v16 | sample reweighting + unseen layout CV | < 9.5 | < 9.1 | v15 |
| v17 | adversarial reweighting | < 9.0 | < 8.6 | v16 |
| v18 | LSTM 강화 + pseudo-labeling | < 8.5 | < 8.1 | v17 |
| **최종** | **최적 앙상블** | **< 8.38** | **< 8.0** | v18 |
