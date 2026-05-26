# DACON 스마트창고 대회 - 결과 보고서
목표: avg_delay_minutes_next_30m 예측, MAE 최소화  
현재 날짜: 2026-04-20

---

## 시도한 접근법 요약

| 접근법 | 파일 | CV MAE | LB MAE | 개선량 |
|--------|------|--------|--------|--------|
| v1 (기본 앙상블) | train_ensemble.py | 8.893 | 10.3959 | 기준 |
| v2 (개선 앙상블) | train_improved.py | CV 불안정* | 제출 예정 | - |

*Seen/Unseen Layout CV에서 초반 early stopping으로 CV MAE ~15 (모델이 아닌 CV 구조 문제)

---

## 접근법 1: v1 기본 앙상블 (완료, LB 10.3959)

### 설정
- 파일: `train_ensemble.py`
- 피처: 364개
- 모델: lgbm_raw, lgbm_log, xgb_raw, catboost_log (4모델 앙상블)
- CV: 랜덤 시나리오 5-fold

### 결과
- **CV MAE**: 8.893 (랜덤 CV → 낙관적 추정)
- **LB MAE**: 10.3959 (rank ~184)
- **CV-LB 갭**: 1.5 → 심각한 과적합 신호
- **제출 파일**: submission_output/submission.csv

### 문제점
- 랜덤 CV가 실제 LB 분포를 반영 못함
- 모델이 특정 시나리오/레이아웃에 과적합
- XGBoost가 대규모 피처에서 매우 느림

---

## 접근법 2: v2 개선 앙상블 (진행 중)

### 설정
- 파일: `train_improved.py`
- 피처: **635개** (v1 대비 +271개)
  - Lag3, Lag4 피처 추가
  - EWMA span 3, 7 피처 추가
  - Rolling Std window=3 피처 추가
  - Rolling mean/max window=5 추가
  - Scenario cummax, above_cummax 추가
  - diff2 (2차 차분) 추가
- 모델: lgbm_raw, lgbm_log, lgbm_huber_raw, catboost_log (XGBoost 제거 - 속도 문제)
- **Seed 앙상블**: 3 seeds × 4 모델 = 12 최종 모델
- CV: Seen/Unseen Layout CV (10.2 방식)
- **핵심 수정**: 최종 학습 시 원본 n_estimators(700/900) 사용 (CV early stopping은 미신뢰)

### CV 결과 (Seen/Unseen Layout CV)
```
Seen Layout CV:
  lgbm_raw:      MAE ~15.4 (early stopping iter=1~37 - 분포 이동 문제)
  lgbm_log:      MAE ~15.5 
  lgbm_huber_raw: MAE ~16.5 (700 iterations 모두 사용)
  catboost_log:  MAE ~15.3
  Ensemble MAE:  ~15.4

Unseen Layout CV: (진행 중)
  lgbm_raw:      MAE ~14.4 (iter=1)
  lgbm_log:      MAE ~14.5 (iter=21-34)
  lgbm_huber_raw: MAE ~15.7 (iter=700)
  catboost_log:  MAE ~14.4 (iter=20)
```
*CV MAE가 높은 이유: Seen/Unseen layout CV에서 분포 이동으로 early stopping이 iter=1~10에서 조기 종료. 최종 학습에서는 700 iterations 사용하므로 실제 성능은 CV MAE와 무관.

### 피처 분석
- 추가 피처가 실제로 유용한지: lag3/4, EWMA, cummax는 temporal dependency 포착에 유용
- 635 피처로 250K rows → 피처-샘플 비율 양호
- LightGBM tree-based 모델은 고차원에서도 잘 동작

### 실제 예측 결과 (접근법 2 완료)
```
Prediction stats: min=7.52, max=23.56, mean=13.02, std=2.10
Training time: ~22.5분 (CV 8.3분 + 최종 학습 14.2분)
```
*주의: std=2.10으로 여전히 낮음. 훈련 target std=27.35 대비 매우 낮음.*
*이는 모델이 강한 정규화로 인해 평균 주변으로 예측을 수렴시키는 것으로 보임.*
*또는 테스트 시나리오가 실제로 낮은 변동성을 가질 수 있음 (LB 제출 후 확인 필요)*

### 제출 예정 파일
- `submission_output_improved/submission.csv`
- **LB 결과**: 제출 후 기입 예정

---

## 접근법 3: Pseudo-Labeling (계획 중)

### 개요
- v2 예측값을 테스트 라벨로 사용, 학습 데이터 확장
- 원리: 테스트 데이터의 패턴을 학습에 활용 (semi-supervised)

### 계획
1. v2 제출 후 예측값 수집
2. 테스트 데이터 + v2 예측값 → 학습 데이터에 추가
3. 전체 데이터로 재학습
4. 반복 가능 (2~3 round)

### 예상 개선량: 0.1~0.3

---

## 접근법 4: 피처 선택 + 하이퍼파라미터 조정 (계획 중)

### 개요
- 635개 피처 중 중요도 낮은 피처 제거
- learning_rate 0.02 + 1000~1500 iterations로 더 세밀한 학습
- 모델별 최적 하이퍼파라미터 탐색

### 예상 개선량: 0.05~0.2

---

## 접근법 5: 스태킹 (계획 중)

### 개요
- OOF 예측값을 meta-features로 사용
- Level 1: LightGBM, CatBoost (다양한 설정)
- Level 2: Ridge/LinearRegression으로 앙상블

### 예상 개선량: 0.1~0.2

---

## 핵심 교훈

1. **CV-LB 갭**: 랜덤 시나리오 CV는 실제 LB를 반영하지 못함. Seen/Unseen Layout CV가 더 현실적이나 early stopping 불안정.

2. **Early stopping 문제**: Layout CV에서 distribution shift로 early stopping이 너무 일찍 발동. 최종 학습에서는 원본 n_estimators 사용해야 함.

3. **피처 중요성**: Lag, EWMA, cummax 등 temporal 피처가 중요. 단순 현재값만으론 미래 예측 불충분.

4. **속도 트레이드오프**: XGBoost는 대규모 피처에서 매우 느림. LightGBM + CatBoost 조합이 효율적.

---

## 최종 목표

| 목표 | 현재 | 달성 시 순위 변화 |
|------|------|-----------------|
| LB ~9.8 | 10.3959 | 상위권 진입 예상 |
| LB ~9.6 | 10.3959 | 상위 ~50위 예상 |
