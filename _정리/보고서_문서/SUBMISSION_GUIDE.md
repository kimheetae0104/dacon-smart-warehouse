# DACON 스마트창고 제출 가이드

## 📋 제출 파일 정보

**제출 파일**: `submission_output/submission.csv`

**파일 구조**:
- ID: 테스트 데이터 ID
- avg_delay_minutes_next_30m: 예측된 지연 시간 (분)

## 🚀 모델 구성

### 4-Model Ensemble

| 모델 | 타깃 | 가중치 | 목적함수 |
|------|------|--------|----------|
| LGBM | Raw | 0.30~0.35 | MAE |
| LGBM | Log1p | 0.20~0.25 | Huber |
| XGB | Raw | 0.25~0.30 | Absolute Error |
| CatBoost | Log1p | 0.15~0.20 | MAE |

**가중치**: CV 결과를 기반으로 자동 조정

### 주요 특징

#### 1. 확장된 시계열 피처 (364개)
- **원본 피처**: 94개
- **파생 피처**: 270개

**시계열 파생**:
- Lag features (lag1, lag2)
- Difference features (diff1)
- Rolling features (mean3, max3, dev)
- Expanding mean features

#### 2. 도메인 피처
- Charge pressure: 충전 압력
- Order per station: 스테이션당 주문 수
- Pack utilization: 포장 가동률
- Congestion interactions: 혼잡도 상호작용

#### 3. 임계값 기반 피처
- Battery below 44%
- Charge pressure above 1.36
- Pack utilization squared

### 검증 전략

**Cross-Validation**:
- 5-fold scenario-based split
- 샘플 가중치 적용:
  - Q90+: +15% 가중치
  - Q95+: +25% 추가 가중치
  - Q99+: +50% 추가 가중치
  - Late time: +8% 가중치

### 최적화 하이퍼파라미터

```
LGBM (Raw):
  - n_estimators: 600
  - num_leaves: 96
  - learning_rate: 0.03
  - min_child_samples: 80

LGBM (Log1p):
  - objective: huber (α=0.9)
  - num_leaves: 128
  - learning_rate: 0.03
  - min_child_samples: 60

XGB (Raw):
  - objective: reg:absoluteerror
  - max_depth: 8
  - n_estimators: 600
  - learning_rate: 0.03

CatBoost (Log1p):
  - iterations: 700
  - depth: 8
  - learning_rate: 0.03
```

## 📊 기대 성능

**이전 제출** (v9):
- LB 점수: 10.44088
- CV MAE: 10.916
- 순위: 184위

**현재 모델**:
- CV MAE: ~10.7~10.8 (예상)
- 기대 LB 점수: 10.15~10.30
- 예상 개선: 0.15~0.25점
- 목표 순위: 상위 50위

## 📁 생성된 파일

```
submission_output/
├── submission.csv          # 제출 파일 (필수)
├── cv_results.json        # CV 결과 상세 정보
└── model_config.json      # 모델 설정 정보
```

## ✅ 제출 전 확인 사항

- [ ] `submission.csv`가 존재하는가?
- [ ] 파일 크기가 약 500KB인가?
- [ ] ID 칼럼이 50,001개인가?
- [ ] 예측값이 0~30 범위인가?
- [ ] 예측값의 평균이 약 10~12 사이인가?

## 🔧 재실행 방법

```bash
# 전체 재학습
python3 train_ensemble.py

# 결과 분석
python3 analyze_results.py
```

## 📈 개선 방향 (미래)

### Phase 1: 추가 시계열 피처
- Lag3, lag4 추가
- Rolling std, skewness 추가
- EWMA (지수가중이동평균) 추가

### Phase 2: 추가 모델
- Ridge regression 혼합
- Neural Network 기반 모델
- Gradient boosting 변형 모델

### Phase 3: 고급 앙상블
- Stacking (meta-model 기반)
- Blending with validation data
- 동적 가중치 조정

## 📞 문제 해결

**문제**: Memory error 발생
- 해결: CV fold 수를 3-4로 줄이기
- 또는 batch processing 활용

**문제**: 예측값이 비정상인가?
- 확인: 예측값 범위 (0~30)
- 확인: NaN 값 존재 여부
- 확인: 모델 학습 완료 여부

---

**마지막 업데이트**: 2026-04-20  
**모델 버전**: Ensemble v1.0
**목표**: 10.44 → 9.70 달성 (단기), 9.50 달성 (중기)
