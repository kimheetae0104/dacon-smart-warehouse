# 데이터 분석 & 머신러닝 종합 학습 가이드

**작성**: 2026-04-20  
**대상**: DACON 스마트창고 프로젝트를 통한 실전 학습  
**목표**: 개념 이해 → 실전 적용까지 완전한 학습

---

## 📚 목차

1. [핵심 용어 정리](#1-핵심-용어-정리)
2. [머신러닝 모델 이해](#2-머신러닝-모델-이해)
3. [코드 리뷰 & 분석](#3-코드-리뷰--분석)
4. [고급 개념](#4-고급-개념)
5. [실전 최적화](#5-실전-최적화)
6. [함정과 해결책](#6-함정과-해결책)

---

## 1. 핵심 용어 정리

### 1-1. 데이터셋 관련 용어

#### **Train Set (학습 데이터)**
```
정의: 모델을 학습시키는 데 사용하는 데이터
역할: 모델이 패턴을 배우는 교과서
크기: 전체 데이터의 70~80%
예시: train.csv (250,000개 행)
```

#### **Test Set (테스트 데이터)**
```
정의: 모델의 성능을 평가하는 데 사용하는 데이터
역할: 모델이 배운 내용을 실제로 잘 적용하는지 확인
크기: 전체 데이터의 20~30%
예시: test.csv (50,000개 행)
특징: 실제 답(label)이 없음 → 예측값만 제출
```

#### **Validation Set (검증 데이터)**
```
정의: Train 데이터 내에서 성능을 평가하는 데이터
역할: 모델을 튜닝할 때 피드백 주는 역할
생성: CV(Cross-Validation)로 동적으로 생성
중요성: 과적합 방지의 핵심
```

### 1-2. 성능 평가 지표

#### **MAE (Mean Absolute Error)**
```
식: MAE = (1/n) × Σ|y_true - y_pred|

예시:
  실제값: [10, 20, 30]
  예측값: [12, 18, 32]
  오차: [2, 2, 2]
  MAE = (2+2+2)/3 = 2.0

특징:
  ✓ 해석하기 쉬움 (원래 단위)
  ✓ 모든 오차를 동등하게 취급
  ✓ 극단값에 강함
  ✗ 미분 불가능 (x=0에서)

언제 사용: 
  - 대회의 공식 평가지표
  - 실제 비즈니스 관점에서 오류를 측정할 때
```

#### **MSE (Mean Squared Error) vs MAE**
```
MSE = (1/n) × Σ(y_true - y_pred)²

비교:
┌─────────┬──────┬─────┐
│ 모델    │ MAE  │ MSE │
├─────────┼──────┼─────┤
│ A (오차 균등) │ 2.0 │ 4.0 │
│ B (오차 불균등) │ 2.0 │ 10.0 │
└─────────┴──────┴─────┘

MSE가 큼 = 극단값이 큰 오차를 가짐

용도:
  - MSE: 극단값에 더 신경쓸 때 (이상치 탐지)
  - MAE: 균형잡힌 평가 원할 때
```

### 1-3. 피처(Feature) 관련 용어

#### **Feature (특성, 변수)**
```
정의: 모델의 입력 변수 (X)
예시: 우리 데이터에서
  - order_inflow_15m: 15분당 주문 수
  - battery_mean: 평균 배터리 량
  - congestion_score: 혼잡도 점수
  총 364개 피처 사용
```

#### **Target (목표변수, 레이블)**
```
정의: 모델이 예측해야 하는 값 (y)
예시: avg_delay_minutes_next_30m (30분 후 지연시간)
```

#### **Feature Engineering (피처 엔지니어링)**
```
정의: 원본 데이터로부터 새로운 피처를 만드는 과정

기술:
1. 비율 (Ratio)
   order_per_station = order_inflow / pack_station_count
   → 스테이션당 주문 수를 직접 계산

2. 상호작용 (Interaction)
   congestion_x_lowbat = congestion_score * low_battery_ratio
   → 두 현상이 동시에 일어날 때의 영향

3. 임계값 (Threshold)
   battery_below_44 = max(44 - battery_mean, 0)
   → 44% 아래로 내려간 정도 (선형이 아닌 표현)

4. 시계열 (Time Series)
   lag1 = 직전 시점 값
   rolling3 = 최근 3개 평균
   → 시간의 흐름을 모델에 알려줌

효과:
  ✓ 모델이 패턴을 더 쉽게 학습
  ✓ 비즈니스 로직을 모델에 반영
  ✓ 성능 향상
  ✗ 오버피팅 위험 증가
```

### 1-4. 모델 학습 관련 용어

#### **Objective Function (목적함수)**
```
정의: 모델이 최소화하려는 손실함수
역할: 모델이 무엇을 목표로 학습할지 결정

예시:
  MAE: Σ|y_true - y_pred| 최소화
  Huber: MAE와 MSE의 중간 (극단값에 덜 민감)
  
선택의 중요성:
  - 잘못된 목적함수 = 잘못된 모델
  - 우리의 경우: 평가지표(MAE)와 같은 함수 사용
```

#### **Overfitting (과적합)**
```
정의: 모델이 Train 데이터만 너무 잘 학습해서,
      새로운 데이터에는 못 쓸 정도가 된 상태

시각화:
  성능
  │     Train ▯▯▯▯▯ (계속 내려감)
  │     Valid ▱▱▱▱▱▱ (올라감) ← 과적합 시작점
  │     
  └─────────────────────→ 에포크

원인:
  ✗ 피처가 너무 많음
  ✗ 모델이 너무 복잡함
  ✗ 학습을 너무 오래함
  ✗ 정규화 부족

해결:
  ✓ 피처 줄이기
  ✓ Early stopping (학습 중단)
  ✓ 정규화 추가 (L1, L2)
  ✓ 드롭아웃 (신경망)
  ✓ 교차검증 (CV)
```

#### **Underfitting (과소적합)**
```
정의: 모델이 Train도 잘 못 배운 상태
원인: 모델이 너무 단순함
해결: 모델 복잡도 증가, 피처 추가
```

### 1-5. 검증 관련 용어

#### **Cross-Validation (교차검증)**
```
정의: 데이터를 여러 개로 나눠서 번갈아가며 검증하는 방법

과정 (5-Fold CV):
┌─────────────────────────────────────┐
│ Fold 1: Train=[2,3,4,5], Val=[1]   │
│ Fold 2: Train=[1,3,4,5], Val=[2]   │
│ Fold 3: Train=[1,2,4,5], Val=[3]   │
│ Fold 4: Train=[1,2,3,5], Val=[4]   │
│ Fold 5: Train=[1,2,3,4], Val=[5]   │
└─────────────────────────────────────┘

최종 점수 = 5개 점수의 평균

장점:
  ✓ 데이터를 최대한 활용
  ✓ 과적합 탐지 용이
  ✓ 더 안정적인 성능 평가

우리 프로젝트:
  - 5-Fold CV 사용
  - Scenario 기준으로 분할 (시계열 특성 고려)
```

#### **Stratified CV (층화 교차검증)**
```
정의: 각 Fold가 비슷한 분포를 가지도록 분할

사용 사례:
  - 클래스 불균형이 있을 때
  - 우리는 연속값 (회귀)이므로 덜 중요하지만,
    target 값의 범위별로 균등하게 분할할 수 있음
```

---

## 2. 머신러닝 모델 이해

### 2-1. Tree-Based Models (트리 기반 모델)

#### **Decision Tree (의사결정나무)**
```
작동 원리:

        order_inflow > 100?
        /                \
      YES                 NO
      /                    \
  congestion > 0.5?     delay = 5분
  /              \
YES              NO
 /                \
delay=15분    battery<50?
              /          \
            YES          NO
             /            \
        delay=8분    delay=3분

특징:
  ✓ 해석이 매우 쉬움
  ✓ 비선형 관계 자동 학습
  ✓ 피처 스케일링 불필요
  ✗ 극단값에 민감
  ✗ 과적합 쉬움 (깊이가 깊으면)

용도: 단독으로는 거의 안 씀 → 앙상블 기본 단위로 사용
```

#### **Random Forest (랜덤 포레스트)**
```
개념: 여러 Decision Tree를 만들어서 평균 내기

과정:
1. Bootstrap: 원본 데이터에서 복원추출로 여러 데이터셋 만들기
2. Train: 각 데이터셋으로 다른 Tree 학습
3. Predict: 모든 Tree의 예측을 평균내기

특징:
  ✓ 과적합 감소
  ✓ 병렬 처리 가능
  ✗ 해석 어려움
  ✗ 느림 (100+ 트리)

우리가 안 쓴 이유: Gradient Boosting이 더 강함
```

#### **Gradient Boosting (그래디언트 부스팅)**
```
개념: 여러 Tree를 순차적으로 만들되,
      이전 Tree의 오류를 다음 Tree가 보정하기

과정:
1단계: Tree 1 학습 (오류 E1)
2단계: Tree 2는 E1을 목표로 학습 (오류 E2)
3단계: Tree 3은 E2를 목표로 학습
...
최종: Tree1 + Tree2 + Tree3 + ... 의 예측값 더하기

수식:
pred = Tree1(X) + lr × Tree2(X) + lr × Tree3(X) + ...

특징:
  ✓ 매우 강력한 성능
  ✓ 많은 대회에서 우승
  ✗ 과적합 위험 (학습이 강해서)
  ✗ 하이퍼파라미터 많음

우리가 사용한 모델:
  - LightGBM: MS에서 만듦 (빠름, 효율적)
  - XGBoost: Chen이 만듦 (정확함)
  - CatBoost: Yandex에서 만듦 (범주형 변수 잘 처리)
```

### 2-2. LightGBM 깊이 있는 이해

#### **LightGBM vs XGBoost**
```
┌─────────────────┬──────────────┬──────────────┐
│ 특성            │ LightGBM     │ XGBoost      │
├─────────────────┼──────────────┼──────────────┤
│ 속도            │ 매우 빠름     │ 보통         │
│ 메모리          │ 적음         │ 많음         │
│ 정확도          │ 좋음         │ 매우 좋음    │
│ 대규모 데이터   │ ✓ 우수       │ △ 괜찮음     │
│ 범주형 변수     │ △ 수동 처리  │ △ 수동 처리  │
│ 학습 곡선       │ 빠름         │ 안정적       │
│ 과적합 위험     │ 높음         │ 낮음         │
└─────────────────┴──────────────┴──────────────┘

우리의 선택:
  - LightGBM 2개 (raw, log1p): 빠른 실험
  - XGB 1개 (raw): 정확성 확보
  - CatBoost 1개 (log1p): 다양성
```

#### **LightGBM 하이퍼파라미터 해석**

```python
params = {
    'objective': 'mae',          # 목적함수 (우리는 MAE)
    'num_leaves': 96,            # 각 Tree의 최대 잎 개수
                                  # 크면: 복잡 (과적합↑)
                                  # 작으면: 단순 (성능↓)
    
    'learning_rate': 0.03,       # 학습률 (보폭)
                                  # 크면: 빠르지만 불안정
                                  # 작으면: 느리지만 정확
                                  # 0.03 = 매우 보수적
    
    'n_estimators': 600,         # 트리 개수
                                  # 많을수록 성능↑, 시간↑
    
    'min_child_samples': 80,     # 리프 노드 최소 샘플 수
                                  # 크면: 과적합 방지
                                  # 작으면: 과적합 위험
    
    'subsample': 0.9,            # 각 Tree마다 사용할 샘플 비율
                                  # 0.9 = 90% 사용
                                  # 과적합 방지
    
    'colsample_bytree': 0.85,    # 각 Tree마다 사용할 피처 비율
                                  # 0.85 = 85% 사용
                                  # 다양성 증가
    
    'reg_lambda': 1.5,           # L2 정규화 (가중치 패널티)
                                  # 크면: 더 간단한 모델 (과적합 방지)
    
    'reg_alpha': 0.1,            # L1 정규화 (피처 선택)
                                  # 크면: 중요하지 않은 피처를 0으로
}
```

### 2-3. 앙상블 (Ensemble)의 이해

#### **왜 앙상블을 하나?**
```
핵심: "다양성이 강함을 만든다"

예시:
  전문가 1명이 의견: 95% 맞을 확률
  전문가 3명이 투표: 97%+ 맞을 확률 (if 독립적)

우리의 앙상블:
  - LGBM (raw): MAE 최적화 (극단값 균형)
  - LGBM (log1p): Huber 최적화 (극단값 약화)
  - XGB (raw): 다른 트리 구조
  - CatBoost (log1p): 다른 부스팅 방식

가중 평균:
  final_pred = 0.30×pred1 + 0.25×pred2 + 
               0.25×pred3 + 0.20×pred4

가중치 결정:
  - 초기: 수동 설정
  - CV 후: CV 점수의 역수로 자동 조정
    → 좋은 모델에 더 높은 가중치
```

#### **앙상블이 효과 있으려면**
```
필수 조건: 모델들이 다양해야 함

다양성 만드는 방법:
1. 다른 알고리즘 (LGBM vs XGB vs CatBoost)
2. 다른 하이퍼파라미터 (num_leaves 96 vs 128)
3. 다른 타깃 (raw vs log1p)
4. 다른 피처셋 (기본 vs 확장)
5. 다른 시드 (다른 초기 가중치)

우리의 전략:
  ✓ 3가지 알고리즘 (LGBM, XGB, CatBoost)
  ✓ 2가지 타깃 스케일 (raw vs log1p)
  ✓ 다른 하이퍼파라미터 (num_leaves 96 vs 128)
  → 충분한 다양성 확보
```

---

## 3. 코드 리뷰 & 분석

### 3-1. Feature Engineering 코드 분석

```python
# 1. 원본 피처와의 비율 계산
if 'pack_station_count' in df.columns and 'robot_total' in df.columns:
    df['pack_per_robot'] = df['pack_station_count'] / (df['robot_total'] + 1e-6)
    # 1e-6은 0으로 나누는 것을 방지 (안전장치)
    # 의미: 로봇 1개당 패킹스테이션 비율
    
    df['robot_per_pack'] = df['robot_total'] / (df['pack_station_count'] + 1e-6)
    # 의미: 스테이션 1개당 로봇 비율
```

**왜 이 피처가 필요한가?**
- robot_total = 100개, pack_station_count = 50개라면?
  - 원본 정보만으로: 별로 의미 없는 개별 숫자
  - 비율로: "로봇 2개가 패킹스테이션 1개를 공유" → 병목 가능성
  
```python
# 2. 상호작용 피처 (Interaction)
if 'congestion_score' in df.columns and 'low_battery_ratio' in df.columns:
    df['congestion_x_lowbat'] = df['congestion_score'] * df['low_battery_ratio']
    # 의미: 혼잡 + 배터리 부족이 동시에 발생할 때의 영향
    # 단순 합이 아닌 곱: 둘 다 높을 때만 문제
```

```python
# 3. 시계열 피처 - Lag (지연)
for col in seq_cols:
    grp = df.groupby('scenario_id')[col]
    df[f'{col}_lag1'] = grp.shift(1)  # 직전 시점 값
    # 의미: "지난 시점 값이 현재 지연 예측에 도움"
    # 예: 지난 15분에 주문이 많았으면 현재 지연 가능성 높음
```

**Lag의 직관:**
```
시간 흐름:
t=0: order_inflow=50  → t=1 지연 예측에 영향
t=1: order_inflow=60
t=2: order_inflow=80
...

모델이 배우는 것:
"order_inflow가 50에서 60으로 올라갔을 때의 패턴"
= 변화의 방향을 포착
```

```python
# 4. 시계열 피처 - Rolling (이동평균)
lag1 = grp.shift(1)
df[f'{col}_rollmean3_prev'] = lag1.transform(lambda x: x.rolling(3, min_periods=1).mean())
# 의미: 직전 3개 시점의 평균
# min_periods=1: 데이터 부족해도 계산 (시작 부분 처리)

df[f'{col}_dev_rollmean3_prev'] = df[col] - df[f'{col}_rollmean3_prev']
# 의미: 현재값 - 과거 평균 = 얼마나 다른가?
# 양수: 올라감, 음수: 내려감
```

**Rolling Mean의 효과:**
```
Raw:      [10, 20, 30, 40, 50]
Rolling3: [10, 15, 20, 30, 40]  (평활)
Deviation:[0, 5, 10, 10, 10]    (변화 강도)
```

```python
# 5. 임계값 피처
df['battery_below_44'] = np.clip(44.0 - df['battery_mean'], a_min=0, a_max=None)
# 의미: 44% 아래로 내려간 정도
# clip(a_min=0): 음수는 0으로 (44% 이상이면 상관없음)
# 효과: "배터리가 위험한 정도"를 직접 표현
```

**Threshold의 장점:**
```
선형: battery_mean만으로는
  - 50%와 20%의 심각도 차이를 못 포착

임계값:
  - 50% → battery_below_44 = 0 (안전)
  - 44% → battery_below_44 = 0 (경계)
  - 30% → battery_below_44 = 14 (위험!)
  - 20% → battery_below_44 = 24 (매우 위험!)
```

### 3-2. Sample Weight 코드 분석

```python
def create_sample_weight(y, time_idx=None):
    w = np.ones(len(y), dtype=np.float32)
    # 모든 샘플을 1x가중치로 시작
    
    # 타깃 기반 보너스
    q90 = np.quantile(y, 0.90)  # 90분위수 = 상위 10% 경계값
    q95 = np.quantile(y, 0.95)  # 95분위수 = 상위 5% 경계값
    q99 = np.quantile(y, 0.99)  # 99분위수 = 상위 1% 경계값
    
    w += 0.15 * (y >= q90).astype(np.float32)
    # 90분위 이상인 샘플에 +0.15 가중치
    # 최종: 1.15배
    
    w += 0.25 * (y >= q95).astype(np.float32)
    # 95분위 이상인 샘플에 +0.25 추가
    # 최종: 1.15 + 0.25 = 1.40배
    
    w += 0.50 * (y >= q99).astype(np.float32)
    # 99분위 이상인 샘플에 +0.50 추가
    # 최종: 1.40 + 0.50 = 1.90배 (극단값)
```

**왜 고지연 샘플에 가중치를 주는가?**
```
문제: 평균 지연 = 10분이면,
      모든 샘플을 평균 10분으로 예측해도 MAE = 0
      → 모델이 할 일이 없음
      
해결: 극단값(고지연) 샘플을 더 강하게 학습
      → 모델이 "어려운 케이스"를 꼭 맞춰야 함
      → 전체 성능 향상
      
가중치 예시:
┌──────────┬──────────┬────────────┐
│ 지연(분) │ 분위     │ 가중치     │
├──────────┼──────────┼────────────┤
│ 5        │ 50분위   │ 1.00 (기본)│
│ 12       │ 90분위   │ 1.15       │
│ 15       │ 95분위   │ 1.40       │
│ 20+      │ 99분위   │ 1.90 ★     │
└──────────┴──────────┴────────────┘

모델이 느끼는 손실:
  일반 샘플 오류 1분: 1.0 × 1 = 1.0
  극단값 오류 1분: 1.0 × 1.9 = 1.9
  → 극단값을 3배 더 신경씀
```

### 3-3. Cross-Validation 코드 분석

```python
def make_cv_folds(train_df, n_splits=5):
    """5개 구간으로 데이터 분할"""
    folds = []
    unique_scenarios = train_df['scenario_id'].unique()
    # scenario_id: 각 창고의 각 시뮬레이션 = 시계열 단위
    
    np.random.seed(SEED)
    np.random.shuffle(unique_scenarios)
    # 랜덤 순서로 섞기 (일관성 유지를 위해 seed 고정)
    
    for fold_id in range(n_splits):
        val_scenarios = set(unique_scenarios[fold_id::n_splits])
        # 5개 분할: 0::5, 1::5, 2::5, 3::5, 4::5
        # fold_id=0: scenarios [0, 5, 10, 15, ...]
        # fold_id=1: scenarios [1, 6, 11, 16, ...]
        
        val_mask = train_df['scenario_id'].isin(val_scenarios)
        train_idx = np.where(~val_mask)[0]  # 검증에 안 들어간 것 = 학습
        val_idx = np.where(val_mask)[0]     # 검증용
        
        folds.append((train_idx, val_idx))
    
    return folds
```

**Scenario 기반 분할의 중요성**
```
❌ 잘못된 방법 (Row-wise split):
   Scenario 1: [t=0, t=1, t=2, ...]
              ↓       ↓       ↓
   Train:     T1      T2      V
   
   문제: 같은 시나리오 내에서 데이터 누수!
         t=2의 값이 t=1 학습에 영향
         → 평가가 부풀려짐

✓ 올바른 방법 (Scenario-wise split):
   Scenario 1: [t=0, t=1, t=2, ...] → Train
   Scenario 2: [t=0, t=1, t=2, ...] → Val
   Scenario 3: [t=0, t=1, t=2, ...] → Train
   
   장점: 완전히 독립적인 시나리오로 평가
         실제 대회 상황 반영
```

### 3-4. 모델 학습 코드 분석

```python
# LightGBM 예시
if config['family'] == 'lgbm':
    model = LGBMRegressor(**config['params'])
    model.fit(
        X_tr, y_tr_t,                          # 데이터와 타깃
        sample_weight=sw,                      # 가중치 (고지연 샘플 강조)
        eval_set=[(X_val, y_val_t)],          # 검증 데이터
        eval_metric='l1',                      # 검증 지표 (MAE)
        callbacks=[]                           # 콜백 (early stopping 등)
    )
```

**각 파라미터의 의미:**
- `sample_weight`: 모델이 각 샘플을 얼마나 중요하게 볼지
  - 높은 가중치 샘플의 오류가 손실함수에 더 반영됨
  - → 모델이 그 샘플을 꼭 맞추려고 함

- `eval_set`: 학습 중 평가에 사용할 데이터
  - 각 부스팅 단계마다 검증 데이터로 평가
  - Early stopping 기준 제공

---

## 4. 고급 개념

### 4-1. 타깃 스케일링 (Target Transformation)

#### **Raw vs Log1p - 왜 다를까?**

```python
# 상황: 지연시간 분포
raw_data = [5, 10, 15, 20, 100]  # 100분 극단값!
log_data = [log1p(x) for x in raw_data]
# [1.79, 2.40, 2.77, 3.04, 4.62]

# MAE 계산 (예측: 모두 평균값)
raw_pred = [30] * 5  # 예측: 30분
log_pred = [log1p(30)] * 5  # 예측: 3.40

# Raw MAE = (|5-30| + |10-30| + |15-30| + |20-30| + |100-30|) / 5
#        = (25 + 20 + 15 + 10 + 70) / 5 = 28

# Log1p MAE = (|1.79-3.40| + |2.40-3.40| + ... ) / 5
#           = (1.61 + 1.0 + 0.63 + 0.36 + 1.22) / 5 = 0.96
```

**극단값에 대한 영향:**
```
Raw 공간:
  100분 오차 = |100 - 30| = 70 (매우 큼!)
  
Log 공간:
  log(100) = 4.62
  log(30) = 3.40
  오차 = |4.62 - 3.40| = 1.22 (상대적으로 작음!)
  
결과:
  - Raw: 극단값에 끌려감 → 평범한 값들 예측 못 함
  - Log: 극단값의 영향 약화 → 전체 패턴 학습
```

**우리의 선택:**
```python
# 학습은 Log1p로 (극단값 처리)
y_transformed = np.log1p(np.clip(y, a_min=0, a_max=None))
model.fit(X_train, y_transformed)

# 평가는 Raw로 (원래 단위)
predictions_log = model.predict(X_test)
predictions_raw = np.expm1(predictions_log)
mae = mean_absolute_error(y_test, predictions_raw)

# 최고: 극단값에 강하면서도 원래 척도로 평가
```

### 4-2. 하이퍼파라미터 튜닝의 원리

```python
# num_leaves를 조정할 때의 트레이드오프

num_leaves = 32   # 너무 작음
├─ Train MAE: 11.2 (못 배움)
├─ Val MAE: 11.1 (못 배우니까 과적합도 없음)
├─ 문제: 부분적합(underfitting)

num_leaves = 96   # 적절함
├─ Train MAE: 10.5 (잘 배움)
├─ Val MAE: 10.6 (약간만 과적합)
├─ 최선의 선택

num_leaves = 256  # 너무 큼
├─ Train MAE: 9.8 (너무 잘 배움)
├─ Val MAE: 11.2 (과적합!)
├─ 문제: 새 데이터 성능 떨어짐
```

**자동 튜닝 전략:**
```
1단계: 넓은 범위 시도
  num_leaves = [8, 16, 32, 64, 128, 256]
  
2단계: 최적 근처에서 세밀하게
  num_leaves = [56, 64, 72, 80, 88, 96]
  
3단계: CV 결과로 최종 선택
  → 선택된 값: 96
```

### 4-3. 자동 가중치 조정

```python
# CV 결과에 기반한 가중치 계산
cv_results = {
    'model_a': 10.50,
    'model_b': 10.80,
    'model_c': 10.60,
}

# 점수의 역수 = 좋은 모델이 높은 가중치
inverse = [1/10.50, 1/10.80, 1/10.60]
#        = [0.0952, 0.0926, 0.0943]

# 정규화 (합 = 1)
total = sum(inverse) = 0.2821
weights = [0.0952/0.2821, 0.0926/0.2821, 0.0943/0.2821]
#        = [0.337, 0.328, 0.334]

# 해석:
# model_a(10.50 = 가장 좋음) → 가중치 33.7% ★
# model_c(10.60 = 중간) → 가중치 33.4%
# model_b(10.80 = 약함) → 가중치 32.8%
```

**장점:**
```
이전: 수동으로 0.30, 0.25, 0.25, 0.20 설정
      → 대회마다 다시 조정 필요
      → 편향 가능성

지금: CV 결과로 자동 계산
      → 객관적
      → 데이터 기반
      → 재현 가능
```

---

## 5. 실전 최적화

### 5-1. 계산 효율성

```python
# 방법 1: 느림 (for 루프)
for col in cols:
    for i in range(len(df)):
        df[f'{col}_lag1'][i] = df[col][i-1]

# 방법 2: 빠름 (groupby + shift)
for col in cols:
    df[f'{col}_lag1'] = df.groupby('scenario_id')[col].shift(1)

# 성능 비교 (100만 행)
# 방법 1: 50초 ❌
# 방법 2: 0.5초 ✓
# 100배 빠름!
```

**최적화 원칙:**
- ✓ 벡터화 (Numpy, Pandas)
- ✓ 병렬화 (n_jobs=-1)
- ✗ 명시적 반복문

### 5-2. 메모리 효율성

```python
# 데이터 타입 지정
df['order_inflow'] = df['order_inflow'].astype(np.float32)
# float64 (8 bytes) → float32 (4 bytes) = 50% 절감

# 원본 유지 안 하기
df = df.drop('unused_col', axis=1)
# 메모리 즉시 회수

# 배치 처리 (대용량)
for batch in range(0, len(df), batch_size=10000):
    batch_data = df[batch:batch+batch_size]
    # 처리
    # 메모리 사용량 일정하게 유지
```

### 5-3. 검증 안정성

```python
# 항상 seed 고정
np.random.seed(42)
tf.random.set_seed(42)

# 이유:
# seed 없음 → 매번 다른 CV fold → 다른 결과
# → 비교 불가능

# CV 점수 기록
cv_results = {
    'model_1': [10.5, 10.6, 10.4, 10.7, 10.5],
    # 5 fold의 개별 점수
    'mean': 10.54,
    'std': 0.10,  # 표준편차 = 안정성 지표 (작을수록 좋음)
}
```

---

## 6. 함정과 해결책

### 6-1. 데이터 누수 (Data Leakage)

#### **함정: Test 정보가 Train에 들어감**

```python
# ❌ 위험한 코드
scaler = StandardScaler()
scaled_data = scaler.fit_transform(df)  # 전체 데이터 기준

train_X = scaled_data[:200000]
test_X = scaled_data[200000:]

문제: Test의 평균/표준편차가 Train 스케일에 영향!
```

```python
# ✓ 올바른 코드
scaler = StandardScaler()
scaler.fit(train_X)  # Train만으로 계산

train_X_scaled = scaler.transform(train_X)
test_X_scaled = scaler.transform(test_X)  # Test는 Train 기준 적용
```

**시계열 데이터의 누수:**
```python
# ❌ 위험
for i in range(len(df)):
    df['lag1'][i] = df['value'][i-1]
    # 같은 시나리오에서 누수 발생 가능

# ✓ 올바름
df['lag1'] = df.groupby('scenario_id')['value'].shift(1)
# 시나리오 경계에서 shift 중단
```

### 6-2. 과적합 탐지

```python
# 과적합의 신호:
cv_fold_scores = [10.3, 10.5, 11.2, 10.1, 10.8]
#                                 ↑
#                       이 폴드만 튀어올라감!

# 진단:
print(f"평균: {np.mean(cv_fold_scores):.2f}")  # 10.58
print(f"표준편차: {np.std(cv_fold_scores):.2f}")  # 0.45
print(f"변동계수: {0.45/10.58:.1%}")  # 4.2% (불안정)

# 해결:
- 피처 개수 줄이기
- Early stopping 에포크 수 줄이기
- 정규화 강도 증가
```

### 6-3. 클래스 불균형 (회귀에서)

```python
# 문제: 지연 분포가 한쪽으로 치우침
지연 0-10분: 70% (너무 많음)
지연 10-20분: 20%
지연 20+분: 10% (너무 적음)

# 영향:
- 모델이 "항상 5분 예측" → MAE 낮음
- 고지연 샘플 예측 형편

# 해결: 이미 구현함! (Sample Weight)
# 고지연 샘플에 높은 가중치
# → 모델이 어려운 샘플 꼭 맞춤
```

### 6-4. 하이퍼파라미터 함정

```python
# 함정 1: 너무 많은 파라미터 조정
for num_leaves in [32, 64, 96, 128]:
  for learning_rate in [0.01, 0.03, 0.05]:
    for reg_lambda in [0.5, 1.0, 1.5]:
      ... 27가지 조합 × 5 fold CV
      → 135번 학습 = 10시간!

# 해결: 일반적으로 좋은 기본값 사용
# 아니면 Bayesian Optimization

# 함정 2: Test 데이터로 검증
# ❌ "Test 성능이 좋으니까 좋은 모델"
#   (Test는 모르는 데이터여야 함!)

# ✓ 올바름: Train/Val/Test로 3분할
```

---

## 7. 실전 체크리스트

### 데이터 준비 단계
- [ ] 데이터 누수 체크
- [ ] 시계열 순서 유지
- [ ] 결측치 처리
- [ ] 이상치 탐지

### 피처 엔지니어링
- [ ] 기본 통계 피처 생성
- [ ] 도메인 지식 반영
- [ ] 상호작용 피처 추가
- [ ] 시계열 피처 생성
- [ ] 다중공선성 체크

### 모델 개발
- [ ] CV 설정 (시계열 고려)
- [ ] 베이스라인 모델
- [ ] 하이퍼파라미터 튜닝
- [ ] 앙상블 구성

### 평가 & 검증
- [ ] CV 안정성 체크 (std 낮음)
- [ ] 과적합 진단
- [ ] 특정 구간별 성능 분석
- [ ] 최종 검증

---

## 8. 추가 학습 자료

### 개념 정리
- **회귀 vs 분류**: 이 프로젝트는 회귀 (연속값 예측)
- **지도학습**: Label 있는 학습 (우리의 경우)
- **비지도학습**: Label 없는 학습 (클러스터링 등)

### 고급 주제 (추후 학습)
- 신경망 (Deep Learning)
- 강화학습
- 자연어 처리
- 컴퓨터 비전

### 추천 리소스
- Kaggle 커뮤니티
- 데이터캠프 (DataCamp)
- 코세라 (Coursera)
- 논문: XGBoost, LightGBM 원본 논문

---

**이 가이드를 통해 배운 개념들:**
1. ✓ 데이터 분석의 기본 용어
2. ✓ 트리 기반 모델의 작동 원리
3. ✓ 앙상블의 효과와 활용
4. ✓ 실제 코드의 각 부분 의미
5. ✓ 하이퍼파라미터 튜닝 전략
6. ✓ 함정 탐지 및 해결책

**다음 단계:**
1. 이 프로젝트의 submission.csv 생성 완료 후 대회 제출
2. 1-2주 후 결과 분석 및 개선점 도출
3. 다른 Kaggle 대회로 경험 확대
4. 더 깊은 이론 학습 (신경망, etc)

**성공을 위한 마인드셋:**
- 🎯 완벽함보다 **실행**이 먼저
- 📊 직관보다 **데이터**를 신뢰
- 🔄 한 번의 성공보다 **반복 개선**
- 🤝 혼자보다 **커뮤니티** 참여

---

*마지막 업데이트: 2026-04-20*  
*작성자: Claude AI*  
*대상 학생: 데이터 분석 입문자*
