# Public PB 10.2 Code Insights

작성일: 2026-04-20  
대상 코드: `dalykit/code/refer/pb_10.2_code.ipynb`  
목적: 퍼블릭 10.2점 코드에서 실제 점수에 영향을 줬을 가능성이 큰 요소를 정리하고, 현재 우리 방향성과 겹치는 부분 / 빠져 있는 부분 / 바로 흡수할 수 있는 액션을 남긴다.

---

## 1. 한 줄 요약

이 코드는 `단일 강한 모델`이 아니라  
**넓은 시계열 피처 + layout 일반화 검증 + raw/log 혼합 앙상블 + 어려운 샘플 업웨이팅**
조합으로 점수를 만든 구조다.

즉, 점수의 핵심은

1. 시계열 파생을 넓게 깔고
2. layout 기준 일반화 성능을 별도 검증하며
3. raw와 log 타깃 모델을 같이 섞고
4. late/high-delay 샘플을 더 보게 만든 것

으로 해석된다.

---

## 2. 점수에 직접 기여했을 가능성이 큰 요소

### 2-1. raw/log 혼합 앙상블

이 코드는 모델 하나만 쓰지 않는다.

- `LGBM raw (MAE)`
- `LGBM log (Huber)`
- `XGB raw (absolute error)`
- `CatBoost log (MAE)`

를 같이 돌린 뒤 가중 평균한다.

해석:
- 우리는 현재 `log1p` 쪽이 더 강하다고 보고 있으나, 이 코드는 `raw 모델도 버리지 않는다`.
- 즉, 극단값/일반 패턴을 서로 다른 타깃 공간에서 잡게 한 뒤 블렌딩하는 구조다.

### 2-2. layout 기반 일반화 검증

이 코드의 CV는 단순 GroupKFold가 아니다.

- `seen_layout`
  - train/test에 공통으로 있는 layout에서 scenario를 나눠 검증
- `unseen_layout`
  - layout 자체를 fold로 나눠 검증
- 최종 평가는 `0.6 * seen + 0.4 * unseen`

해석:
- 우리는 `stress holdout`으로 일반화 축을 만들었고,
- 이 코드는 `layout 일반화`를 별도 축으로 본다.
- 대회 test에서 layout 분포 차이가 크다면 이 구조는 점수에 직접 영향을 줬을 가능성이 높다.

### 2-3. 어려운 샘플 업웨이팅

이 코드는 sample weight를 "이상치 억제"가 아니라 "어려운 샘플 강조"에 쓴다.

- `q90_bonus`
- `q95_bonus`
- `q99_bonus`
- `late_time_alpha`

즉,

- 타깃이 큰 샘플
- 뒤쪽 time index 샘플

에 더 큰 weight를 준다.

해석:
- 우리는 `v3`에서 clipping/downweight 위주로 봤는데, 이 코드는 반대로 **고지연 / late를 더 학습시키는 방향**이다.
- 특히 late가 중요 과제라는 점에서 이 부분은 단순한 테크닉이 아니라 전략 자체가 다르다.

### 2-4. 시계열 피처를 매우 넓게 생성

`sequence_cols` 22개 변수에 대해 일괄적으로:

- `lag1`
- `lag2`
- `diff1`
- `rollmean3_prev`
- `rollmax3_prev`
- `dev_rollmean3_prev`

를 만든다.

추가로 `baseline_expanding_cols`에는:

- `expmean_prev`
- `delta_expmean_prev`

까지 붙인다.

해석:
- 우리는 `v9`에서 핵심 5개 변수에만 `lag1/diff1`를 붙였다.
- 이 코드는 훨씬 넓게 `직전 상태`, `직전 기준 rolling`, `누적 평균 대비 deviation`까지 넣는다.
- 점수에 가장 크게 기여한 부분 중 하나일 가능성이 높다.

### 2-5. 도메인형 ratio / interaction / threshold 피처

이 코드는 단순 원본 + lag에서 끝나지 않는다.

대표 예시:

- `charge_pressure`
- `inflow_per_pack_station`
- `charge_pressure_x_congestion`
- `inflow_pack_x_charge_pressure`
- `congestion_x_lowbat`
- `dock_pack_pressure`
- `battery_mean_below_44`
- `charge_pressure_above_1_36`

해석:
- 우리가 이미 잡은 `capacity mix`, `congestion`, `charge pressure` 축과 방향은 유사하다.
- 다만 이 코드는 **threshold형 비선형 피처**를 더 적극적으로 쓴다.

### 2-6. CV 기반 자동 가중치 / iteration 조정

이 코드는 CV 결과를 그냥 보고 끝내지 않는다.

- 모델별 hybrid score 역수로 `auto_weights`를 다시 계산
- CV fold best iteration 평균으로 final `n_estimators/iterations`를 재조정

해석:
- 과적합을 줄이고, 앙상블 가중치도 데이터 기반으로 다시 맞춘다.
- 이 부분도 점수에 누적 기여했을 가능성이 있다.

---

## 3. 우리 방향성과 겹치는 부분

### 3-1. `log1p`가 유효하다는 판단

겹친다.

- 우리는 `v8b_log`에서 `log1p 학습 + raw 평가`가 실제로 유효하다는 것을 확인했다.
- 이 코드도 `log 모델`을 핵심 앙상블 구성원으로 둔다.

차이:
- 우리는 현재 log 쪽이 더 강하다고 보고 있지만,
- 이 코드는 `raw + log 혼합`으로 간다.

### 3-2. 구조 용량 + 혼잡 + 충전 압력 축

겹친다.

- 우리: `order_per_station_ext`, `station_congestion_mix`, `charge_pressure`, `pack_util_per_station`
- 퍼블릭 코드: `inflow_per_pack_station`, `charge_pressure_x_congestion`, `dock_pack_pressure`

즉 둘 다

- 처리 용량 대비 부하
- 충전 압력
- 혼잡 상호작용

을 핵심으로 본다.

### 3-3. 시계열 피처가 중요하다는 판단

겹친다.

- 우리는 `v9`에서 `lag1` 유효를 확인했다.
- 퍼블릭 코드는 애초에 이 시계열 파생을 훨씬 넓게 쓰고 있다.

즉 방향은 맞았고, 차이는 **폭과 체계**다.

### 3-4. 일반화용 별도 검증축 필요

겹친다.

- 우리는 `stress holdout`
- 퍼블릭 코드는 `seen/unseen layout hybrid CV`

둘 다 단순 CV만으로는 부족하다고 본 것이다.

---

## 4. 우리가 아직 약하거나 거의 안 본 부분

### 4-1. layout 일반화 검증

우리는 `adversarial stress`는 강하지만 `layout seen/unseen` 축은 약하다.

의미:
- 만약 test가 특정 layout 구조에 민감하면, 현재 stress만으로는 그 차이를 다 못 볼 수 있다.

### 4-2. raw/log 혼합 앙상블

우리는 현재 `log1p` 축이 주력이고, raw는 거의 버린 상태다.

퍼블릭 코드는:

- raw 모델 2개
- log 모델 2개

를 같이 쓴다.

의미:
- 지금 우리도 `v8b_log`, `v9`, raw 계열을 섞는 쪽을 다시 볼 가치가 있다.

### 4-3. 어려운 샘플 업웨이팅

우리는 sample weight를 성공적으로 정착시키지 못했다.

퍼블릭 코드는:

- high target
- late time index

에 대해 가중치를 더 준다.

의미:
- 우리가 이전에 시도한 `이상치 억제`와 방향이 정반대다.
- late 문제를 풀려면 이쪽이 더 맞을 수 있다.

### 4-4. 시계열 피처 폭

우리는 현재:

- 핵심 5개 변수
- `lag1`, `diff1`

수준이다.

퍼블릭 코드는:

- 20개 이상 sequence 변수
- `lag1`, `lag2`, `diff1`
- `rollmean3_prev`, `rollmax3_prev`, `dev_rollmean3_prev`
- `expmean_prev`, `delta_expmean_prev`

까지 간다.

의미:
- 우리는 방향은 맞지만 아직 좁게 본 상태다.

### 4-5. threshold형 비선형 피처

우리는 threshold 피처를 거의 본 적이 없다.

퍼블릭 코드는:

- `battery_mean_below_44`
- `charge_pressure_above_1_36`

같이 "임계값 넘는 순간 문제"를 직접 표현하는 피처를 넣는다.

의미:
- tree가 자동 분기하더라도, 이런 피처는 특정 구간을 더 쉽게 잡게 해줄 수 있다.

---

## 5. 우리 코드와 비교한 결론

### 5-1. 우리가 더 강한 부분

- `stress holdout` 기반 일반화 판단
- late 문제를 별도 구조로 진단한 이력
- `capacity mix`와 `log1p` 유효성 검증
- `lag1 유효 / diff1 선별 유지` 같은 해석 정교함

### 5-2. 퍼블릭 코드가 더 강한 부분

- 시계열 파생 폭
- raw/log 혼합 앙상블
- layout 기반 일반화 CV
- 어려운 샘플 업웨이팅
- threshold형 비선형 피처

### 5-3. 종합 판단

퍼블릭 10.2 코드는  
우리가 전혀 다른 길을 간 것이 아니라, **우리가 이미 맞게 잡은 방향을 더 넓고 시스템적으로 구현한 버전**에 가깝다.

즉:

- 방향성은 크게 틀리지 않았다.
- 다만 구현 폭과 앙상블 구조, 일반화 검증 축이 더 강했다.

---

## 6. 바로 흡수할 가치가 큰 액션

우선순위 기준으로 정리하면 아래 5개가 가장 실용적이다.

### 6-1. `v8b_log + raw 계열` 혼합 앙상블 검토

지금까지 우리는 log 쪽이 강하다고 보고 있지만, 퍼블릭 코드는 raw/log를 함께 쓴다.

후보:

- `v8b_log`
- `v9`
- raw 단일모델 또는 raw objective 모델

### 6-2. `layout seen/unseen` 검증축 추가

현재 `stress`와 별도로,

- test와 shared layout에서의 seen split
- layout 단위 unseen split

을 추가하면 CV-LB 정렬을 더 잘 볼 수 있다.

### 6-3. 시계열 피처를 좁게 한 단계 더 확장

바로 전 변수 일괄 확장은 위험하므로,

- `robot_available_ratio`
- `패킹스테이션_가동률`
- `active_charge_pressure`
- `혼잡도_점수`
- `주문유입수_15분`

정도에만 먼저

- `lag2`
- `rollmean3_prev`
- `dev_rollmean3_prev`
- `expmean_prev`

를 붙여보는 것이 현실적이다.

### 6-4. threshold형 피처 소량 실험

예시:

- `battery_mean_below_threshold`
- `charge_pressure_above_threshold`
- `pack_util_above_threshold`

핵심:
- threshold는 도메인 상 합리적인 값부터 좁게 시도

### 6-5. late/high-delay 업웨이팅 재해석

우리는 downweight 관점에서 실패를 봤다.  
퍼블릭 코드는 업웨이팅 관점이다.

즉 다음에 sample weight를 다시 볼 때는:

- late 시점
- high target

을 더 보게 하는 방식으로 실험하는 편이 맞다.

---

## 7. 현재 우리에게 맞는 해석

이 퍼블릭 코드가 주는 가장 큰 메시지는 아래다.

1. `log1p`, `capacity mix`, `lag1` 방향은 우리가 맞게 보고 있다.
2. 점수 차이는 방향 자체보다 **앙상블 구조와 시계열 파생 폭, 일반화 검증 방식**에서 벌어졌을 가능성이 크다.
3. 따라서 다음 단계는 완전히 새 방향을 찾는 것이 아니라,
   **현재 방향 위에 raw/log 혼합, layout CV, 확장된 시계열 피처, threshold형 피처를 얹는 것**이 더 맞다.

---

## 8. 우리 버전 기준 액션 아이템 5개

아래 5개는 현재 우리 코드베이스에 바로 연결할 수 있는 우선순위 액션이다.

### Action 1. `v8b_log + v9 + raw 모델` 혼합 블렌딩

목적:
- raw/log 타깃 공간 다양성을 확보

권장 구성:
- `XGBoost_v8b_log`
- `XGBoost_v9` 또는 `LGBM_v9`
- raw 타깃 단일모델 1개

핵심 판단 기준:
- `stress overall`
- 실제 LB

### Action 2. `layout seen/unseen` 검증축 추가

목적:
- 현재 `stress`만으로는 잡지 못하는 layout 일반화 리스크 확인

최소 구현:
- `seen_layout` split
- `unseen_layout` split
- `0.6 * seen + 0.4 * unseen` 하이브리드 점수 기록

핵심 판단 기준:
- `stress overall`과의 정렬 여부
- LB와의 정렬 여부

### Action 3. `v9` 시계열 피처를 한 단계만 확장

목적:
- `lag1` 유효성을 확인했으니, 너무 넓지 않게 다음 단계까지 확장

우선 대상:
- `robot_available_ratio`
- `패킹스테이션_가동률`
- `active_charge_pressure`
- `혼잡도_점수`
- `주문유입수_15분`

후보 피처:
- `lag2`
- `rollmean3_prev`
- `dev_rollmean3_prev`
- `expmean_prev`

원칙:
- 전 변수 일괄 생성 금지
- 핵심 변수군만 소형 실험

### Action 4. threshold형 비선형 피처 실험

목적:
- tree가 자동 분기하기 전, 문제 구간을 직접 표현

후보:
- `battery_mean_below_threshold`
- `charge_pressure_above_threshold`
- `pack_utilization_above_threshold`
- `station_shortage_severe_flag`

원칙:
- 도메인 상 자연스러운 임계값부터 1~2개만 소량 테스트

### Action 5. late/high-delay 업웨이팅 재실험

목적:
- 기존 `downweight` 실패를 뒤집어, 중요한 샘플을 더 보게 함

최소 실험:
- `q90/q95/q99` target bonus
- `late_time_alpha`

원칙:
- clipping과 같이 쓰지 말고 별도 축으로 실험
- `stress overall`과 `late 관련 지표`를 같이 기록

---

## 9. 실행 우선순위 제안

실제로는 아래 순서가 가장 현실적이다.

1. `v8b_log + v9 + raw` 블렌딩
2. `layout seen/unseen` 검증축 추가
3. `v9` 시계열 피처 소형 확장
4. threshold형 피처 추가
5. 업웨이팅 재실험

이 순서가 맞는 이유:

- 1, 2는 기존 자산을 최대한 활용하면서 빠르게 점수/판단축을 얻을 수 있다.
- 3, 4, 5는 새 피처/학습 전략이라 실험 비용이 더 크다.
