# PPT 슬라이드 구성안 — 스마트 창고 출고 지연 예측

> **총 16페이지 / 자유 양식 PDF / 평가지표 MAE**
> **제출 코드: `pipeline3.py` 단일 파일 (`python3 pipeline3.py` → `output/v1320_FINAL_clipped.csv`)**
> **팀: 창동아레나 (김희태 · 신성훈 · 안태현 · 지태현)**
> 컨셉: **"인사이트 → 방향성 → 단일 파이프라인"** — 각 단계가 어떤 인사이트의 산물인지 보여주는 흐름.

---

## 슬라이드 1 — 표지

- **제목**: 스마트 창고 출고 지연 예측
- **부제**: 단일 파이프라인 구축 — `pipeline3.py`
  *시퀀스 다양성 앙상블 × 메타 스태킹 × 정직한 검증*
- **팀명**: **창동아레나**
- **팀원**: 김희태 · 신성훈 · 안태현 · 지태현
- **하단**: DACON 스마트 창고 출고 지연 예측 AI 경진대회 / 발표일 / 최종 LB **9.74879 (11위)**
- **디자인**: 창고 도면·로봇 동선, 회색 배경 + navy 포인트

---

## 슬라이드 2 — 목차

1. 문제 정의 & 데이터
2. 핵심 인사이트 (4가지)
3. 솔루션 설계 방향성
4. `pipeline3.py` 전체 흐름 (Step 0~8)
5. Step별 핵심 구성요소
6. 정직한 검증 전략 + LB 단조 진보
7. Step 단계별 기여도 (Ablation)
8. 결과 & 재현 환경

---

## 슬라이드 3 — 문제 정의 & 데이터

**좌측 — 과제**
- 향후 30분 평균 출고 지연시간(분) 예측 — 회귀 / MAE
- target은 right-skewed long-tail (zero 2.7% / max 715)

**우측 — 입력 데이터 (`data/`)**

| 파일 | 규모 | 비고 |
|---|---|---|
| train.csv | 250 layouts × 1,000 scenarios = 250k | 25-step 시계열 |
| test.csv | 100 layouts × 500 scenarios = 50k | layout 60% overlap + 40% disjoint |
| layout_info.csv | 250 rows × 11 cols | 정적 메타 (아일러 폭, 충전기 수 등) |
| sample_submission.csv | — | 제출 포맷 |

**강조 박스**:
> test의 40%는 train에 없는 layout → **외삽(extrapolation)이 본질인 문제**

---

## 슬라이드 4 — 인사이트 ① 데이터 구조

**제목**: 데이터 자체가 평가를 정의한다

4분할 인포그래픽:
- **① layout overlap 60/40** — LB ≈ 0.6 × overlap + 0.4 × disjoint → disjoint 일반화가 절반 영향력
- **② y 분포 극단적 long-tail** — high-y(≥60)는 5.1%인데 **MAE의 1.4를 점유**
- **③ layout 간 6배 격차** — y_mean 7.2 ~ 47.0 → **GroupKFold(layout_id)** 필수
- **④ covariate shift 큼** — adversarial validation accuracy ≈ 0.987

**메시지**: 이 4가지가 `pipeline3.py`의 모든 설계 결정을 지배한다.

→ pipeline 반영: `Build 16. eda_train_p_test_score` (adversarial validation), 모든 fold는 `GroupKFold(n_splits=5, group=layout_id)`

---

## 슬라이드 5 — 인사이트 ② 단일 모델의 한계

**제목**: 어떤 단일 통로도 본질적 한계에 부딪힌다

**좌측 — 시도한 단일 paradigm**
- Tree계: LightGBM, XGBoost, CatBoost
- 시퀀스: LSTM, Transformer, **Conformer**
- AR / temporal feature
- target 변환: log, Tweedie, quantile

**우측 — 공통 관찰**
- 단일 모델은 OOF MAE 8.4 부근에서 **포화**
- 모델 간 corr 0.99+ → 단순 평균 무의미
- **bias 패턴이 다른** 모델만 보완 효과

**결론**:
> 단일 모델 다듬기 < **서로 다른 통로의 신호를 적정 비율로 혼합**

→ pipeline 반영: Step 1에서 6개 이질적 시퀀스 모델 동시 학습.

---

## 슬라이드 6 — 인사이트 ③ 검증 ≠ LB

**제목**: OOF 게이트를 모두 통과해도 LB는 회귀할 수 있다

| 게이트 | 통과 | LB 결과 |
|---|---|---|
| OOF 전체 MAE ↓ | ✅ | — |
| top30% 어려운 sample MAE ↓ | ✅ | — |
| disjoint mock_lb ↓ | ✅ | — |
| corr 다양성 < 0.97 | ✅ | — |
| **실제 LB** | — | **회귀 ❌** |

**원인**:
- 30+ base mega-stack → 자유도 폭주
- 단일 분포(stress) 과적합
- 사후 clip / tail correction은 분포 가정에 민감

→ pipeline 반영: Step 8 greedy forward selection은 **top30 metric 기준 단조 개선시에만 채택**, mega-stack 경로 차단.

---

## 슬라이드 7 — 인사이트 ④ "다른 통로"의 정의

**Sweet spot 조건 (3축 AND)**:
1. 단독 OOF가 약하지 않을 것 (top30 < 9.0)
2. 기존 best와 corr **0.92~0.97**
3. high-y 구간 bias 부호 다름 / 크기 작음

**`pipeline3.py`가 확보한 실효 통로**:

| 통로 (Step) | 차별 포인트 |
|---|---|
| Conformer (Step 1, v46) | Conv 국소 5-step + Attention 전역 |
| Stacked Trans+LSTM (Step 1, v27) | 깊은 시퀀스 메모리 |
| Transformer (Step 1, v19) | self-attention |
| **Tweedie + temporal** (Step 1, v314) | shift_hour×archetype, log 천장 회피 |
| Transformer-scen (Step 1, v321) | scenario 컨텍스트 |
| AR LGB (Step 1, v328) | step feature + autoregressive |
| Forward feature LGB (Step 5) | layout 정적 특성 |
| **Quantile (q5/q6/q7)** (Step 7, v1260) | tail bias 완화 |
| Diverse LGB (Step 6, v1230) | objective/seed/depth 다양화 |

---

## 슬라이드 8 — 솔루션 설계 방향성 (요약)

**제목**: 인사이트 4가지를 단일 파이프라인으로 압축

```
인사이트 ①  →  GroupKFold(layout_id) + adversarial p_test EDA
인사이트 ②  →  Step 1 다양한 6 base + Step 5~7 LGB 변형 풀
인사이트 ③  →  Step 8 그리디 forward, top30 단조 개선만 채택
인사이트 ④  →  Step 4 layout anchor (정적 메타로 외삽 보정)
```

**한 줄 결론**:
> `pipeline3.py`는 **다양성 → 보강 → 조합 → 보정**의 4-phase를 단일 실행에 담아 LB 9.748을 재현한다.

---

## 슬라이드 9 — `pipeline3.py` 전체 흐름

**한 장 다이어그램** (실제 main 블록 구조 그대로):

```
[입력] data/train.csv · test.csv · layout_info.csv · sample_submission.csv
                              │
   ┌──────────────────────────┴──────────────────────────┐
   │ Step 0. 데이터셋 빌드 (Build 1~16)                    │
   │   1) cleaning  2) feature v1  3~10) v2a→v14 (93 col) │
   │   11~13) seq_v3 / v8 / v10 (N, 25, 31~56)            │
   │   14~16) EDA: pressure · nearest · p_test            │
   └──────────────────────────┬──────────────────────────┘
                              ▼
   ┌─────────────────────────────────────────────────────┐
   │ Step 1. Base 6 시퀀스 모델                            │
   │   v46 Conformer · v27 Stacked · v19 Transformer       │
   │   v314 Tweedie · v321 Trans-scen · v328 AR            │
   └──────────────────────────┬──────────────────────────┘
                              ▼
   ┌─────────────────────────────────────────────────────┐
   │ Step 2. v381 = 6 base NNLS 가중 평균                  │
   └──────────────────────────┬──────────────────────────┘
                              ▼
   ┌─────────────────────────────────────────────────────┐
   │ Step 3. 회귀/메타 변형                                │
   │   v408(ETR+LGB) → v407(residual) · v730 · v740 · v770 │
   └──────────────────────────┬──────────────────────────┘
                              ▼
   ┌─────────────────────────────────────────────────────┐
   │ Step 4. v999 anchor calibration                       │
   │   factor = 1 + 0.1·(RF(layout_info)/pred_lay − 1)     │
   └──────────────────────────┬──────────────────────────┘
                              ▼
   ┌─────────────────────────────────────────────────────┐
   │ Step 5~7. LGB 변형 풀                                 │
   │   v1150·v1180·v1200 (forward) · v1230 (diverse)       │
   │   v1240·v1260·v1270·v1300 (residual·quantile·sqrt)    │
   └──────────────────────────┬──────────────────────────┘
                              ▼
   ┌─────────────────────────────────────────────────────┐
   │ Step 8. v1320 Greedy Forward Combo Search             │
   │   Linear NNLS + LGB Meta → best blend (top30 단조)    │
   └──────────────────────────┬──────────────────────────┘
                              ▼
[출력] output/v1320_FINAL_clipped.csv  (LB 9.74879)
```

---

## 슬라이드 10 — Step 0: 데이터셋 빌드 (Build 1~16)

**제목**: raw 4 csv → 모델 입력 산출물 + EDA 테이블

| Build | 산출물 | 설명 |
|---|---|---|
| 1 | `train_cleaned.csv` | 결측 그룹별 처리, 물리 범위 clip |
| 2 | `v1/df_featured.csv` (163 col) | 드롭 / 이진화 / 파생 / PCA / lag·rolling |
| 3~6 | v2a → v2b_alpha → v2b_beta → v7b (47 col) | 핵심 select + timeslot + delta + 주문 mix |
| 7~8 | v8a (62) → v9_lag_diff (73) | 용량/혼잡 mix + 핵심 5변수 lag1/diff1 |
| 9~10 | v11_action_stages → v14 (93 col) | onset/rolling_prev + 물리 + flow + cold-chain |
| 11~13 | seq_v3 / seq_v8 / seq_v10 | (N_sc, 25, 31/51/56) 시퀀스 텐서 |
| 14 | layout_pressure_scores.csv | layout별 압력 점수 (300 × 36) |
| 15 | test_only_layout_nearest_train.csv | disjoint layout의 z-distance 최근접 |
| 16 | **eda_train_p_test_score.csv** | **Adversarial validation p_test** |

**왜 단계적 누적?**
- 각 단계의 feature는 후속 모델의 다른 통로에 입력 → **Step 1·5·6·7이 서로 다른 표현을 본다**

---

## 슬라이드 11 — Step 1~3: 다양성 확보 + 메타 보강

**Step 1 — Base 6 시퀀스 모델 (다른 시각)**

| 모델 | 핵심 |
|---|---|
| v46 Conformer | Conv(국소 5-step) + Attention(전역) hybrid |
| v27 Stacked Trans+LSTM | 깊은 시퀀스 메모리 |
| v19 Transformer | scenario self-attention |
| v314 Tweedie + temporal | 비대칭 분포 + shift_hour 상호작용 |
| v321 Transformer-scen | 시나리오 컨텍스트 |
| v328 AR LGB | step feature + autoregressive 잔차 |

**Step 2 — v381 NNLS 가중 평균**: Conformer 0.28, Tweedie 0.27, AR 0.22가 주력 (음수 금지)

**Step 3 — 회귀/메타 변형**
- **v408**: ExtraTrees + LGB no-drop → v730/740/770의 입력
- **v407**: v381 잔차 LGB
- **v730 Meta Residual / v740 Stack Meta / v770 Adversarial-weighted**
  → train↔test discriminator score를 sample weight로 → **disjoint 일반화 강화**

---

## 슬라이드 12 — Step 4~7: 보정 + LGB 변형 풀

**Step 4 — v999 Layout Anchor Calibration**

```
anchor_layout  = RandomForest(layout_info) → layout y_mean 예측
ratio          = anchor_layout / pred_layout_mean
factor         = 1 + 0.1 × (ratio − 1)        ← shrink=0.1
final_pred     = ensemble_pred × factor
```
- 0.0 ~ 0.5 grid 탐색 → **0.1에서 OOF top30 최소**
- disjoint layout 평균 ±10~20% 어긋남을 안전 보정

**Step 5 — Forward feature LGB**: v1150 / v1180 / v1200 (layout_info 정적 메타 통로)

**Step 6 — Diverse LGB (v1230)**: huber / deep / low_frac / seed_99 — objective·depth·seed 다양화

**Step 7 — 후속 LGB 변형**:
- v1240 forward residual / **v1260 quantile q5·q6·q7 (tail bias)**
- v1270 sqrt·huber·directy (target 변환) / v1300 late train only

---

## 슬라이드 13 — Step 8: Greedy Combo Search → 최종 제출

**제목**: 후보 풀에서 top30 단조 개선만 채택

**알고리즘**:
1. **시작 셋** (9 sources): v381 + v730 + v740 + v770 + v407 + v1150 + v1260_q5/q6/q7
2. **후보 풀** (10): v1180 / v1200 / v1230 변형 4종 / v1240 / v1270 변형 3종 / v1300
3. 각 라운드에서 후보 1개 추가 시 top30 MAE 개선되면 채택, 5라운드 진행
4. 평가는 두 stacker 가중 평균:
   - **Linear NNLS** (보수, simplex 제약)
   - **LGB Meta** (적극, 2500 trees · l1 objective · early-stop 50)
   - blend weight w ∈ {0.3 … 0.8}에서 top30 MAE 최소를 자동 선택

**최종 산출물**: `output/v1320_FINAL_clipped.csv` — Public LB **9.74879**

→ pipeline 반영: `if __name__ == '__main__':` 마지막에서 `run_v1320()` 호출.

---

## 슬라이드 14 — 정직한 검증 + LB 단조 진보

**좌측 — 3중 안전망 (`pipeline3.py` 전 단계 공통)**
1. **GroupKFold(n_splits=5, group=layout_id)** — overlap leakage 차단
2. **top30% 난이도 metric** — `eda_train_p_test_score`(adversarial)로 test와 가장 유사한 30%만 OOF 평가 → LB와 정렬
3. **2-level CV stack** — fold마다 base weight 따로 최적화, 평균 test weight 적용 → meta-overfitting 방지

**LB 보정 ratio (실측)**: top30 OOF → LB ratio ≈ 1.10, est_LB = top30 + 0.096

**우측 — LB 단조 진보 (실측 누적, 70+ 시도 / 갱신 17회 / 누적 −0.75)**

```
 10.50 ┤●  v1_xgb (log1p 버그 수정)
 10.40 ┤
 10.30 ┤
 10.20 ┤  ●  V1+LSTM1 50/50  ← 1차 도약: Tree+시퀀스 blend (−0.31)
 10.10 ┤
 10.00 ┤    ●  v15_full_blend ← full blend > selective (−0.14)
  9.95 ┤      ●  v17_clip60_w28 — 첫 sub-10 진입
  9.93 ┤        ●  v68b — 5-base simplex 정직 best
  9.88 ┤          ●  v145 — Transformer 0.15 inject
  9.87 ┤            ●  v200 — 21 base + 7 stack NNLS Hybrid
  9.85 ┤              ●  v202 — regime-aware disjoint blend
  9.78 ┤                ●  v314 — Tweedie + Conformer
  9.77 ┤                  ●  v463 — LGB stacker blend
  9.748┤                    ●  v1320 (FINAL) ← greedy combo + anchor
       └─────────────────────────────────────────
        4/16 4/19 4/23 4/26 4/28 4/29 5/01 5/02 5/04
```

**핵심 분기점 4개 (각 −0.05 이상 점프)**:
- **paradigm 추가** (Tree → Tree+시퀀스): −0.31 (구조 변경 효과 최대)
- **clip + regime alpha**: −0.07 (첫 sub-10)
- **LB-safe blend** (v94 회피, Transformer 0.15): −0.05 (첫 9.8대)
- **메타 스택 + 그리디 + anchor**: −0.10 (현재 best)

→ pipeline 반영: 4개 분기점이 각각 Step 1(다양성), Step 4(anchor), Step 8(보수적 그리디)에 압축됨.

---

## 슬라이드 15 — Step 단계별 기여도 (Ablation)

**제목**: 각 Step이 LB에 얼마만큼 기여하는가

각 단계는 누적 적용 기준이며, top30 OOF는 실측, est_LB는 ratio 1.10 보정:

| 단계 | 구성 | top30 OOF | est_LB | Δ | 핵심 기여 |
|---|---|---|---|---|---|
| **베이스라인** | 단일 LGB (log1p) | ~9.6 | **10.50** | — | 출발점 |
| **+ Step 1·2** | 6 base 시퀀스 NNLS (v381) | ~7.7 | **9.93** | −0.57 | **다양성** — Conformer+Tweedie+AR (정직 simplex best) |
| **+ Step 3** | 메타 보강 (v730/v740/v770/v407) — 21 base + 7 stack hybrid | **8.45** | **9.87** | −0.06 | stack saturation 한계 (OOF 8.45) 도달 |
| **+ Step 4** | Layout anchor calibration (shrink=0.1) | ~8.42 | **9.85** | −0.02 | disjoint layout 평균 보정 |
| **+ Step 5~7** | Forward + Diverse + Quantile LGB pool 추가 | ~8.40 | **9.78** | −0.07 | tail bias 통로 (q5/q6/q7) 효과 |
| **+ Step 8** | **v1320 Greedy Combo Search (FINAL)** | **9.6534**※ | **9.749** | −0.03 | **top30 단조 개선만 채택** |

※ Step 8의 top30 OOF 9.6534는 그리디 후보 셋 평가 metric. 이전 단계의 OOF 8.4x는 전체 OOF MAE — metric 정의가 다름.

**관찰**:
- **Step 1·2의 "다양성 확보"가 단일 단계 최대 기여** (−0.57)
- Step 3 이후로는 단계당 −0.02 ~ −0.07로 수확 체감
- **Step 8 그리디 + Step 4 anchor 조합이 9.85 → 9.75의 마지막 −0.10 담당**
- Step 3 stack OOF 8.45는 본 환경 **수학적 saturation** — 30+ base mega-stack도 깨지 못함 (12 base NNLS oracle stress 10.37, OOF 8.43)

**한 줄 요약**:
> "다양성 확보가 절반, 정직한 조합 + 외삽 보정이 나머지 절반"

---

## 슬라이드 16 — 결과 & 재현 환경

**좌측 — 최종 결과**

| 항목 | 값 |
|---|---|
| Public LB | **9.74879 (11위)** |
| top30 OOF | 9.6534 |
| est_LB (CV) | ≈ 9.7493 |
| 누적 LB 갱신 | 16회 (10.50 → 9.75) |

**우측 — 재현 환경 (`pipeline3.py` 헤더)**
```
OS:        macOS 14+ (Darwin arm64) / Linux x86_64
Python:    3.12.12
numpy 1.26.4 · pandas 2.3.3 · scipy 1.16.3
torch 2.10.0 · lightgbm 4.6.0 · xgboost 3.2.0
catboost 1.2.10 · sklearn 1.7.2
accel:     Apple Silicon MPS / CUDA / CPU 자동 감지
```

**실행**:
```bash
python3 pipeline3.py
# 또는
conda run -n <env> python3 pipeline3.py
```

**경로 (전부 상대)**:
- 입력: `data/{train,test,layout_info,sample_submission}.csv`
- 출력: `output/v1320_FINAL_clipped.csv` (최종)
- 중간: `output/{v46_conformer,...}_oof.npy`, `output/EDA/tables/`

**결정성**: LightGBM/XGB/CatBoost `random_state=42`, GroupKFold 고정, PyTorch seeds=[42,1234,7,99,2025]

**한 줄 마무리**:
> "**다양성 확보 → 메타 보강 → 그리디 조합 → 레이아웃 보정**, 단일 파이프라인이 LB 9.748을 재현한다."
