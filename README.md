# DACON 스마트창고 공모전

창동아레나 × DACON에서 주최한 **스마트창고 물류 최적화 AI 대회** 참가 코드와 보고서 모음.

- **목표**: `avg_delay_minutes_next_30m` 예측 (MAE 최소화)
- **데이터**: train 10,000 시나리오 × 25 타임스텝 = 250,000행 / test 2,000 × 25 = 50,000행
- **평가**: MAE (낮을수록 좋음)
- **최고 LB**: **10.1873** (5차 제출)

---

## 폴더 구조

```
스마트창고공모전DACON/
├── DACON_스크린샷/          # 대회 페이지 / 리더보드 스크린샷
├── DACON발표자료/           # 발표용 HTML/PPT 자료
│   ├── Smart Warehouse Deck.html
│   ├── Smart_Warehouse_Deck.pdf
│   ├── PPT_OUTLINE.md
│   └── PPT_CSS_GRID_GUIDE.md
├── _제출_핵심/
│   └── 코드공유/            # 최종 제출 코드 (LSTM, tree, 보고서)
│       ├── train_v3_tree.py
│       ├── train_v4_tree.py
│       ├── train_v4_log_tree.py
│       ├── train_v5_tree.py
│       ├── train_lstm_pseudo_v3.py
│       ├── train_lstm_pseudo_v4.py
│       └── 최종_결과보고서.md
└── _정리/
    ├── 학습스크립트/        # train_*.py (LSTM/Transformer/Stacking)
    ├── 분석스크립트/        # analyze_*, ensemble_optimizer, eval_*
    ├── 보고서_문서/         # 결과보고서, 학습가이드, 인사이트 공유
    └── 제출CSV/             # 주요 앙상블/제출 CSV
```

> 원본 데이터(`train.csv`, `test.csv`), 캐시, 로그, 실험 산출물(`submission_output_*`)은
> 용량 문제로 레포에서 제외했습니다. DACON 페이지에서 직접 받아 사용하세요.

---

## 핵심 모델 요약

### Tree 계열
| 모델 | CV MAE | 핵심 |
|---|---|---|
| V1 tree (LGB+XGB+CAT) | 8.89 | log1p 학습, 기본 피처 |
| **V3 tree** | **8.7840** | raw MAE, 물리피처(charger_util 등) |
| **V4 log tree** | **8.7421** | log1p + 물리피처 |

### LSTM 계열
| 모델 | CV MAE | 핵심 |
|---|---|---|
| BiLSTM v1 | 8.92 | 기본 BiLSTM |
| Pseudo-label LSTM v3 | 9.25 | extreme_weighted_mae |

### 최종 앙상블 (LB 10.1873)
- log-tree × 0.8 + raw-tree × 0.2 + BiLSTM
- 5차 제출, 4차에서 발견한 버그 수정 후 안정화

---

## 보고서

- [최종 결과보고서 (LB 10.1873)](_정리/보고서_문서/10.1873_최종_결과보고서.md)
- [중간 보고서 (2026-04-22)](_정리/보고서_문서/MIDTERM_REPORT_20260422.md)
- [Public PB 10.2 인사이트](_정리/보고서_문서/public_pb_10_2_code_insights.md)
- [버전별 의사결정 여정](_정리/보고서_문서/version_reasoning_journey.md)
- [실험 트래커](_정리/보고서_문서/EXPERIMENT_TRACKER.md)
- [학습 가이드](_정리/보고서_문서/COMPREHENSIVE_LEARNING_GUIDE.md)

---

## 발표자료

[Smart Warehouse Deck.html](DACON발표자료/Smart%20Warehouse%20Deck.html) — 단일 파일 HTML 발표
([PDF](DACON발표자료/Smart_Warehouse_Deck.pdf))

---

## 라이선스

개인 학습 / 공모전 출품물. 상업적 사용 금지.
