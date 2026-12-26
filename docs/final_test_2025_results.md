# 2025 Final Out-of-Time Test 결과

## 1. Frozen model

- Model: Ridge
- Feature set: FS1
- Alpha: 1.0
- 학습: Development 2018-02~2023-12 target rows만 사용
- 2024 Calibration은 모델 재학습에 사용하지 않음
- 2025 결과를 이용한 모델·feature·parameter 재선택 없음

## 2. Final test protocol

- 기간: 2025-01~2025-12
- 관측치: 204행, 17개 시도, 12개월
- 중복 및 target 결측: 0
- 예측 구조: 완료된 t월 정보로 t+1월 사용량 예측

## 3. Baseline and SARIMA comparison

| Model              |     RMSE |      MAE |       R² |   Persistence 대비 개선(%) |
|:-------------------|---------:|---------:|---------:|---------------------------:|
| Ridge FS1 selected | 0.268109 | 0.214782 | 0.912786 |                  23.413468 |
| SeasonalNaive      | 0.295588 | 0.225467 | 0.893992 |                  15.563910 |
| SARIMA fixed       | 0.302649 | 0.245394 | 0.888867 |                  13.546885 |
| MovingAverage3     | 0.303409 | 0.239350 | 0.888308 |                  13.329894 |
| Persistence        | 0.350073 | 0.285918 | 0.851310 |                   0.000000 |

고정 SARIMA는 Development에 적합한 뒤 2024~2025를 순차 1-step 예측했다. 매월 관측값은 상태 갱신에만 추가했으며 order와 parameter는 재적합하지 않았다.

## 4. Ridge FS1 performance

- RMSE: 0.268109
- MAE: 0.214782
- R²: 0.912786
- Bias(actual-prediction): -0.076907
- Persistence 대비 RMSE 개선: 23.413%

## 5. Generalization

| phase            | period                         |   n |     RMSE | selection_use   |
|:-----------------|:-------------------------------|----:|---------:|:----------------|
| Development CV   | 2021-2023 expanding validation | 612 | 0.177998 | True            |
| 2024 Calibration | 2024-01~2024-12                | 204 | 0.195264 | False           |
| 2025 Final Test  | 2025-01~2025-12                | 204 | 0.268109 | False           |

기간이 앞으로 이동하면서 나타난 성능 차이는 시간적 분포 변화 가능성을 보여주지만 원인을 단정하지 않는다.

## 6. Conformal coverage

| 구간 | q | empirical coverage | coverage error | 평균 폭 | interval score | 구간 밖 |
|---|---:|---:|---:|---:|---:|---:|
| 90% | 0.318053 | 0.750000 | 0.150000 | 0.636107 | 1.236049 | 51 |
| 95% | 0.364796 | 0.833333 | 0.116667 | 0.729591 | 1.543414 | 34 |

Coverage는 음수 하한을 자르지 않은 raw interval로 계산했다. 지역별 coverage는 n=12의 기술적 참고값이며 pooled conformal 보장으로 해석하지 않는다.

## 7. Exceedance candidates

- 90% high: 14
- 90% low: 37
- 95% high: 10
- 95% low: 24
- 연속적인 같은 방향 90% exceedance 행: 5
- 가장 큰 후보: 대전광역시 2025-02 (high, score90=1.505)

이 결과는 예상범위를 벗어난 높은/낮은 의약품 사용패턴 후보이다. 과다처방, 부적정 처방 또는 위험지역을 뜻하지 않는다.

Level 3은 사전에 고정한 규칙에 따라 95% 구간 밖이면서 같은 방향 90% exceedance가 2개월 이상 연속되거나 exceedance_score_95가 1 이상인 경우다.

## 8. 지역별 및 월별 오차

- 지역별 최고 RMSE: 대전광역시 (0.403895)
- 지역별 최저 RMSE: 충청북도 (0.183214)
- 월별 최고 RMSE: 2025-10 (0.461863)
- 월별 최저 RMSE: 2025-01 (0.094792)

지역별 값은 각 12개 관측치에 근거하므로 강하게 일반화하지 않는다.

## 9. RSESI confirmatory result

- Development improvement: 1.410%
- 2025 improvement: 1.804%
- 방향: Development 신호와 같은 방향
- 최종 위치: 핵심 예측변수 후보

## 10. AMUG confirmatory result

- Development improvement: -0.100%
- 2025 improvement: 4.894%
- 방향: Development 신호와 반대 방향
- 최종 위치: 보조 연구지표

두 confirmatory 비교는 Development에서 선택된 ElasticNet parameter를 feature set별로 고정한 뒤 한 번만 수행했다. 2025 결과로 최종 모델을 변경하지 않았다.

## 11. 연구 차별성 재평가

판정: **보통**

전국 17개 시도의 시간순 OOT 평가, fold-level 신규지수 재적합, 고정 conformal calibration, 지역·월별 exceedance 기술 분석을 하나의 재현 가능한 절차로 연결했다. 신규지수의 효과는 실제 confirmatory 결과에 따라 제한적으로 해석한다.

## 12. 주요 한계

- 지역별 성능과 coverage는 지역당 12개월뿐이다.
- HIRA 의료이용은 주민 유병률 또는 처방 적정성을 직접 나타내지 않는다.
- Exceedance와 환경·인구·의료이용 변수의 동시 관찰은 인과관계를 의미하지 않는다.
- 2025는 단일 OOT 기간이므로 다른 연도에서도 동일한 결과가 유지된다고 단정하지 않는다.

## 13. 2026 미래검증 계획

2026 전체 데이터 확보 후 현재 모델과 전처리, q90/q95를 수정하지 않고 추가 OOT validation을 먼저 수행한다. 평가 완료 후에만 2018~2026 자료로 production model을 재학습한다.
