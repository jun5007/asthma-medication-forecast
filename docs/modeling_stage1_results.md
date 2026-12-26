# 모델링 1단계 결과

## 1. 목적

완료된 t월 자료로 다음 달 지역별 `R03AK_usage_per_1000`을 예측한다. Development에서만 모델과 하이퍼파라미터를 선택하고 2024는 conformal calibration에만 사용했다. 2025 Test 성능은 계산하지 않았다.

## 2. 데이터 split

- Development: target_month 2018-02~2023-12, 1,207행
- Calibration: target_month 2024-01~2024-12, 204행
- Test: target_month 2025-01~2025-12, 204행. 존재와 행 수만 확인
- no_target: 17행

## 3. fold-level leakage prevention

Fold1~3마다 region/month/trend Ridge와 residual median/MAD를 해당 fold의 train에서 새로 적합했다. 검증 연도의 통계는 RSESI·AMUG 생성, 결측 대치, scaling에 사용하지 않았다. 의료자원은 lag1q만 사용했다.

## 4. Baselines

| model          |   RMSE |    MAE |     R2 |
|:---------------|-------:|-------:|-------:|
| Persistence    | 0.27   | 0.2076 | 0.9073 |
| SeasonalNaive  | 0.266  | 0.2214 | 0.9084 |
| MovingAverage3 | 0.2447 | 0.2047 | 0.924  |

Persistence는 t월 실제값을 t+1 예측으로 사용한다. Seasonal Naive는 target month의 전년도 동월이며 feature row 기준 shift(11)로 검증했다. Moving Average는 현재 t월까지 최근 3개월 trailing mean이다.

## 5. SARIMA

사전 정의한 3개 configuration을 지역별 독립 시계열로 비교했다. validation은 매월 1-step 예측 후 관측값을 상태에 추가하되 재적합하지 않는 순차 방식이다.

- Best: `SARIMA(1, 1, 1)x(1, 1, 0, 12)`
- Mean RMSE: 0.212402
- Persistence 대비 개선율: 21.330%
- 실패: 0

## 6. Linear models

Ridge는 alpha 5개, ElasticNet은 alpha/l1_ratio 4개 후보만 Development CV에서 비교했다. 각 fold train에서 median imputation, missing indicator, scaling과 one-hot encoding을 적합했다.

## 7. Boosted trees

CatBoost는 region/month categorical을 native 처리하고 결측을 native 처리했다. XGBoost와 LightGBM은 region/month one-hot encoding을 fold train에서 적합하고 numeric NaN은 native 처리했다. 각 모델은 2개 사전 정의 후보만 비교했다.

## 8. Feature Set 비교

| feature_set   | model      |   mean_RMSE |   std_RMSE |   mean_MAE |   mean_R2 |
|:--------------|:-----------|------------:|-----------:|-----------:|----------:|
| FS0           | ElasticNet |      0.178  |     0.0166 |     0.1424 |    0.9593 |
| FS1           | Ridge      |      0.178  |     0.0103 |     0.1436 |    0.9596 |
| FS2-RAW       | ElasticNet |      0.1868 |     0.0092 |     0.1495 |    0.9556 |
| FS2-RSESI     | ElasticNet |      0.1842 |     0.006  |     0.1466 |    0.957  |
| FS3           | ElasticNet |      0.1846 |     0.0061 |     0.1476 |    0.9567 |
| FS4-AMUG      | Ridge      |      0.1846 |     0.0069 |     0.1487 |    0.9567 |

단계별 best RMSE 변화:

| from      | to        |   before_RMSE |   after_RMSE |   improvement_pct |
|:----------|:----------|--------------:|-------------:|------------------:|
| FS0       | FS1       |        0.178  |       0.178  |           -0.0107 |
| FS1       | FS2-RAW   |        0.178  |       0.1868 |           -4.9406 |
| FS2-RAW   | FS2-RSESI |        0.1868 |       0.1842 |            1.4097 |
| FS2-RSESI | FS3       |        0.1842 |       0.1846 |           -0.2579 |
| FS3       | FS4-AMUG  |        0.1846 |       0.1846 |            0.0377 |

## 9. RSESI ablation

| model      |   baseline_RMSE |   novel_RMSE |   delta_RMSE |   improvement_pct |   folds_improved |   total_folds |
|:-----------|----------------:|-------------:|-------------:|------------------:|-----------------:|--------------:|
| ElasticNet |          0.1868 |       0.1842 |      -0.0026 |            1.4097 |                2 |             3 |
| Ridge      |          0.1882 |       0.1853 |      -0.0029 |            1.5268 |                2 |             3 |
| LightGBM   |          0.2104 |       0.2072 |      -0.0032 |            1.5329 |                2 |             3 |
| XGBoost    |          0.2172 |       0.2187 |       0.0015 |           -0.6929 |                1 |             3 |
| CatBoost   |          0.2284 |       0.2283 |      -0.0001 |            0.0375 |                1 |             3 |

판정: **혼합**. 개선 모델 4/5, 모든 fold 개선 모델 0개, 모델 간 중앙 개선율 1.410%.

## 10. AMUG ablation

| model      |   baseline_RMSE |   novel_RMSE |   delta_RMSE |   improvement_pct |   folds_improved |   total_folds |
|:-----------|----------------:|-------------:|-------------:|------------------:|-----------------:|--------------:|
| ElasticNet |          0.1846 |       0.1848 |       0.0002 |           -0.1004 |                2 |             3 |
| Ridge      |          0.1859 |       0.1846 |      -0.0013 |            0.7189 |                1 |             3 |
| LightGBM   |          0.2092 |       0.2058 |      -0.0035 |            1.6536 |                3 |             3 |
| XGBoost    |          0.217  |       0.2183 |       0.0013 |           -0.5882 |                1 |             3 |
| CatBoost   |          0.2268 |       0.23   |       0.0033 |           -1.4336 |                0 |             3 |

판정: **혼합**. 개선 모델 2/5, 모든 fold 개선 모델 1개, 모델 간 중앙 개선율 -0.100%.

## 11. Best Development model

- Model: `Ridge`
- Feature set: `FS1`
- CV mean RMSE: 0.177998
- CV mean MAE: 0.143574
- CV mean R²: 0.959569
- Persistence 대비 개선: 34.073%
- 선정 규칙: Development mean RMSE; candidates within 0.5% of best prefer lower complexity

Development RMSE 최저 후보와 0.5% 이내라면 더 단순한 모델을 우선했다. 2024/2025 결과는 선정에 사용하지 않았다.

상위 Development ML 결과:

| model      | feature_set   |   mean_RMSE |   std_RMSE |   mean_MAE |   mean_R2 |   RMSE_improvement_pct_vs_persistence |
|:-----------|:--------------|------------:|-----------:|-----------:|----------:|--------------------------------------:|
| ElasticNet | FS0           |      0.178  |     0.0166 |     0.1424 |    0.9593 |                               34.0802 |
| Ridge      | FS1           |      0.178  |     0.0103 |     0.1436 |    0.9596 |                               34.0731 |
| Ridge      | FS0           |      0.1783 |     0.0169 |     0.1423 |    0.9591 |                               33.9664 |
| ElasticNet | FS1           |      0.1784 |     0.0108 |     0.144  |    0.9594 |                               33.9363 |
| ElasticNet | FS2-RSESI     |      0.1842 |     0.006  |     0.1466 |    0.957  |                               31.7912 |
| Ridge      | FS4-AMUG      |      0.1846 |     0.0069 |     0.1487 |    0.9567 |                               31.6411 |
| ElasticNet | FS3           |      0.1846 |     0.0061 |     0.1476 |    0.9567 |                               31.6153 |
| ElasticNet | FS4-AMUG      |      0.1848 |     0.0062 |     0.148  |    0.9566 |                               31.5467 |
| Ridge      | FS2-RSESI     |      0.1853 |     0.0064 |     0.1474 |    0.9564 |                               31.3607 |
| Ridge      | FS3           |      0.1859 |     0.0065 |     0.1486 |    0.9562 |                               31.1461 |

## 12. 2024 Calibration

- n: 204
- 참고 RMSE: 0.195264
- 참고 MAE: 0.160094
- absolute residual 평균/중앙값: 0.160094 / 0.147633

이 성능은 모델 재선택에 사용하지 않았다.

## 13. Conformal 준비

- 90% finite-sample quantile: 0.318053 (rank 185/204)
- 95% sensitivity quantile: 0.364796 (rank 195/204)

## 14. 질문별 결과

1. Persistence는 RMSE 0.269993로 강한 benchmark였다.
2. Seasonal Naive 결과는 baseline 표에 제시했다.
3. Best SARIMA의 persistence 대비 개선율은 21.330%였다.
4. Disease 추가효용은 FS0→FS1 변화율 -0.011%였다.
5. Raw environment 추가효용은 FS1→FS2-RAW 변화율 -4.941%였다.
6. RSESI 추가효용 판정은 혼합이다.
7. 의료·인구자원 추가효용은 FS2-RSESI→FS3 변화율 -0.258%였다.
8. AMUG 추가효용 판정은 혼합이다.
9. 안정성은 mean RMSE와 fold 표준편차를 함께 사용해 판단했다.

## 15. 연구 차별성 현재 평가

RSESI/AMUG의 실제 ablation 결과를 과장하지 않는다. 신규 변수의 가치 평가는 여러 모델과 fold의 방향·크기·일관성을 함께 사용했다.

## 16. 한계

지역-월 1,632행의 집계 관찰자료이며 J45와 의약품은 개인 수준 연결자료가 아니다. SARIMA는 제한된 후보만 비교했다. Calibration은 pooled 204건이며 지역별 conformal에는 작다. 2025는 아직 평가하지 않았다.

## 17. Test 보호

| check                               | status   | details       |
|:------------------------------------|:---------|:--------------|
| test_rows_exist                     | PASS     | 2025 rows=204 |
| test_predictions_written            | PASS     | NO            |
| test_metrics_calculated             | PASS     | NO            |
| test_used_for_model_selection       | PASS     | NO            |
| calibration_output_max_target_month | PASS     | 2024-12       |

## 18. 다음 단계

선정된 모델과 2024 quantile을 고정한 뒤 2025 Final Test에서 point forecast와 90%/95% interval을 한 번만 평가한다. 이후 예상범위를 벗어난 지역-월 패턴을 기술적으로 탐지한다.
