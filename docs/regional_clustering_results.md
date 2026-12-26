# 대한민국 17개 시도 탐색적 지역 유형화 결과

## 1. 목적

2018~2025 장기 구조적 특성과 2025 동결 Ridge Final Test의 예측·이탈 특성을 서로 분리해 17개 시도의 탐색적 유사 지역군을 확인했다. 클러스터는 예측모델의 feature로 사용하지 않았고, Ridge FS1 모델·alpha·feature set·conformal quantile을 변경하지 않았다.

## 2. Structural clustering 정의

2018-01~2025-12의 17개 시도 × 96개월 패널을 지역별 1행으로 집계했다. 주분석은 표준화한 8개 변수에 Euclidean distance와 Ward linkage를 적용한 계층적 군집이다. 표본은 17개 지역뿐이므로 결과는 확정적인 자연군이 아니라 관찰된 변수 기준의 탐색적 유형이다.

## 3. Feature selection

최종 Structural 입력은 `mean_R03AK_per_1000`, `cv_R03AK_per_1000`, `R03AK_trend_slope`(연간 변화량), `R03AK_seasonal_amplitude`, `mean_J45_per_1000`, `mean_elderly_ratio`, `mean_clinics_per_10000`, `mean_pm25`의 8개다. R03AK 수준·변동·추세·계절성, J45 의료이용, 고령화, 의료자원, 환경을 최소 변수로 대표하도록 선택했다. J45는 주민 유병률이 아니라 요양기관 소재지 기준 의료이용 지표다.

## 4. 중복 변수 제거

의료기관 전체밀도–약국밀도 상관은 0.928, 의료기관 전체밀도–의원밀도는 0.909여서 해석이 직접적인 의원밀도만 입력에 사용했다. PM2.5–PM10 상관은 0.942여서 PM2.5만 대표 환경변수로 선택했다. 기온·습도는 각각 15개월 결측이 있었고 남북 온도구배가 군집을 지배할 가능성이 있어 제외했다. O3·NO2는 small-N에서 feature 수를 제한하기 위해 제외했다. RSESI·AMUG는 클러스터 입력이 아니라 사후 profile 변수로만 사용했다. 최종 8개 입력 간 최대 절대상관은 R03AK 평균–계절진폭 0.836으로 사전 기준 0.85 미만이었다.

## 5. Scaling

17개 지역 전체에서 각 입력을 평균 0, 표준편차 1의 z-score로 변환했다. 이 scaling은 descriptive clustering 전용이며 예측모델에 재사용하지 않았다.

## 6. k 선택

Structural k=2의 silhouette/CH/DB는 0.197/5.257/1.503, 최소 cluster 크기는 7이었다. k=3은 0.211/6.197/1.071로 silhouette가 약간 높았으나 singleton이 발생했고, k=4도 singleton이 발생했다. 따라서 분리 지표만 최대화하지 않고 cluster size와 해석 가능성을 고려해 k=2를 선택했다. silhouette가 낮으므로 명확한 구조적 군집이 확인됐다고 표현하지 않는다.

Monitoring은 k=2가 0.437/10.255/0.713, k=3이 0.461/12.596/0.755, k=4가 0.353/13.397/0.839였다. singleton이 없고 silhouette가 가장 높은 k=3을 선택했다.

## 7. Hierarchical result

Structural Cluster 1은 인천·울산·세종·경기·충북·충남·전남·경북·경남·제주의 10개 지역이며 `낮은 사용수준형`으로 명명했다. 전체 대비 R03AK 평균 z=-0.71, 계절진폭 -0.64, 의원밀도 -0.58, 추세 -0.38이었다.

Cluster 2는 서울·부산·대구·광주·대전·강원·전북의 7개 지역이며 `높은 사용수준형`이다. R03AK 평균 z=1.01, 계절진폭 0.91, 의원밀도 0.83, 추세 0.55였다. 이는 사용수준·계절성·의원밀도의 관찰된 조합이지 처방 적정성 평가가 아니다.

## 8. K-means comparison

같은 표준화 변수와 k를 사용한 KMeans와 Ward 결과의 ARI는 Structural 0.764, Monitoring 0.795였다. 두 결과 모두 알고리즘 간 일치가 비교적 높지만 완전하지 않다. small-N에서 특정 방법이 정답이라는 의미는 아니다.

## 9. Stability analysis

Structural leave-one-feature-out ARI 범위는 -0.036~1.000이었다. 계절진폭 또는 의원밀도 제외 시 -0.036, R03AK 평균 제외 시 -0.030, CV 제외 시 0.560이었다. 추세·J45 평균·고령화율·PM2.5 제외 시는 1.000이었다. 따라서 현재 Structural 구분은 R03AK 수준·계절성·의원밀도 조합에 민감하며 안정적인 핵심 군집으로 보기 어렵다.

## 10. Structural cluster profile

두 군집의 평균 R03AK/1,000명은 3.227 대 4.688, 연간 추세는 0.149 대 0.187, 계절진폭은 0.469 대 0.663, 의원밀도는 5.559 대 7.344였다. J45 평균, 고령화율, PM2.5 차이는 표준화 평균 기준 상대적으로 작았다. PCA PC1과 PC2 설명력은 33.3%와 29.0%, 합계 62.3%였다. PCA는 시각화에만 사용했다.

## 11. Monitoring clustering 정의

2025년 지역별 `RMSE`, `bias`, `exceedance_rate_90`, `signed_exceedance_balance`, `max_absolute_residual`, `persistent_exceedance_months`의 6개 입력을 표준화했다. 2025 결과는 모델 선택이나 tuning에 사용하지 않고 사후 유형화에만 사용했다.

## 12. Monitoring result

Cluster 1 `대체로 안정형`은 서울·부산·인천·광주·울산·경기·충북·충남·전북·전남·경남·제주 12개 지역이다. 평균 RMSE 0.228, 이탈률 0.188, 최대 절대잔차 0.422, 지속 이탈 0개월이었다.

Cluster 2 `지속 저방향 이탈형`은 세종과 경북 2개 지역이다. 평균 RMSE 0.286, 이탈률 0.333, signed balance -0.250, 지속 이탈 포함 월 평균 2.5개월이었다.

Cluster 3 `큰 오차·높은 이탈빈도형`은 대구·대전·강원 3개 지역이다. 평균 RMSE 0.375, 이탈률 0.444, 최대 절대잔차 0.746이었다. 지속 이탈은 없었다. Monitoring PCA PC1/PC2 설명력은 53.3%/30.1%, 합계 83.4%였다.

## 13. Structural vs Monitoring 비교

두 군집의 ARI는 0.118로 낮았다. Structural Cluster 1의 10개 지역은 Monitoring 1에 8개, Monitoring 2에 2개가 속했다. Structural Cluster 2의 7개 지역은 Monitoring 1에 4개, Monitoring 3에 3개가 속했다. 장기적으로 비슷한 지역이 2025에 반드시 비슷한 모델 오차를 보인 것은 아니다. 이는 두 분석이 서로 다른 정보를 제공한다는 결과다.

Structural 군집에는 수도권과 비수도권, 남부와 중부 지역이 섞여 있다. 예를 들어 서울은 Cluster 2지만 인천·경기는 Cluster 1이고, 부산은 Cluster 2지만 울산·경남은 Cluster 1이다. 단순한 수도권/비수도권 또는 남/북 분할과 같지 않다.

## 14. 대전 사례

대전은 Structural `높은 사용수준형`, Monitoring `큰 오차·높은 이탈빈도형`이다. 장기 R03AK 수준·추세와 의원밀도가 상대적으로 높은 구조군에 속하고, 2025 RMSE 0.404, 이탈률 0.500, 최대 절대잔차 0.797로 Monitoring 오차가 컸다. 이는 높은 사용수준이 큰 오차를 유발했다는 인과관계를 의미하지 않는다.

## 15. 세종 사례

세종은 Structural `낮은 사용수준형`, Monitoring `지속 저방향 이탈형`이다. 장기 평균 R03AK가 가장 낮고 CV와 추세가 높은 독특한 profile이지만 k=2에서는 낮은 사용수준군에 포함됐다. 2025에는 3개월 연속 low 이탈이 Monitoring 유형을 결정했다.

## 16. 경북 사례

경북은 Structural `낮은 사용수준형`, Monitoring `지속 저방향 이탈형`이다. Structural 평균 사용수준·계절진폭·의원밀도가 낮은 편이며, 2025에는 2개월 연속 low 이탈과 가장 음수인 지역 평균 bias(-0.180)가 나타났다.

## 17. 충북 사례

충북은 Structural `낮은 사용수준형`, Monitoring `대체로 안정형`이다. 2025 RMSE 0.183으로 17개 지역 중 가장 낮았고, 이탈률은 0.167, 지속 이탈은 0개월이었다.

## 18. RSESI/AMUG 보조 profile

Structural 군집의 평균 RSESI는 0.604 대 0.589로 차이가 작았다. 평균 AMUG는 -0.305 대 0.138이었지만 이 차이를 원인으로 해석할 수 없다. Monitoring 군집의 평균 RSESI는 0.644/0.650/0.691로 비슷했다. AMUG는 큰 오차군에서 -0.290으로 다른 두 군(-1.294/-1.347)보다 덜 음수였으나 표본이 3개뿐이다. RSESI와 AMUG는 군집 생성보다 사후 맥락 설명에 제한적으로 도움이 됐다.

## 19. 연구적 의미

Monitoring 유형은 단발성 큰 오차와 지속 low 이탈을 분리해 기존 case study를 체계적으로 요약한다. Structural 유형은 사용수준·계절성·의원밀도의 결합 차이를 보여주지만 분리도와 안정성이 약하다. 따라서 클러스터링은 핵심 인과 결과가 아니라 지역별 결과 설명을 보조하는 탐색 분석으로 사용하는 것이 적절하다.

## 20. small-N 한계

지역 수가 17개뿐이라 silhouette, PCA, ARI가 표본 변동에 민감하다. Structural k=3·4의 singleton과 leave-one-feature-out 불안정성은 이를 직접 보여준다. 클러스터명은 관찰된 평균 profile의 요약이며 위험군·과다처방군·의료서비스 질 등급이 아니다. J45는 요양기관 소재지 기준이며 공간 인접성이나 GIS 거리는 입력하지 않았다.

## 21. 다음 단계

최종 연구 결과 통합 단계로 진행 가능하다. 본 분석에서는 Monitoring k=3을 보조 결과로 제시하고, Structural k=2는 낮은 안정성을 함께 공개해야 한다. 지도 경계자료가 확보되면 cluster label을 지도에 연결할 수 있지만, 지리적 군집을 사후 확증하는 방식으로 사용해서는 안 된다.
