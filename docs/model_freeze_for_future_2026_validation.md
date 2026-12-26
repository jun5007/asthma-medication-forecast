# 2026 미래검증용 모델 동결 기록

## Frozen model

- Model: Ridge
- Feature set: FS1
- Parameters: alpha=1.0
- Features: R03AK_current, R03AK_lag1, R03AK_lag2, R03AK_lag3, R03AK_lag12, R03AK_roll3_mean, R03AK_roll6_mean, R03AK_roll12_mean, month, time_index, region_id, J45_current, J45_lag1, J45_lag2, J45_lag3, J45_lag12
- Development: target_month 2018-02~2023-12
- Calibration: target_month 2024-01~2024-12
- Final Test: target_month 2025-01~2025-12

## Preprocessing

- Development train-only numeric median imputation with missing indicators
- Development train-only standard scaling
- Region/month one-hot encoding with unknown-category handling
- Model and preprocessing pipeline fit on Development only
- 2024 Calibration excluded from model refitting

## Frozen conformal values

- q90: 0.318053264796270
- q95: 0.364795608040802
- Calibration n: 204
- 2025 결과를 이용한 quantile 변경 없음

## 2025 Final Test

- RMSE: 0.268108904999333
- MAE: 0.214782406908259
- R²: 0.912785910864847
- Bias: -0.076906596703314
- 90% empirical coverage: 0.750000000000000
- 95% empirical coverage: 0.833333333333333

## SHA256

- modeling_base: `485512ea7fc82c57b74ac9260eaa7ef4bbd31a6e59ba2d29d24d11cfa1a3e2fe`
- selected_model: `ce5741d5e79baa185a50a7705c93ab20823c61fb3743192cfc4210d12bd1c130`
- conformal_calibration: `d79590d97ced28dcd8cf28aa9de5837a5639986ffceafe9f007acb1bc607349f`
- feature_sets: `5e5ad4a03cb8367c6559605aade7926099f187865d3f87dca21bc7d0494d6805`
- final_predictions: `b39d21d3ff371374e9491f3cc5a5112ba65f7a3a23650b70b97fe56ce0b3846a`
- run_final_test_script: `5303a3ac5de8d60ade5008766c7d2919fc30a447a2e83c8d799a85b7950e6602`
- evaluate_conformal_script: `198edbd9db32a68560047c85593526285dccc85367fe9636534e03c86209b2f0`
- anomaly_analysis_script: `002b2399b63429afca443a81673eda2f0b6ce450e9da73afae15521ab6dc00fe`

## 2026 validation protocol

2026년 전체 데이터 확보 후 기존 모델을 수정하지 않은 상태에서 추가 Out-of-Time Validation을 수행한다.

1. Frozen model로 2026 validation 수행
2. point forecast, conformal coverage, 지역·월별 오차 평가
3. 평가 완료 후 2018~2026 자료로 production model 재학습

2026 데이터를 확인한 뒤 검증 전에 모델, feature, preprocessing 또는 conformal quantile을 변경하지 않는다.
