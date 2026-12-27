# 재현성 가이드


## 재현 범위

- 대상: 2018-01~2025-12, 17개 시도 × 96개월의 전국 패널 구축부터 Ridge FS1 모델, 2024 calibration, 2025 OOT 평가와 후속 설명·모니터링 산출물까지.
- API 호출은 아래 일괄 재현 순서에 포함하지 않는다. 이용승인된 원자료가 로컬 `data/`에 준비되어 있어야 한다.
- 원자료와 처리 데이터, 모델 산출물은 공개 Git 기본범위에 포함하지 않는다.
- 아래 환경 버전은 2026-11-08 현재 로컬 Anaconda 환경에서 직접 확인한 값이다. 모든 과거 산출물이 동일한 패키지 버전에서 최초 생성됐다는 뜻은 아니다.

## 현재 확인 환경

| 항목 | 확인값 | 상태 |
| --- | --- | --- |
| 운영체제 | Microsoft Windows NT 10.0.26300.0 | 직접 확인 |
| 시스템 아키텍처 | AMD64 | 직접 확인 |
| Python | CPython 3.13.5 | 직접 확인 |
| 실행환경 | 로컬 Anaconda Python | 직접 확인 |
| CPU 상세 모델·코어 | 미확인 | 권한 제한으로 조회 실패 |
| GPU 상세 모델 | 미확인 | 권한 제한으로 조회 실패 |

## 현재 확인 라이브러리

| 패키지 | 버전 |
| --- | ---: |
| pandas | 2.2.3 |
| NumPy | 2.1.3 |
| scikit-learn | 1.6.1 |
| statsmodels | 0.14.4 |
| CatBoost | 1.2.8 |
| XGBoost | 3.2.0 |
| LightGBM | 4.6.0 |
| Matplotlib | 3.10.0 |
| seaborn | 0.13.2 |
| SciPy | 1.15.3 |
| joblib | 1.4.2 |
| python-dotenv | 1.1.0 |
| requests | 2.32.3 |
| openpyxl | 3.1.5 |
| lxml | 5.3.0 |

루트 `requirements.txt`는 위 버전을 옮긴 것이며, 새 환경에서 설치를 검증한 잠금파일은 아니다. 패키지 설치나 갱신 없이 현재 환경을 조사했으며, 전체 의존성 고정은 별도 검증 단계가 필요하다.

## 고정 모델·분할·난수 조건

- Development: 2018-01~2023-12.
- Calibration: 2024-01~2024-12.
- Final OOT Test: 2025-01~2025-12.
- 최종 모델: Ridge, feature set FS1, `alpha=1.0`.
- 모델 및 clustering 코드의 확인된 random seed/state: `42`.
- 2025 결과를 이용해 모델, alpha, feature set 또는 2024 conformal quantile을 재조정하지 않는다.

## 실행 순서

프로젝트 루트에서 Anaconda Python을 사용한다. 원본 자료가 준비된 상태에서 아래 순서로 실행한다. 공개 문서에는 사용자별 절대경로를 기록하지 않는다.

```powershell
$root = '<PROJECT_ROOT>'
Set-Location -LiteralPath $root

# 검증할 Conda 환경을 먼저 활성화한 뒤 실행한다.
$py = (Get-Command python -ErrorAction Stop).Source
if ($py -like '*WindowsApps*') {
    throw '활성 Python이 WindowsApps 실행 별칭입니다. Conda 환경을 활성화한 뒤 다시 확인하세요.'
}
& $py --version

& $py src/preprocess/build_region_master.py
& $py src/preprocess/build_national_j45.py
& $py src/preprocess/build_national_population.py
& $py src/preprocess/build_national_atc4_drug.py
& $py src/preprocess/build_national_weather.py
& $py src/preprocess/build_national_air_quality.py
& $py src/preprocess/build_national_medical_resources.py

& $py src/merge/build_national_j45_panel_v1.py
& $py src/merge/build_national_j45_panel_v2_drug.py
& $py src/merge/build_national_j45_panel_v3_weather.py
& $py src/merge/build_national_j45_panel_v4_air.py
& $py src/merge/build_national_j45_panel_v5_medical_resources.py

& $py src/features/build_novel_features.py
& $py src/features/build_model_features.py
& $py src/analysis/audit_and_eda_modeling_base.py

& $py src/models/run_baselines.py
& $py src/models/run_sarima.py
& $py src/models/run_modeling_stage1.py
& $py src/models/run_ml_cv.py
& $py src/models/evaluate_ablation.py
& $py src/models/fit_final_and_calibrate.py
& $py src/models/run_final_test_2025.py
& $py src/models/evaluate_conformal_2025.py

& $py src/analysis/explain_ridge_model.py
& $py src/analysis/analyze_2025_distribution_shift.py
& $py src/analysis/analyze_2025_error_patterns.py
& $py src/analysis/build_anomaly_case_studies.py

& $py src/visualization/build_monitoring_dataset.py
& $py src/visualization/plot_monitoring_heatmaps.py
& $py src/visualization/plot_case_studies.py
& $py src/visualization/export_dashboard_data.py

& $py src/analysis/build_region_profiles.py
& $py src/analysis/run_structural_clustering.py
& $py src/analysis/run_monitoring_clustering.py
& $py src/analysis/evaluate_cluster_stability.py
& $py src/visualization/plot_cluster_results.py
```

### 순서에서 빠져 있던 선행 자료

2026-12-27에 위 순서를 새 폴더에서 실행해 확인한 내용이다.

- `build_national_j45.py`, `build_national_atc4_drug.py`는 충남 시범 자료 `data/processed/j45_chungnam_poc_v4_air.csv`를 대조용으로 읽는다. 이 파일이 없으면 멈춘다. `extract_j45_chungnam.py`부터 `build_j45_chungnam_poc_v4.py`까지 `chungnam` 단계를 먼저 실행하거나, 보관한 파일을 넣어야 한다.
- `build_national_air_quality.py`는 에어코리아 원자료 또는 월별 캐시와 `chungnam_air_quality_monthly_2024_2025.csv`가 필요하다.
- 재실행 환경은 Python 3.11.9, pandas 2.3.3, NumPy 2.4.6, scikit-learn 1.9.1이었다. `requirements.txt`와 버전이 다르지만 결과는 같았다.
- 이 환경에는 lxml, statsmodels, CatBoost, XGBoost, LightGBM, Matplotlib이 없어 의료자원 전처리, SARIMA, 부스팅 모델, 그림 생성은 다시 실행하지 못했다.
- 사후 재보정 실험: `python src/analysis/evaluate_rolling_calibration.py` (최종 평가 단계 이후 실행)

## Frozen artifacts and data version

`selected_model.json`, `feature_sets.json`, `conformal_calibration.json`, 최종 모델링 베이스와 2025 예측 파일은 동결 기록의 SHA256과 대조한다. 2025 결과로 모델·alpha·feature·conformal quantile을 변경하지 않는다.

2026-11-08 검증에서 `docs/model_freeze_for_future_2026_validation.md`에 기록된 다음 5개 파일의 SHA-256이 모두 현재 파일과 일치했다.

- `outputs/modeling/selected_model.json`
- `outputs/modeling/conformal_calibration.json`
- `outputs/modeling/feature_sets.json`
- `outputs/final_test/final_test_2025_predictions.csv`
- `data/processed/national_j45_modeling_base_v2_novel_features.csv`

정확한 Hash 값과 연구 핵심 설정은 `docs/model_freeze_for_future_2026_validation.md`을 단일 기준으로 사용한다. 같은 값을 여러 문서에 복제하지 않는다.

## 외부 의존성과 제한

- 전체 재현에는 HIRA, KOSIS, KMA와 AirKorea 원자료 및 각 제공기관의 이용조건을 충족한 접근이 필요하다.
- API 인증정보는 `.env`에만 저장하며 문서, 코드, 로그와 Git에 포함하지 않는다.
- 일부 원본은 수동 다운로드 파일이므로 파일명뿐 아니라 내부 기간·지역·코드 구조를 확인해야 한다.
- 현재 환경에서 CPU/GPU 상세정보 조회가 권한 제한으로 실패했다. 이를 추정해 기록하지 않는다.
- 전체 파이프라인을 한 환경에서 처음부터 끝까지 재실행하는 검증과 완전한 dependency lock은 아직 수행하지 않았다. 부분 재실행 범위는 위 선행 자료 절에 적었다.
- 과거 산출물의 최초 생성환경을 증명하는 lockfile 또는 container image가 없으므로 현재 버전표는 향후 재현 출발점이다.
