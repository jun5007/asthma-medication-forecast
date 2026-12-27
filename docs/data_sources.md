# 데이터 출처 및 처리 이력

## AirKorea 최종확정 대기오염 시간자료

- 분석 기간: 2018-01~2025-12
- 원본 보관 위치: `data/raw/air/national/{year}.zip`
- 원본 구조: 연도별 ZIP 안의 월별 XLSX 12개
- 핵심 원본 필드: 지역, 망, 측정소코드, 측정소명, 측정일시, PM10, PM25, O3, NO2, 주소
- 주 분석 측정망: 도시대기, 교외대기, 국가배경농도
- 비교용 전체 측정망: 주 분석 측정망 + 도로변대기 + 항만
- 일평균 기준: 측정소·날짜·오염물질별 유효 시간값 18개 이상
- 측정소 월평균 기준: 유효 일평균 20일 이상
- 시도 월대표값: 적격 측정소 월평균의 동일가중 평균
- 결측 처리: 빈 셀, 숫자 변환 실패, 음수 및 결측 sentinel은 0으로 바꾸지 않고 결측으로 유지
- 중복 처리: `station_code + timestamp`가 같고 오염물질 값도 동일한 행은 한 번만 집계하며, 값이 다른 중복은 오류 처리
- 지역 표준화: `config/region_master_sido.csv`의 AirKorea 명칭 및 alias를 사용
- 정제 코드: `src/preprocess/build_national_air_quality.py`
- 병합 코드: `src/merge/build_national_j45_panel_v4_air.py`

### 2025 자료 주의사항

- 로컬 원본: `data/raw/air/national/2025.zip`
- 프로젝트 반입일: 2026-11-02
- 반입 방식: 기존 충남 PoC에서 사용한 프로젝트 원본을 해시 확인 후 전국 원본 폴더에 복사했으며 기존 위치의 파일은 보존함
- 원본 SHA256: `E49ADEDC86A7A80E79F9A15D9170E7ADF0F53E31864B3CD08232E21AC91CFE0E`
- 파일은 AirKorea 최종확정 시간자료로 관리하지만, 향후 공식 배포 페이지에서 수정본 또는 재공개본이 제공되면 SHA256과 공표 이력을 다시 확인해야 함
- 2025 일부 행의 한글 메타데이터가 손상되어 있었다. 해당 행은 동일 측정소코드의 2018~2024 최신 이력과 지역·망이 일치하는 경우에만 메타데이터를 보완했고, 측정값은 변경하지 않았다. 안전하게 식별할 수 없는 경우에는 자동 추정하지 않고 전처리를 중단하도록 구현함

## 파생 파일

- 원본 인벤토리: `data/interim/airkorea_national_raw_inventory.csv`
- 측정소 이력: `data/interim/airkorea_station_history_2018_2025.csv`
- 측정소 월자료: `data/interim/airkorea_station_monthly_2018_2025.csv`
- 시도 월자료: `data/interim/air_quality_sido_monthly_2018_2025.csv`
- 전국 통합 패널: `data/processed/national_j45_panel_v4_air.csv`
- 참고 상관분석: `data/interim/national_j45_air_correlation_eda.csv`

상관분석은 17개 시도와 96개월을 합친 단순 pooled 기술통계이며 인과관계로 해석하지 않는다.

## KOSIS 시도별 종별 요양기관 현황

- 데이터명: 시도별 종별 요양기관 현황
- 통계표 ID: `DT_MIRE01`
- 제공기관 및 출처: 「건강보험통계」, 국민건강보험공단, 건강보험심사평가원
- 원본 보관 위치: `data/raw/hospital/kosis/kosis_medical_institutions_sido_2018_2025.xlsx`
- 원본 SHA256: `1FE5041BCE8E3871F0F4FF044487137DB419905AD0F0B19CAD0A3EC9A1491AF1`
- 분석기간: 2018년 1분기~2025년 4분기
- 원본 시간단위: 분기
- 원본 공간단위: 전국 합계 및 17개 시도. 전국 합계는 분석 패널에서 제외함
- 단위: 개소
- 지역 표준화: `config/region_master_sido.csv`의 KOSIS 명칭과 alias를 사용
- 분류 변화: 의료법 개정에 따라 정신병원은 2021년 1분기부터 별도 분류가 제공됨. 2018~2020 정신병원 수는 0이 아니라 구조적 미제공 결측으로 유지함

### 의료자원 집계 정의

- `medical_provider_count`: KOSIS 전체 요양기관 수에서 약국 수를 제외한 값. 병원·의원·치과·한방·조산원과 보건의료원·보건소·보건지소·보건진료소를 포함함
- `pharmacy_count`: 약국을 별도 변수로 유지함
- 세부 종별 변수는 원본의 상급종합병원, 종합병원, 병원, 요양병원, 정신병원, 의원, 치과병원, 치과의원, 조산원, 한방병원, 한의원 및 보건기관 분류를 그대로 사용함
- 전체에서 약국을 제외한 값과 세부 종별 합계가 일치하는지 모든 시도·분기에서 검증함

### 분기자료의 월 연결

- 1분기 값을 1\~3월, 2분기 값을 4\~6월, 3분기 값을 7\~9월, 4분기 값을 10\~12월에 반복 연결함
- 월자료의 값은 실제 월말 기관 수가 아니라 해당 분기 대표값임
- 관측·설명용 현재값을 보존했으며 모델링용 lag 변수는 생성하지 않음
- 향후 예측모델에서는 통계 공표시점보다 앞선 월에 미래 분기값을 사용하지 않도록 예측 기준시점과 lag 설계를 확정해야 함

### HIRA 개설현황 교차검증

- 2021~2025 건강보험심사평가원 요양기관 개설 현황 CSV는 KOSIS 값을 대체하거나 보정하지 않고 참고 교차검증에만 사용함
- 암호화된 요양기호가 있는 연도는 해당 식별자로 중복을 제거함. 식별자가 없거나 비어 있는 경우 요양기관명과 주소 조합을 사용함
- 상급종합병원, 종합병원, 병원, 의원, 약국을 비교함
- 기준일, 공표 시점, 기관 상태와 분류 정의 차이 때문에 완전 일치를 강제하지 않음

### 해석상 한계

- HIRA J45 환자 수는 환자 거주지가 아니라 요양기관 소재지 기준 의료이용 규모임
- 의료자원 변수는 지역 의료공급 수준, 의료 접근성 및 의료서비스에서 관찰될 기회의 차이를 나타내는 통제·지역특성 변수로 사용함
- 의료기관 수와 J45 환자 수의 관계를 의료기관 증가가 천식을 유발했다는 인과관계로 해석하지 않음

### 의료자원 파생 파일

- 시도 분기자료: `data/interim/medical_resources_sido_quarterly_2018_2025.csv`
- 시도 월자료: `data/interim/medical_resources_sido_monthly_2018_2025.csv`
- HIRA 교차검증: `data/interim/medical_resources_hira_crosscheck_2021_2025.csv`
- 전국 통합 패널: `data/processed/national_j45_panel_v5_medical_resources.csv`
- 정제 코드: `src/preprocess/build_national_medical_resources.py`
- 병합 코드: `src/merge/build_national_j45_panel_v5_medical_resources.py`
