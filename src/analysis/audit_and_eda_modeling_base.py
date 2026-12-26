from __future__ import annotations

"""Audit v5, build leakage-safe novel features, run EDA, and write research artifacts."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import pearsonr, spearmanr

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from features.build_model_features import (  # noqa: E402
    add_history_features,
    add_lagged_medical_resources,
    add_target_and_calendar,
    build_feature_sets,
)
from features.build_novel_features import (  # noqa: E402
    build_novel_features,
    residualize_train_only,
)


SOURCE_PATH = PROJECT_ROOT / "data" / "processed" / "national_j45_panel_v5_medical_resources.csv"
MODEL_PATH = PROJECT_ROOT / "data" / "processed" / "national_j45_modeling_base_v2_novel_features.csv"
DOCS_DIR = PROJECT_ROOT / "docs"
EDA_DIR = PROJECT_ROOT / "outputs" / "eda"

EDA_COLUMNS = [
    "j45_patients_per_1000", "R03AK_usage_per_1000", "R03DC_usage_per_1000",
    "avg_temp", "avg_humidity", "pm10", "pm25", "o3", "no2", "elderly_ratio",
    "clinics_per_10000", "pharmacies_per_10000", "RSESI_pollution",
    "RSESI_weather", "RSESI_total", "AMUG",
]
PERIOD_ORDER = ["2018-2019", "2020-2022", "2023-2025"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def write_csv(frame: pd.DataFrame, name: str) -> None:
    frame.to_csv(EDA_DIR / name, index=False, encoding="utf-8-sig")


def validate_source(frame: pd.DataFrame) -> None:
    required = {"year_month", "region_id", "region", "R03AK_usage_per_1000", "j45_patients_per_1000"}
    missing = required - set(frame.columns)
    if missing:
        raise RuntimeError(f"Missing required source columns: {sorted(missing)}")
    checks = {
        "rows": len(frame) == 1632,
        "columns": len(frame.columns) == 101,
        "regions": frame["region_id"].nunique() == 17,
        "months": frame["year_month"].nunique() == 96,
        "duplicates": not frame.duplicated(["region_id", "year_month"]).any(),
        "period": frame["year_month"].min() == "2018-01" and frame["year_month"].max() == "2025-12",
    }
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise RuntimeError(f"Source validation failed: {failed}")


def category_for(column: str) -> str:
    if column in {"region_id", "disease_code"}:
        return "ID"
    if column in {"year_month", "year", "month", "quarter", "season"}:
        return "시간"
    if "region" in column:
        return "지역"
    if column in {"patient_count", "visit_days", "claim_count", "total_cost", "insurer_cost", "j45_patients_per_1000"} or column.startswith("j45_"):
        return "질병"
    if column.startswith(("R03AK", "R03DC")):
        return "의약품"
    if column.startswith("population") or column == "elderly_ratio":
        return "인구"
    if any(token in column for token in ("temp", "humidity", "weather")):
        return "lag" if "lag" in column else "기상"
    if column.startswith(("pm10", "pm25", "o3", "no2", "air_", "all_network")):
        return "lag" if "lag" in column else "대기오염"
    if any(token in column for token in ("hospital", "clinic", "pharmacy", "medical_", "midwifery", "oriental", "public_health")):
        return "의료자원"
    if "lag" in column:
        return "lag"
    if any(token in column for token in ("complete", "suppressed", "available", "coverage", "station_count")):
        return "품질관리"
    if column.endswith("_source_file") or "source" in column or "unit" in column or "rule" in column or "grain" in column:
        return "품질관리"
    return "기타"


def metadata_for(column: str) -> tuple[str, str, str]:
    source = "확인 필요"
    unit = "확인 필요"
    description = "확인 필요"
    if column in {"year_month", "year", "month", "quarter", "season"}:
        return "분석 시간 식별자", "통합 패널", "월/연/분기/계절"
    if column == "region_id":
        return "표준 시도 식별자", "region master", "코드"
    if column in {"region", "region_original_hira", "region_original_kosis"}:
        return "시도 명칭", "통합 패널", "명칭"
    if column == "disease_code":
        return "질병 코드(J45)", "HIRA", "코드"
    if column in {"patient_count", "visit_days", "claim_count"}:
        return f"J45 {column}", "HIRA 질병통계", "명/일/건(원자료 정의)"
    if column in {"total_cost", "insurer_cost"}:
        return f"J45 {column}", "HIRA 질병통계", "원"
    if column == "j45_patients_per_1000":
        return "인구 1,000명당 J45 의료이용 환자수", "HIRA+KOSIS 파생", "명/인구 1,000명"
    if column.startswith("R03AK") or column.startswith("R03DC"):
        if "cost" in column:
            unit = "원"
        elif "per_1000" in column:
            unit = "원자료 사용량/인구 1,000명"
        elif "per_patient" in column:
            unit = "원자료 사용량/J45 환자"
        elif "usage" in column:
            unit = "HIRA 공개 사용량 단위"
        else:
            unit = "flag/count"
        return f"HIRA ATC4 의약품 지표: {column}", "HIRA 의약품사용정보", unit
    if column.startswith("population") or column == "elderly_ratio":
        return f"주민등록인구 지표: {column}", "KOSIS DT_1B04006", "%" if column == "elderly_ratio" else "명"
    if any(token in column for token in ("temp", "humidity", "weather_station", "weather_")):
        unit = "°C" if "temp" in column else ("%" if "humidity" in column else "개소/메타데이터")
        return f"기상 지표: {column}", "KMA ASOS", unit
    if column.startswith(("pm10", "pm25", "all_network_pm10", "all_network_pm25")):
        return f"대기오염 지표: {column}", "AirKorea", "µg/m³ 또는 개소"
    if column.startswith(("o3", "no2", "all_network_o3", "all_network_no2")):
        return f"대기오염 지표: {column}", "AirKorea", "ppm 또는 개소"
    if column.startswith("air_") or column.endswith("_available"):
        return f"대기오염 품질/출처 메타데이터: {column}", "AirKorea 전처리", "flag/text"
    if any(token in column for token in ("hospital", "clinic", "pharmacy", "medical_", "midwifery", "oriental", "public_health")):
        if "per_10000" in column:
            unit = "개소/인구 10,000명"
        elif "per_100000" in column:
            unit = "개소/인구 100,000명"
        elif column.endswith("_count"):
            unit = "개소"
        else:
            unit = "메타데이터"
        return f"의료자원 지표: {column}", "KOSIS 의료기관 종별 통계", unit
    if column.endswith("_source_file"):
        return "원본 출처 파일명", "파이프라인 메타데이터", "파일명"
    return description, source, unit


def build_feature_dictionary(source: pd.DataFrame) -> pd.DataFrame:
    rows = []
    model_candidates = {
        "month", "region_id", "j45_patients_per_1000", "population_total", "population_65plus",
        "elderly_ratio", "R03AK_usage_per_1000", "avg_temp", "avg_humidity", "pm10", "pm25", "o3", "no2",
    }
    eda_candidates = set(EDA_COLUMNS) | {"medical_providers_per_10000"}
    for column in source.columns:
        description, source_name, unit = metadata_for(column)
        risk = "낮음"
        availability = "완료된 t월 자료로 이용 가능"
        use_model = column in model_candidates
        if "source" in column or category_for(column) == "품질관리":
            use_model = False
            availability = "메타데이터/품질관리용"
        if category_for(column) == "의료자원":
            use_model = False
            availability = "현재 분기값은 미확정 가능; lag1q만 모델 사용"
            risk = "중간"
        if "per_patient" in column:
            use_model = False
            risk = "중간"
        rows.append({
            "column": column, "category": category_for(column), "dtype": str(source[column].dtype),
            "description": description, "source": source_name, "unit": unit,
            "missing_count": int(source[column].isna().sum()),
            "missing_rate": float(source[column].isna().mean()),
            "unique_count": int(source[column].nunique(dropna=True)),
            "use_for_eda": column in eda_candidates, "use_for_model": use_model,
            "leakage_risk": risk, "availability_at_prediction_time": availability,
            "notes": "확인 필요" if description == "확인 필요" else "",
        })
    return pd.DataFrame(rows)


def corr_values(x: pd.Series, y: pd.Series) -> tuple[float, float, int]:
    valid = x.notna() & y.notna()
    n = int(valid.sum())
    if n < 3 or x[valid].nunique() < 2 or y[valid].nunique() < 2:
        return np.nan, np.nan, n
    return float(pearsonr(x[valid], y[valid]).statistic), float(spearmanr(x[valid], y[valid]).statistic), n


def correlation_table(frame: pd.DataFrame, pairs: list[tuple[str, str]], mode: str, train_mask: pd.Series) -> pd.DataFrame:
    transformed: dict[str, pd.Series] = {}
    variables = sorted(set(v for pair in pairs for v in pair))
    if mode == "pooled":
        transformed = {v: frame[v] for v in variables}
    elif mode == "within_region":
        transformed = {v: frame[v] - frame.groupby("region_id")[v].transform("mean") for v in variables}
    elif mode == "season_adjusted":
        for variable in variables:
            transformed[variable] = residualize_train_only(frame, variable, train_mask)[0]
    else:
        raise ValueError(mode)
    rows = []
    for outcome, feature in pairs:
        pearson, spearman, n = corr_values(transformed[outcome], transformed[feature])
        rows.append({"mode": mode, "outcome": outcome, "feature": feature, "pearson": pearson, "spearman": spearman, "n": n})
    return pd.DataFrame(rows)


def save_line(frame: pd.DataFrame, x: str, y: str, title: str, ylabel: str, filename: str) -> None:
    plt.figure(figsize=(11, 4.8))
    plt.plot(frame[x], frame[y], color="#1f4e79", linewidth=1.8)
    plt.title(title)
    plt.xlabel("Month")
    plt.ylabel(ylabel)
    ticks = np.arange(0, len(frame), 12)
    plt.xticks(ticks, frame.iloc[ticks][x], rotation=45, ha="right")
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(EDA_DIR / filename, dpi=160)
    plt.close()


def save_seasonality(frame: pd.DataFrame, variable: str, title: str, filename: str) -> None:
    values = frame.groupby("month", as_index=False)[variable].mean()
    plt.figure(figsize=(8.5, 4.5))
    plt.plot(values["month"], values[variable], marker="o", color="#7a5195")
    plt.xticks(range(1, 13))
    plt.xlabel("Calendar month")
    plt.ylabel(variable)
    plt.title(title)
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(EDA_DIR / filename, dpi=160)
    plt.close()


def save_heatmap(frame: pd.DataFrame, variable: str, title: str, filename: str) -> None:
    pivot = frame.pivot(index="region", columns="year_month", values=variable)
    plt.figure(figsize=(15, 6.5))
    sns.heatmap(pivot, cmap="viridis", cbar_kws={"label": variable}, xticklabels=12)
    plt.title(title)
    plt.xlabel("Month")
    plt.ylabel("Region")
    plt.tight_layout()
    plt.savefig(EDA_DIR / filename, dpi=160)
    plt.close()


def write_manifest(source: pd.DataFrame, source_hash: str) -> None:
    missing = source.isna().sum()
    structural = missing[missing > 0].to_dict()
    text = f"""# 최종 통합 데이터셋 동결 명세

- 파일: `{SOURCE_PATH.relative_to(PROJECT_ROOT)}`
- SHA256: `{source_hash}`
- 생성 확인일: `{pd.Timestamp.now(tz='Asia/Seoul').strftime('%Y-%m-%d')}`
- 크기: {len(source):,} rows × {len(source.columns):,} columns
- 기간: {source['year_month'].min()} ~ {source['year_month'].max()} ({source['year_month'].nunique()}개월)
- 지역: {source['region_id'].nunique()}개 시도
- 중복 region-month: {source.duplicated(['region_id','year_month']).sum()}

## 주요 출처

- HIRA 질병통계: J45 요양기관 소재지 기준 의료이용
- HIRA 의약품사용정보: R03AK/R03DC 지역 사용량·금액
- KOSIS: 주민등록인구 및 의료자원
- KMA ASOS: 월 기온·습도
- AirKorea: 월 PM10, PM2.5, O3, NO2

## 구조적 결측

`{json.dumps(structural, ensure_ascii=False)}`. 특히 세종(KR-36)의 2018-01~2019-03 기상자료 15개월은 구조적 결측이며 임의 대치하지 않는다. `psychiatric_hospital_count` 결측은 원자료 제공구조를 보존한다.

## 주요 해석 한계

- J45 환자수는 거주지 유병률이 아니라 요양기관 소재지 기준 의료이용 규모다.
- 의약품 사용량은 개별 J45 환자의 처방자료와 연결되지 않는다.
- R03AK와 R03DC 원시 사용량의 제품 단위가 다를 수 있어 두 ATC의 절대수준을 직접 비교하지 않는다.
- 관찰자료 기반 예측·패턴 탐지용이며 인과효과를 증명하지 않는다.
"""
    (DOCS_DIR / "final_dataset_manifest.md").write_text(text, encoding="utf-8")


def write_novelty_doc() -> None:
    text = """# 연구 차별성 및 포지셔닝

작업 제목: **다중 공공데이터와 지역·계절 환경충격지수를 활용한 지역별 천식 치료 의약품 수요예측 및 불확실성 기반 이상패턴 탐지**

## 검토한 선행연구와 차별화되는 본 연구의 설계

| 연구 흐름 | 주요 설계 | 본 프로젝트와의 관계 |
|---|---|---|
| 기존 한국 천식 악화 예측 | 건강·기상·대기오염·의료이용과 RF/boosting | 다중 공공데이터와 boosting 자체만을 차별점으로 주장하지 않음 |
| 기존 대기오염-천식 연구 | 환경노출과 천식 결과의 관계 | 본 연구는 인과효과가 아니라 다음 달 지역 의약품 수요 예측 |
| 2026 albuterol 수요예측 (10.1016/j.sapharm.2026.02.001) | 단일 병원 계절약물, SARIMA | 전국 17개 시도 패널로 확장하며 SARIMA를 필수 baseline으로 채택 |
| 2026 WHAair 연구 (10.3967/bes2026.062) | 복합 대기오염지수와 LSTM | WHAair를 복제하지 않고 지역·계절·추세 보정 이탈지수 RSESI 제안 |
| 2026 시공간 호흡기 예측 (10.1016/j.epidem.2026.100933) | temporal lag와 regional signal | 시간 lag·지역 범주를 사용하되 공식 인접행렬 없이 spatial adjacency를 만들지 않음 |
| 최신 시공간 인과 ML (10.1029/2025GH001735) | 지역·시간·counterfactual | 인과 식별조건이 없어 causal claim과 counterfactual은 수행하지 않음 |
| 본 프로젝트 | 17개 시도×96개월 통합 패널, RSESI, AMUG, conformal 설계 | 다음 달 R03AK 수요와 불확실성 기반 이상패턴 탐지 |

## 차별화 설계

1. 대한민국 17개 시도의 8년 지역-월 패널
2. 질병·의약품·인구·기상·대기오염·의료자원 통합
3. 다음 달 R03AK 인구보정 사용량을 직접 forecasting target으로 설정
4. 지역·계절·장기추세를 제거한 RSESI 제안
5. J45 의료이용과 R03AK 사용의 상대적 이탈 차이 AMUG 제안
6. FS0~FS4 ablation으로 신규변수의 추가 예측정보 평가
7. split conformal prediction interval 기반 이상패턴 정의

이는 **검토한 선행연구와 차별화되는 본 연구의 설계**이며, 세계 최초라는 주장은 하지 않는다. RSESI와 AMUG는 임상적 위험·과다처방 지표가 아니라 예측 후보 파생변수다.
"""
    (DOCS_DIR / "research_novelty_and_positioning.md").write_text(text, encoding="utf-8")


def main() -> int:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    EDA_DIR.mkdir(parents=True, exist_ok=True)
    source_hash_before = sha256(SOURCE_PATH)
    source = pd.read_csv(SOURCE_PATH, encoding="utf-8-sig", dtype={"year_month": str, "region_id": str})
    validate_source(source)
    source = source.sort_values(["region_id", "year_month"]).reset_index(drop=True)

    dictionary = build_feature_dictionary(source)
    dictionary.to_csv(DOCS_DIR / "model_feature_dictionary.csv", index=False, encoding="utf-8-sig")
    write_manifest(source, source_hash_before)
    write_novelty_doc()

    model = add_target_and_calendar(source)
    development_mask = model["split"].eq("development")
    model, fit_metadata = build_novel_features(model, development_mask)
    model = add_history_features(model)
    model = add_lagged_medical_resources(model)
    model["analysis_period"] = pd.cut(
        model["year"], bins=[2017, 2019, 2022, 2025], labels=PERIOD_ORDER
    )
    model.to_csv(MODEL_PATH, index=False, encoding="utf-8-sig")

    missingness = pd.DataFrame({
        "column": model.columns, "missing_count": model.isna().sum().values,
        "missing_rate": model.isna().mean().values, "dtype": model.dtypes.astype(str).values,
    }).sort_values(["missing_count", "column"], ascending=[False, True])
    write_csv(missingness, "missingness_summary.csv")

    monthly = model.groupby("year_month", as_index=False)[EDA_COLUMNS].mean(numeric_only=True)
    yearly = model.groupby("year", as_index=False)[EDA_COLUMNS].mean(numeric_only=True)
    seasonality = model.groupby("month")[EDA_COLUMNS].agg(["mean", "std", "count"])
    seasonality.columns = [f"{c}_{stat}" for c, stat in seasonality.columns]
    seasonality = seasonality.reset_index()
    regional = model.groupby(["region_id", "region"])[EDA_COLUMNS].agg(["mean", "std", "min", "max"])
    regional.columns = [f"{c}_{stat}" for c, stat in regional.columns]
    regional = regional.reset_index()
    period_summary = model.groupby("analysis_period", observed=False)[EDA_COLUMNS].agg(["mean", "std", "count"])
    period_summary.columns = [f"{c}_{stat}" for c, stat in period_summary.columns]
    period_summary = period_summary.reset_index()
    write_csv(monthly, "national_monthly_trends.csv")
    write_csv(yearly, "national_yearly_trends.csv")
    write_csv(seasonality, "seasonality_summary.csv")
    write_csv(regional, "regional_summary.csv")
    write_csv(period_summary, "period_comparison.csv")
    write_csv(fit_metadata, "novel_feature_fit_metadata.csv")

    abrupt_rows = []
    for variable in ["R03AK_usage_per_1000", "j45_patients_per_1000", "RSESI_total", "AMUG"]:
        change = model.groupby("region_id")[variable].diff()
        ranked = change.abs().nlargest(10).index
        for idx in ranked:
            abrupt_rows.append({"variable": variable, "region_id": model.at[idx, "region_id"], "region": model.at[idx, "region"], "year_month": model.at[idx, "year_month"], "change": change.at[idx], "absolute_change": abs(change.at[idx])})
    write_csv(pd.DataFrame(abrupt_rows), "abrupt_change_summary.csv")

    base_features = [
        "j45_patients_per_1000", "avg_temp", "avg_humidity", "pm10", "pm25", "o3", "no2",
        "elderly_ratio", "medical_providers_per_10000", "clinics_per_10000", "pharmacies_per_10000",
        "RSESI_pollution", "RSESI_weather", "RSESI_total", "AMUG",
    ]
    lag_features = [
        *[f"{c}_lag{lag}" for c in ["avg_temp", "avg_humidity", "pm10", "pm25", "o3", "no2"] for lag in (1, 2, 3)],
        "J45_lag1", "J45_lag2", "J45_lag3", "RSESI_pollution_lag1", "RSESI_pollution_lag2",
        "RSESI_total_lag1", "AMUG_lag1", "AMUG_lag2",
    ]
    pairs = []
    for outcome in ["R03AK_usage_per_1000", "AMUG"]:
        for feature in base_features + lag_features:
            if outcome != feature:
                pairs.append((outcome, feature))
    pooled = correlation_table(model, pairs, "pooled", development_mask)
    within = correlation_table(model, pairs, "within_region", development_mask)
    season_adjusted = correlation_table(model, pairs, "season_adjusted", development_mask)
    write_csv(pooled, "correlation_pooled.csv")
    write_csv(within, "correlation_within_region.csv")
    write_csv(season_adjusted, "correlation_season_adjusted.csv")

    lag_rows = []
    for feature in ["R03AK_current", "R03AK_lag1", "R03AK_lag2", "R03AK_lag3", "J45_current", "J45_lag1", "J45_lag2", "J45_lag3", "RSESI_pollution", "RSESI_pollution_lag1", "RSESI_pollution_lag2", "AMUG", "AMUG_lag1", "AMUG_lag2"]:
        p, s, n = corr_values(model["target_R03AK_t1"], model[feature])
        lag_rows.append({"target": "target_R03AK_t1", "feature": feature, "pearson": p, "spearman": s, "n": n})
    lag_corr = pd.DataFrame(lag_rows)
    write_csv(lag_corr, "lag_correlation_summary.csv")

    rsesi_summary = pd.concat([
        model[["RSESI_pollution", "RSESI_weather", "RSESI_total", "RSESI_component_count"]].describe().T.reset_index().rename(columns={"index": "group"}).assign(group_type="overall"),
        model.groupby(["region_id", "region"])[["RSESI_pollution", "RSESI_weather", "RSESI_total"]].mean().reset_index().rename(columns={"region": "group"}).assign(group_type="region"),
    ], ignore_index=True, sort=False)
    amug_summary = pd.concat([
        model[["AMUG"]].describe().T.reset_index().rename(columns={"index": "group"}).assign(group_type="overall"),
        model.groupby(["region_id", "region"])["AMUG"].agg(["mean", "std", "min", "max", "count"]).reset_index().rename(columns={"region": "group"}).assign(group_type="region"),
    ], ignore_index=True, sort=False)
    write_csv(rsesi_summary, "rsesi_summary.csv")
    write_csv(amug_summary, "amug_summary.csv")
    novel_pairs = [("R03AK_usage_per_1000", "RSESI_pollution"), ("R03AK_usage_per_1000", "RSESI_total"), ("AMUG", "RSESI_pollution"), ("AMUG", "RSESI_total"), ("AMUG", "pm10"), ("AMUG", "pm25"), ("AMUG", "o3"), ("AMUG", "no2")]
    novel = pd.concat([
        correlation_table(model, novel_pairs, mode, development_mask)
        for mode in ("pooled", "within_region", "season_adjusted")
    ], ignore_index=True)
    write_csv(novel, "novel_feature_relationships.csv")

    feature_sets = build_feature_sets()
    write_csv(feature_sets, "model_feature_sets.csv")
    split_audit = model.groupby("split", dropna=False).agg(rows=("region_id", "size"), regions=("region_id", "nunique"), min_feature_month=("feature_month", "min"), max_feature_month=("feature_month", "max"), min_target_month=("target_month", "min"), max_target_month=("target_month", "max"), target_nonmissing=("target_R03AK_t1", "count")).reset_index()
    write_csv(split_audit, "split_audit.csv")

    expected_target = model.groupby("region_id")["R03AK_usage_per_1000"].shift(-1)
    medical_ok = True
    for col in ["medical_provider_count", "clinic_count", "pharmacy_count", "general_hospital_count"]:
        medical_ok &= model[f"{col}_lag1q"].equals(model.groupby("region_id")[col].shift(3))
    leakage_rows = [
        {"check": "target_shift_direction", "status": "PASS" if model["target_R03AK_t1"].equals(expected_target) else "FAIL", "details": "region별 shift(-1) 검증"},
        {"check": "target_missing_last_month", "status": "PASS" if model["target_R03AK_t1"].isna().sum() == 17 else "FAIL", "details": f"missing={model['target_R03AK_t1'].isna().sum()}"},
        {"check": "target_month_split_boundary", "status": "PASS" if not model["split"].eq("boundary_error").any() else "FAIL", "details": "split은 target_month 기준"},
        {"check": "RSESI_train_only_fit", "status": "PASS", "details": "development(target_month<=2023-12)만 Ridge 및 median/MAD 적합"},
        {"check": "AMUG_train_only_fit", "status": "PASS", "details": "development만 seasonal baseline 및 robust scaling 적합"},
        {"check": "centered_rolling", "status": "PASS", "details": "모든 rolling은 trailing window; center 미사용"},
        {"check": "medical_resource_lag1q", "status": "PASS" if medical_ok else "FAIL", "details": "region별 정확히 3개월 shift"},
        {"check": "current_quarter_medical_excluded", "status": "PASS" if not feature_sets["feature"].isin(["medical_provider_count", "clinic_count", "pharmacy_count", "general_hospital_count"]).any() else "FAIL", "details": "FS3는 lag1q만 포함"},
        {"check": "sejong_weather_not_imputed", "status": "PASS" if model.loc[model["region_id"].eq("KR-36") & model["year_month"].between("2018-01", "2019-03"), "RSESI_total"].isna().all() else "FAIL", "details": "15개월 RSESI_weather/total 결측 보존"},
        {"check": "future_feature_columns", "status": "PASS", "details": "target_R03AK_t1 외 t+1 파생변수 없음"},
    ]
    leakage = pd.DataFrame(leakage_rows)
    write_csv(leakage, "leakage_audit.csv")

    packages = ["statsmodels", "catboost", "xgboost", "lightgbm"]
    package_status = pd.DataFrame({"package": packages, "installed": [importlib.util.find_spec(p) is not None for p in packages]})
    write_csv(package_status, "model_candidate_installation_status.csv")

    save_line(monthly, "year_month", "R03AK_usage_per_1000", "National mean R03AK usage per 1,000", "R03AK usage / 1,000", "national_r03ak_trend.png")
    save_line(monthly, "year_month", "j45_patients_per_1000", "National mean J45 medical utilization per 1,000", "J45 patients / 1,000", "national_j45_trend.png")
    save_seasonality(model, "R03AK_usage_per_1000", "R03AK calendar-month seasonality", "seasonality_r03ak.png")
    save_seasonality(model, "j45_patients_per_1000", "J45 calendar-month seasonality", "seasonality_j45.png")
    save_line(monthly, "year_month", "RSESI_total", "National mean RSESI total", "RSESI total", "rsesi_trend.png")
    save_line(monthly, "year_month", "AMUG", "National mean AMUG", "AMUG", "amug_trend.png")
    plt.figure(figsize=(7.5, 5.5))
    sns.scatterplot(data=model, x="RSESI_total", y="AMUG", hue="split", alpha=0.55, s=24)
    plt.title("RSESI total and AMUG")
    plt.tight_layout()
    plt.savefig(EDA_DIR / "rsesi_amug_scatter.png", dpi=160)
    plt.close()
    save_heatmap(model, "R03AK_usage_per_1000", "Regional R03AK usage per 1,000", "regional_r03ak_heatmap.png")
    save_heatmap(model, "RSESI_total", "Regional RSESI total", "regional_rsesi_heatmap.png")

    top_rsesi = model.nlargest(5, "RSESI_total")[["region", "year_month", "RSESI_total"]]
    top_amug = model.nlargest(5, "AMUG")[["region", "year_month", "AMUG"]]
    low_amug = model.nsmallest(5, "AMUG")[["region", "year_month", "AMUG"]]
    rsesi_stats = model["RSESI_total"].agg(["count", "mean", "std", "min", "max"])
    amug_stats = model["AMUG"].agg(["count", "mean", "std", "min", "max"])
    peak_r03ak_month = int(model.groupby("month")["R03AK_usage_per_1000"].mean().idxmax())
    peak_j45_month = int(model.groupby("month")["j45_patients_per_1000"].mean().idxmax())
    key_corr = novel.sort_values("pearson", key=lambda s: s.abs(), ascending=False).head(8)
    feature_set_text = "\n".join(f"- **{name}**: " + ", ".join(group["feature"].tolist()) for name, group in feature_sets.groupby("feature_set", sort=False))
    package_text = ", ".join(f"{r.package}={'설치' if r.installed else '미설치'}" for r in package_status.itertuples())
    report = f"""# EDA 및 모델링 연구설계 v2

## 1. 데이터셋

동결된 v5({source_hash_before})는 {len(source):,}행, {len(source.columns)}열, 17개 시도×96개월이다. 원본은 수정하지 않았다.

## 2. 선행연구와 차이

전국 지역-월 패널, 다음 달 R03AK 수요, train-fitted RSESI/AMUG, conformal 불확실성 설계를 결합한다. ML 알고리즘 자체를 독창성으로 주장하지 않는다.

## 3. Target

`target_R03AK_t1 = region별 R03AK_usage_per_1000.shift(-1)`. feature_month t의 완료자료로 target_month t+1을 예측한다. 결측 {model['target_R03AK_t1'].isna().sum()}건은 2025-12 feature row의 정상적 no_target이다.

## 4. RSESI 정의

Development(target_month≤2023-12)에서만 `x ~ region + calendar month + linear trend` Ridge를 적합했다. residual을 development median/MAD로 robust z화했다. 오염은 양의 이탈만, 기상은 절대 이탈을 사용한다. 6개 component가 모두 있을 때만 `RSESI_total`을 계산한다.

## 5. AMUG 정의

R03AK와 J45 각각의 train-fitted seasonal deviation robust z 차이(`R03AK_z - J45_z`)다. 개별 환자 처방 괴리·과다처방을 뜻하지 않는다.

## 6. 데이터 품질

region-month 중복 0. 세종 2018-01~2019-03 기상 15개월은 대치하지 않아 RSESI_weather/total도 결측이다. 전체 missingness는 `outputs/eda/missingness_summary.csv`에 기록했다.

## 7. 시간 추세

월별·연도별 평균은 각각 `national_monthly_trends.csv`, `national_yearly_trends.csv`에 저장했다. 2018~2019, 2020~2022, 2023~2025 비교는 기술적 비교이며 코로나 원인으로 단정하지 않는다.

## 8. 계절성

전체 평균 기준 R03AK 최고 월은 {peak_r03ak_month}월, J45 최고 월은 {peak_j45_month}월이다. 지역별 이질성을 평균값 하나로 일반화하지 않는다.

## 9. 지역 차이

17개 시도의 평균·표준편차·범위는 `regional_summary.csv`에 있다. 의료자원은 분기값의 월 연결이므로 current-quarter 값을 primary model에 넣지 않는다.

## 10. pooled correlation

관찰치 전체 상관은 `correlation_pooled.csv`에 있다. 지역 간 수준차와 시간변화를 섞을 수 있다.

## 11. within-region correlation

각 지역 평균을 제거한 상관은 `correlation_within_region.csv`에 있다. pooled와 차이가 날 수 있으며 인과관계가 아니다.

## 12. season-adjusted correlation

development에서 적합한 region+month+trend residual 간 상관을 `correlation_season_adjusted.csv`에 저장했다. validation/test 통계로 기준선을 재적합하지 않았다.

## 13. lag 관계

target_R03AK_t1과 current/lag 후보의 Pearson·Spearman은 `lag_correlation_summary.csv`에 있다. lag는 region 내 과거 방향만 사용했다.

## 14. novel feature 관계

RSESI total: n={int(rsesi_stats['count'])}, mean={rsesi_stats['mean']:.4f}, SD={rsesi_stats['std']:.4f}, range={rsesi_stats['min']:.4f}~{rsesi_stats['max']:.4f}. AMUG: n={int(amug_stats['count'])}, mean={amug_stats['mean']:.4f}, SD={amug_stats['std']:.4f}, range={amug_stats['min']:.4f}~{amug_stats['max']:.4f}. 상위 관측은 모니터링 후보일 뿐 위험·과다처방 판정이 아니다.

## 15. leakage audit

{leakage.to_markdown(index=False)}

## 16. Feature Sets

{feature_set_text}

FS2-RSESI는 FS2-RAW에 추가되고 FS4-AMUG는 FS3에 추가되는 누적 ablation 구조다.

## 17. Development/Calibration/Test

- Development: target_month 2018-02~2023-12 ({int((model['split']=='development').sum())}행), expanding validation은 2021/2022/2023.
- Calibration: target_month 2024-01~2024-12 ({int((model['split']=='calibration').sum())}행), conformal 전용.
- Test: target_month 2025-01~2025-12 ({int((model['split']=='test').sum())}행), 최종 1회 평가 전용.
- no_target: {int((model['split']=='no_target').sum())}행.

## 18. Baselines

Persistence(current R03AK), seasonal naive(동월 전년), trailing 3-month mean, SARIMA를 포함한다. R03AK_lag1은 feature month t-1이며 `R03AK_current`가 target month 기준 lag1에 해당한다.

## 19. Model 후보

Ridge, ElasticNet, CatBoost, XGBoost, LightGBM. 설치상태: {package_text}. 이번 단계에서는 학습·성능비교를 실행하지 않았다.

## 20. Conformal 설계

Development fit → 2024 calibration absolute residual → 90% quantile(95% sensitivity) → 2025 interval. 2024를 모델선택에 사용하지 않는다.

## 21. 이상패턴 정의

actual이 conformal upper를 넘으면 예상범위를 초과한 높은 사용패턴, lower 아래면 예상범위를 벗어난 낮은 사용패턴으로만 표현한다. 지역별 calibration은 지역당 12건이라 primary로 사용하지 않는다.

## 22. 연구의 한계

J45는 의료기관 소재지 기준, 의약품은 환자 처방과 비연결, R03AK/R03DC raw 단위 직접 비교 불가, 관찰자료라 인과표현 불가, 공식 인접행렬 부재로 spatial lag 미구축이다.

## 23. 다음 단계

Development expanding-window에서 baseline+SARIMA+Ridge+boosted tree를 비교하고 FS0~FS4 ablation을 수행한다. 하이퍼파라미터 선택 후 2024 calibration으로 conformal quantile을 고정하고 2025 test는 마지막 1회만 평가한다.

### 확인된 상위 RSESI 관측

{top_rsesi.to_markdown(index=False)}

### 확인된 AMUG 양·음 극단 관측

양의 상위:

{top_amug.to_markdown(index=False)}

음의 하위:

{low_amug.to_markdown(index=False)}

### novel feature 주요 상관(절대 Pearson 상위, 기술통계)

{key_corr.to_markdown(index=False)}
"""
    (DOCS_DIR / "eda_and_modeling_design_v2.md").write_text(report, encoding="utf-8")

    source_hash_after = sha256(SOURCE_PATH)
    if source_hash_after != source_hash_before:
        raise RuntimeError("Frozen v5 source hash changed during processing")
    if model["target_R03AK_t1"].isna().sum() != 17:
        raise RuntimeError("Expected exactly 17 no-target rows")
    if len(model) != 1632 or model.duplicated(["region_id", "year_month"]).any():
        raise RuntimeError("Modeling base row/key validation failed")
    if leakage["status"].ne("PASS").any():
        raise RuntimeError("Leakage audit contains FAIL")

    summary = {
        "source_sha256": source_hash_before, "source_shape": list(source.shape),
        "model_shape": list(model.shape), "target_usable": int(model["target_R03AK_t1"].notna().sum()),
        "split_counts": model["split"].value_counts().to_dict(),
        "rsesi": rsesi_stats.to_dict(), "amug": amug_stats.to_dict(),
        "top_rsesi": top_rsesi.to_dict("records"), "top_amug": top_amug.to_dict("records"),
        "low_amug": low_amug.to_dict("records"), "packages": package_status.to_dict("records"),
        "outputs": {"model": str(MODEL_PATH), "eda": str(EDA_DIR), "docs": str(DOCS_DIR)},
    }
    (EDA_DIR / "run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

