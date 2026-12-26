from __future__ import annotations

import re
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "population"
POC_V1_PATH = PROJECT_ROOT / "data" / "processed" / "j45_chungnam_poc_v1.csv"
POPULATION_PATH = (
    PROJECT_ROOT
    / "data"
    / "interim"
    / "chungnam_population_monthly_2024_2025.csv"
)
POC_V2_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "j45_chungnam_poc_v2_population.csv"
)

KOSIS_REGION_CODE = "44"
KOSIS_REGION_NAME = "충청남도"
EXPECTED_COLUMNS = {
    "C행정구역(시군구)별",
    "행정구역(시군구)별",
    "C연령별",
    "연령별",
    "시점",
    "총인구수 (명)",
    "남자인구수 (명)",
    "여자인구수 (명)",
}
AGE_PATTERN = re.compile(r"^(\d+)세$")


def detect_encoding(data: bytes) -> str:
    for encoding in ("utf-8-sig", "cp949", "euc-kr"):
        try:
            data.decode(encoding)
            return encoding
        except UnicodeDecodeError:
            continue
    raise RuntimeError("Unable to decode KOSIS CSV with the allowed encodings")


def normalize_code(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lstrip("'")


def numeric_population(series: pd.Series, label: str) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    if values.isna().any():
        raise RuntimeError(f"Non-numeric or missing values in {label}")
    if not np.allclose(values, np.round(values)):
        raise RuntimeError(f"Non-integer population values in {label}")
    return values.round().astype("int64")


def age_number(label: str) -> int | None:
    text = str(label).strip()
    if text == "100세 이상":
        return 100
    match = AGE_PATTERN.fullmatch(text)
    return int(match.group(1)) if match else None


def read_kosis_zip(path: Path, expected_year: str) -> tuple[pd.DataFrame, str, str]:
    with ZipFile(path) as archive:
        members = [info for info in archive.infolist() if not info.is_dir()]
        if len(members) != 1 or not members[0].filename.lower().endswith(".csv"):
            raise RuntimeError(f"Expected exactly one CSV inside {path.name}")
        member_name = members[0].filename
        raw = archive.read(members[0])

    encoding = detect_encoding(raw)
    frame = pd.read_csv(
        path,
        compression="zip",
        encoding=encoding,
        skiprows=2,
        dtype=str,
    )
    missing_columns = EXPECTED_COLUMNS.difference(frame.columns)
    if missing_columns:
        raise RuntimeError(
            f"Missing columns in {path.name}: {sorted(missing_columns)}"
        )

    frame = frame.copy()
    frame["region_code"] = normalize_code(frame["C행정구역(시군구)별"])
    frame["age_code"] = normalize_code(frame["C연령별"])
    frame["시점"] = frame["시점"].astype(str).str.strip()
    if set(frame["시점"].str[:4]) != {expected_year}:
        raise RuntimeError(f"Unexpected year coverage in {path.name}")
    expected_raw_months = {f"{expected_year}{month:02d}" for month in range(1, 13)}
    if set(frame["시점"].unique()) != expected_raw_months:
        raise RuntimeError(f"Month coverage is not complete in {path.name}")

    province = frame.loc[
        frame["region_code"].eq(KOSIS_REGION_CODE)
        & frame["행정구역(시군구)별"].astype(str).str.strip().eq(KOSIS_REGION_NAME)
    ].copy()
    if len(province) != 12 * 102:
        raise RuntimeError(
            f"Expected 1,224 province-age-month rows in {path.name}, found {len(province)}"
        )
    if province.duplicated(["시점", "age_code"]).any():
        raise RuntimeError(f"Duplicate month-age rows in {path.name}")

    province["population"] = numeric_population(
        province["총인구수 (명)"], "총인구수"
    )
    province["male_population"] = numeric_population(
        province["남자인구수 (명)"], "남자인구수"
    )
    province["female_population"] = numeric_population(
        province["여자인구수 (명)"], "여자인구수"
    )
    if not (
        province["male_population"] + province["female_population"]
    ).eq(province["population"]).all():
        raise RuntimeError(f"Sex columns do not reconcile in {path.name}")

    province["age_number"] = province["연령별"].map(age_number)
    detail = province.loc[province["age_number"].notna()].copy()
    if set(detail["age_number"].astype(int)) != set(range(0, 101)):
        raise RuntimeError(f"Age detail is not complete from 0 through 100+ in {path.name}")

    totals = province.loc[
        province["age_code"].eq("000") & province["연령별"].eq("계"),
        ["시점", "population"],
    ].rename(columns={"population": "population_total"})
    if len(totals) != 12:
        raise RuntimeError(f"Expected 12 total-population rows in {path.name}")

    all_age_sum = (
        detail.groupby("시점", as_index=False)["population"]
        .sum()
        .rename(columns={"population": "all_age_sum"})
    )
    total_check = totals.merge(all_age_sum, on="시점", validate="one_to_one")
    if not total_check["population_total"].eq(total_check["all_age_sum"]).all():
        raise RuntimeError(f"Age detail does not reconcile to total population in {path.name}")

    elderly = (
        detail.loc[detail["age_number"].ge(65)]
        .groupby("시점", as_index=False)["population"]
        .sum()
        .rename(columns={"population": "population_65plus"})
    )
    result = totals.merge(elderly, on="시점", validate="one_to_one")
    result["year_month"] = result["시점"].str[:4] + "-" + result["시점"].str[4:]
    result.insert(1, "region", KOSIS_REGION_NAME)
    result["elderly_ratio"] = (
        result["population_65plus"] / result["population_total"] * 100.0
    )
    result = result[
        [
            "year_month",
            "region",
            "population_total",
            "population_65plus",
            "elderly_ratio",
        ]
    ].sort_values("year_month")
    return result, encoding, member_name


def validate_population(frame: pd.DataFrame) -> dict[str, object]:
    expected_months = pd.period_range("2024-01", "2025-12", freq="M").astype(str)
    checks = {
        "rows": len(frame),
        "months_exact": frame["year_month"].tolist() == expected_months.tolist(),
        "duplicate_months": int(frame["year_month"].duplicated().sum()),
        "missing": int(frame.isna().sum().sum()),
        "elderly_gt_total": int(
            (frame["population_65plus"] > frame["population_total"]).sum()
        ),
        "nonpositive_population": int(
            (frame[["population_total", "population_65plus"]].le(0)).sum().sum()
        ),
    }
    expected = {
        "rows": 24,
        "months_exact": True,
        "duplicate_months": 0,
        "missing": 0,
        "elderly_gt_total": 0,
        "nonpositive_population": 0,
    }
    if checks != expected:
        raise RuntimeError(f"Population validation failed: {checks}")
    return checks


def build_v2(population: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    poc = pd.read_csv(POC_V1_PATH, encoding="utf-8-sig", dtype={"year_month": str})
    result = poc.merge(
        population,
        how="left",
        on=["year_month", "region"],
        validate="one_to_one",
    )
    result["j45_patients_per_1000"] = (
        result["patient_count"] / result["population_total"] * 1000.0
    )
    result["R03AK_usage_per_1000"] = (
        result["R03AK_usage"] / result["population_total"] * 1000.0
    )
    result["R03DC_usage_per_1000"] = (
        result["R03DC_usage"] / result["population_total"] * 1000.0
    )

    population_columns = ["population_total", "population_65plus", "elderly_ratio"]
    derived_columns = [
        "j45_patients_per_1000",
        "R03AK_usage_per_1000",
        "R03DC_usage_per_1000",
    ]
    checks = {
        "rows": len(result),
        "months": result["year_month"].nunique(),
        "duplicate_keys": int(result.duplicated(["year_month", "region"]).sum()),
        "missing_population": int(result[population_columns].isna().sum().sum()),
        "missing_derived": int(result[derived_columns].isna().sum().sum()),
    }
    expected = {
        "rows": 24,
        "months": 24,
        "duplicate_keys": 0,
        "missing_population": 0,
        "missing_derived": 0,
    }
    if checks != expected:
        raise RuntimeError(f"PoC v2 validation failed: {checks}")
    return result, checks


def describe_relationships(frame: pd.DataFrame) -> None:
    raw_columns = ["patient_count", "R03AK_usage", "R03DC_usage"]
    adjusted_columns = [
        "j45_patients_per_1000",
        "R03AK_usage_per_1000",
        "R03DC_usage_per_1000",
    ]
    raw_pearson = frame[raw_columns].corr(method="pearson")
    adjusted_pearson = frame[adjusted_columns].corr(method="pearson")
    raw_spearman = frame[raw_columns].corr(method="spearman")
    adjusted_spearman = frame[adjusted_columns].corr(method="spearman")
    print(
        "CORR R03AK raw/adjusted Pearson:",
        f"{raw_pearson.loc['patient_count', 'R03AK_usage']:.6f}",
        f"{adjusted_pearson.loc['j45_patients_per_1000', 'R03AK_usage_per_1000']:.6f}",
    )
    print(
        "CORR R03DC raw/adjusted Pearson:",
        f"{raw_pearson.loc['patient_count', 'R03DC_usage']:.6f}",
        f"{adjusted_pearson.loc['j45_patients_per_1000', 'R03DC_usage_per_1000']:.6f}",
    )
    print(
        "CORR R03AK raw/adjusted Spearman:",
        f"{raw_spearman.loc['patient_count', 'R03AK_usage']:.6f}",
        f"{adjusted_spearman.loc['j45_patients_per_1000', 'R03AK_usage_per_1000']:.6f}",
    )
    print(
        "CORR R03DC raw/adjusted Spearman:",
        f"{raw_spearman.loc['patient_count', 'R03DC_usage']:.6f}",
        f"{adjusted_spearman.loc['j45_patients_per_1000', 'R03DC_usage_per_1000']:.6f}",
    )


def main() -> int:
    sources = []
    population_frames = []
    for year in ("2024", "2025"):
        matches = sorted(RAW_DIR.glob(f"*DT_1B04006*M*{year}*.zip"))
        if len(matches) != 1:
            raise RuntimeError(f"Expected one KOSIS ZIP for {year}, found {len(matches)}")
        frame, encoding, member_name = read_kosis_zip(matches[0], year)
        population_frames.append(frame)
        sources.append((year, matches[0].name, member_name, encoding))

    population = pd.concat(population_frames, ignore_index=True).sort_values("year_month")
    population_checks = validate_population(population)
    POPULATION_PATH.parent.mkdir(parents=True, exist_ok=True)
    population.to_csv(POPULATION_PATH, index=False, encoding="utf-8-sig")

    poc_v2, poc_checks = build_v2(population)
    POC_V2_PATH.parent.mkdir(parents=True, exist_ok=True)
    poc_v2.to_csv(POC_V2_PATH, index=False, encoding="utf-8-sig")

    print("SOURCES", sources)
    print("POPULATION_VALIDATION", population_checks)
    print("POC_V2_VALIDATION", poc_checks)
    print(
        "POPULATION_MEANS",
        population[["population_total", "population_65plus", "elderly_ratio"]]
        .mean()
        .to_dict(),
    )
    for column in (
        "j45_patients_per_1000",
        "R03AK_usage_per_1000",
        "R03DC_usage_per_1000",
    ):
        print("DERIVED_STATS", column, poc_v2[column].agg(["min", "max", "mean"]).to_dict())
    for column in ("population_total", "population_65plus"):
        change = population[column].pct_change(fill_method=None).abs()
        index = int(change.idxmax())
        print(
            "MAX_ABS_MOM_CHANGE",
            column,
            population.loc[index, "year_month"],
            f"{change.loc[index] * 100:.6f}%",
        )
    describe_relationships(poc_v2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
