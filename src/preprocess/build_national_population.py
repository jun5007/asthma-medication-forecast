from __future__ import annotations

import io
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
REGION_PATH = PROJECT_ROOT / "config" / "region_master_sido.csv"
OUTPUT_PATH = (
    PROJECT_ROOT / "data" / "interim" / "population_sido_monthly_2018_2025.csv"
)
AGE_PATTERN = re.compile(r"^(\d+)세$")


def detect_encoding(raw: bytes) -> str:
    for encoding in ("utf-8-sig", "cp949", "euc-kr"):
        try:
            raw.decode(encoding)
            return encoding
        except UnicodeDecodeError:
            continue
    raise RuntimeError("Unable to decode KOSIS CSV")


def age_number(value: object) -> int | None:
    text = str(value).strip()
    if text == "100세 이상":
        return 100
    match = AGE_PATTERN.fullmatch(text)
    return int(match.group(1)) if match else None


def numeric_population(series: pd.Series, label: str) -> pd.Series:
    values = pd.to_numeric(
        series.astype(str).str.replace(",", "", regex=False), errors="coerce"
    )
    if values.isna().any() or not np.allclose(values, np.round(values)):
        raise RuntimeError(f"Invalid population values in {label}")
    return values.round().astype("int64")


def read_zip(path: Path, code_map: dict[str, tuple[str, str]]) -> tuple[pd.DataFrame, str]:
    with ZipFile(path) as archive:
        members = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if len(members) != 1:
            raise RuntimeError(f"Expected one CSV in {path.name}")
        raw = archive.read(members[0])
    encoding = detect_encoding(raw)
    frame = pd.read_csv(io.BytesIO(raw), encoding=encoding, skiprows=2, dtype=str)
    required = {
        "C행정구역(시군구)별",
        "행정구역(시군구)별",
        "C연령별",
        "연령별",
        "시점",
        "총인구수 (명)",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise RuntimeError(f"Missing KOSIS columns in {path.name}: {sorted(missing)}")
    frame = frame.copy()
    frame["region_code"] = (
        frame["C행정구역(시군구)별"].astype(str).str.strip().str.lstrip("'")
    )
    frame["age_code"] = frame["C연령별"].astype(str).str.strip().str.lstrip("'")
    frame["시점"] = frame["시점"].astype(str).str.strip()
    raw_province_codes = set(
        frame.loc[
            frame["region_code"].str.len().eq(2)
            & frame["region_code"].ne("00")
            & frame["age_code"].eq("000"),
            "region_code",
        ]
    )
    unmapped_codes = raw_province_codes.difference(code_map)
    if unmapped_codes:
        raise RuntimeError(
            f"Unmapped KOSIS province codes in {path.name}: {sorted(unmapped_codes)}"
        )
    province = frame.loc[
        frame["region_code"].isin(code_map)
        & frame["region_code"].str.len().eq(2)
    ].copy()
    province[["region_id", "region"]] = province["region_code"].map(code_map).apply(pd.Series)
    province["region_original"] = province["행정구역(시군구)별"].astype(str).str.strip()
    province["population"] = numeric_population(
        province["총인구수 (명)"], f"{path.name} 총인구수"
    )
    province["age_number"] = province["연령별"].map(age_number)

    totals = province.loc[
        province["age_code"].eq("000") & province["연령별"].eq("계"),
        ["시점", "region_id", "region", "region_original", "population"],
    ].rename(columns={"population": "population_total"})
    if totals.duplicated(["시점", "region_id"]).any():
        raise RuntimeError(f"Duplicate KOSIS province totals in {path.name}")
    source_months = sorted(totals["시점"].unique())
    if len(source_months) != 12 or len({month[:4] for month in source_months}) != 1:
        raise RuntimeError(f"Expected one complete year in {path.name}: {source_months}")
    if len(totals) != 17 * 12:
        raise RuntimeError(
            f"Expected 204 province-month totals in {path.name}, found {len(totals)}"
        )
    if not totals.groupby("시점")["region_id"].nunique().eq(17).all():
        raise RuntimeError(f"Not all 17 regions are present each month in {path.name}")

    detail = province.loc[province["age_number"].notna()].copy()
    age_counts = detail.groupby(["시점", "region_id"])["age_number"].nunique()
    if not age_counts.eq(101).all():
        raise RuntimeError(f"Incomplete KOSIS age detail in {path.name}")
    all_age = detail.groupby(["시점", "region_id"], as_index=False)["population"].sum()
    all_age = all_age.rename(columns={"population": "age_sum"})
    elderly = (
        detail.loc[detail["age_number"].ge(65)]
        .groupby(["시점", "region_id"], as_index=False)["population"]
        .sum()
        .rename(columns={"population": "population_65plus"})
    )
    result = totals.merge(all_age, on=["시점", "region_id"], validate="one_to_one")
    if not result["population_total"].eq(result["age_sum"]).all():
        raise RuntimeError(f"KOSIS ages do not reconcile to totals in {path.name}")
    result = result.merge(elderly, on=["시점", "region_id"], validate="one_to_one")
    result["year_month"] = result["시점"].str[:4] + "-" + result["시점"].str[4:]
    result["elderly_ratio"] = (
        result["population_65plus"] / result["population_total"] * 100.0
    )
    result["source_file"] = path.name
    return result[
        [
            "year_month",
            "region_id",
            "region",
            "region_original",
            "population_total",
            "population_65plus",
            "elderly_ratio",
            "source_file",
        ]
    ], encoding


def main() -> int:
    master = pd.read_csv(REGION_PATH, encoding="utf-8-sig", dtype=str).fillna("")
    code_map: dict[str, tuple[str, str]] = {}
    for row in master.itertuples(index=False):
        for code in (row.kosis_region_code_current, row.kosis_region_code_legacy):
            if code:
                code_map[code] = (row.region_id, row.region_name)
    sources = sorted(RAW_DIR.glob("*DT_1B04006*.zip"))
    if not sources:
        raise FileNotFoundError(f"No KOSIS population ZIPs in {RAW_DIR}")
    if len(sources) != 8:
        raise RuntimeError(f"Expected 8 annual KOSIS ZIPs, found {len(sources)}")

    existing_overlap = None
    if OUTPUT_PATH.exists():
        existing = pd.read_csv(
            OUTPUT_PATH, encoding="utf-8-sig", dtype={"year_month": str, "region_id": str}
        )
        existing_overlap = existing.loc[
            existing["year_month"].between("2024-01", "2025-12"),
            [
                "year_month",
                "region_id",
                "population_total",
                "population_65plus",
                "elderly_ratio",
            ],
        ].sort_values(["year_month", "region_id"], ignore_index=True)
        if len(existing_overlap) != 408:
            raise RuntimeError(
                f"Expected 408 existing 2024-2025 rows, found {len(existing_overlap)}"
            )
    frames = []
    source_info = []
    for path in sources:
        frame, encoding = read_zip(path, code_map)
        frames.append(frame)
        source_info.append((path.name, encoding, frame["year_month"].min(), frame["year_month"].max()))
    result = pd.concat(frames, ignore_index=True).sort_values(
        ["year_month", "region_id"], ignore_index=True
    )
    if result.duplicated(["region_id", "year_month"]).any():
        raise RuntimeError("Overlapping KOSIS population source periods detected")
    if (result["population_total"] <= 0).any():
        raise RuntimeError("Nonpositive population total detected")
    if (result["population_65plus"] > result["population_total"]).any():
        raise RuntimeError("population_65plus exceeds population_total")

    expected_months = pd.period_range("2018-01", "2025-12", freq="M").astype(str)
    checks = {
        "rows": len(result),
        "regions": result["region_id"].nunique(),
        "months": result["year_month"].nunique(),
        "period_start": result["year_month"].min(),
        "period_end": result["year_month"].max(),
        "duplicates": int(result.duplicated(["region_id", "year_month"]).sum()),
        "missing_values": int(
            result[["population_total", "population_65plus", "elderly_ratio"]]
            .isna()
            .sum()
            .sum()
        ),
        "missing_months": len(set(expected_months).difference(result["year_month"])),
    }
    expected_checks = {
        "rows": 1632,
        "regions": 17,
        "months": 96,
        "period_start": "2018-01",
        "period_end": "2025-12",
        "duplicates": 0,
        "missing_values": 0,
        "missing_months": 0,
    }
    if checks != expected_checks:
        raise RuntimeError(f"National population validation failed: {checks}")

    comparison = {"rows": 0, "matches": 0, "mismatches": 0, "max_difference": 0.0}
    if existing_overlap is not None:
        rebuilt_overlap = result.loc[
            result["year_month"].between("2024-01", "2025-12"),
            [
                "year_month",
                "region_id",
                "population_total",
                "population_65plus",
                "elderly_ratio",
            ],
        ].sort_values(["year_month", "region_id"], ignore_index=True)
        merged = existing_overlap.merge(
            rebuilt_overlap,
            on=["year_month", "region_id"],
            suffixes=("_old", "_new"),
            validate="one_to_one",
        )
        differences = []
        row_match = pd.Series(True, index=merged.index)
        for column in ("population_total", "population_65plus", "elderly_ratio"):
            difference = (
                pd.to_numeric(merged[f"{column}_old"])
                - pd.to_numeric(merged[f"{column}_new"])
            ).abs()
            differences.append(difference)
            tolerance = 1e-12 if column == "elderly_ratio" else 0.0
            row_match &= difference.le(tolerance)
        comparison = {
            "rows": len(merged),
            "matches": int(row_match.sum()),
            "mismatches": int((~row_match).sum()),
            "max_difference": float(pd.concat(differences).max()),
        }
        if comparison["rows"] != 408 or comparison["mismatches"] != 0:
            raise RuntimeError(f"2024-2025 population comparison failed: {comparison}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")
    print("Sources:", source_info)
    print("Population validation:", checks)
    print("2024-2025 comparison:", comparison)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
