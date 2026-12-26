from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "hira_disease"
REGION_PATH = PROJECT_ROOT / "config" / "region_master_sido.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "interim" / "j45_sido_monthly_2018_2025.csv"
POC_V4_PATH = PROJECT_ROOT / "data" / "processed" / "j45_chungnam_poc_v4_air.csv"

MONTH_PATTERN = re.compile(r"^(20\d{2})년\s*(\d{1,2})월$")
METRICS = {
    "환자수": "patient_count",
    "내원일수": "visit_days",
    "청구건수": "claim_count",
    "요양급여비용총액": "total_cost",
    "보험자부담금": "insurer_cost",
}


def numeric_or_missing(value: object) -> int | pd._libs.missing.NAType:
    if value is None or str(value).strip() in {"", "-", "...", "*"}:
        return pd.NA
    number = float(str(value).replace(",", ""))
    if not number.is_integer():
        raise RuntimeError(f"Expected integer HIRA value, found {value!r}")
    return int(number)


def column_specifications(rows: list[tuple[object, ...]]) -> list[tuple[int, str, str]]:
    current_month = ""
    specifications: list[tuple[int, str, str]] = []
    for index in range(2, len(rows[3])):
        raw_month = rows[2][index]
        if raw_month not in (None, ""):
            match = MONTH_PATTERN.fullmatch(str(raw_month).strip())
            if not match:
                raise RuntimeError(f"Unexpected HIRA month label: {raw_month!r}")
            current_month = f"{match.group(1)}-{int(match.group(2)):02d}"
        metric = str(rows[3][index] or "").strip()
        if metric in METRICS:
            if not current_month:
                raise RuntimeError("Metric column found before a month header")
            specifications.append((index, current_month, METRICS[metric]))
    return specifications


def read_workbook(path: Path, hira_map: dict[str, tuple[str, str]]) -> pd.DataFrame:
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        if len(workbook.sheetnames) != 1:
            raise RuntimeError(f"Expected one worksheet in {path.name}")
        sheet = workbook[workbook.sheetnames[0]]
        rows = list(sheet.iter_rows(values_only=True))
        if len(rows) < 5:
            raise RuntimeError(f"Unexpected worksheet structure in {path.name}")
        specifications = column_specifications(rows)
        records: list[dict[str, object]] = []
        seen_regions: set[str] = set()
        for row_values in rows[4:]:
            disease_code = str(row_values[0] or "").strip()
            region_original = str(row_values[1] or "").strip()
            if disease_code != "J45" or region_original == "계":
                continue
            if region_original not in hira_map:
                raise RuntimeError(
                    f"Unmapped HIRA region {region_original!r} in {path.name}"
                )
            seen_regions.add(region_original)
            region_id, region = hira_map[region_original]
            rows_by_month: dict[str, dict[str, object]] = {}
            for index, year_month, output_column in specifications:
                record = rows_by_month.setdefault(
                    year_month,
                    {
                        "year_month": year_month,
                        "region_id": region_id,
                        "region": region,
                        "region_original": region_original,
                        "disease_code": "J45",
                        "source_file": path.name,
                    },
                )
                record[output_column] = numeric_or_missing(row_values[index])
            records.extend(rows_by_month.values())
        if seen_regions != set(hira_map):
            raise RuntimeError(
                f"HIRA region coverage mismatch in {path.name}: {sorted(seen_regions)}"
            )
        return pd.DataFrame.from_records(records)
    finally:
        workbook.close()


def validate(frame: pd.DataFrame) -> dict[str, int]:
    expected_months = set(pd.period_range("2018-01", "2025-12", freq="M").astype(str))
    actual_months = set(frame["year_month"])
    checks = {
        "rows": len(frame),
        "regions": frame["region_id"].nunique(),
        "months": frame["year_month"].nunique(),
        "duplicates": int(frame.duplicated(["region_id", "year_month"]).sum()),
        "missing_months": len(expected_months - actual_months),
        "missing_patient_count": int(frame["patient_count"].isna().sum()),
        "zero_patient_count": int(frame["patient_count"].eq(0).sum()),
    }
    expected_fixed = {
        "rows": 1632,
        "regions": 17,
        "months": 96,
        "duplicates": 0,
        "missing_months": 0,
    }
    for key, value in expected_fixed.items():
        if checks[key] != value:
            raise RuntimeError(f"J45 validation failed: {checks}")
    return checks


def crosscheck_chungnam(frame: pd.DataFrame) -> dict[str, float | int]:
    poc = pd.read_csv(POC_V4_PATH, encoding="utf-8-sig", dtype={"year_month": str})
    national = frame.loc[
        frame["region"].eq("충청남도")
        & frame["year_month"].between("2024-01", "2025-12"),
        ["year_month", "patient_count"],
    ].rename(columns={"patient_count": "national_patient_count"})
    comparison = poc[["year_month", "patient_count"]].merge(
        national, on="year_month", how="inner", validate="one_to_one"
    )
    difference = (
        pd.to_numeric(comparison["patient_count"], errors="coerce")
        - pd.to_numeric(comparison["national_patient_count"], errors="coerce")
    ).abs()
    return {
        "months": len(comparison),
        "matches": int(difference.eq(0).sum()),
        "mismatches": int(difference.ne(0).sum()),
        "max_difference": float(difference.max()) if len(difference) else float("nan"),
    }


def main() -> int:
    master = pd.read_csv(REGION_PATH, encoding="utf-8-sig", dtype=str)
    hira_map = {
        row.region_name_hira: (row.region_id, row.region_name)
        for row in master.itertuples(index=False)
    }
    sources = sorted(RAW_DIR.glob("*.xlsx"))
    if not sources:
        raise FileNotFoundError(f"No HIRA XLSX files in {RAW_DIR}")
    frames = [read_workbook(path, hira_map) for path in sources]
    frame = pd.concat(frames, ignore_index=True)
    if frame.duplicated(["region_id", "year_month"]).any():
        duplicates = frame.loc[
            frame.duplicated(["region_id", "year_month"], keep=False),
            ["region_id", "year_month", "source_file"],
        ]
        raise RuntimeError(f"Overlapping HIRA sources detected: {duplicates.head().to_dict('records')}")
    metric_columns = list(METRICS.values())
    for column in metric_columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce").astype("Int64")
    frame = frame[
        [
            "year_month",
            "region_id",
            "region",
            "region_original",
            "disease_code",
            "patient_count",
            "visit_days",
            "claim_count",
            "total_cost",
            "insurer_cost",
            "source_file",
        ]
    ].sort_values(["year_month", "region_id"], ignore_index=True)
    checks = validate(frame)
    comparison = crosscheck_chungnam(frame)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")
    print("Sources:", [path.name for path in sources])
    print("J45 validation:", checks)
    print("Chungnam crosscheck:", comparison)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
