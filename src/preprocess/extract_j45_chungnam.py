from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOURCE_DIR = PROJECT_ROOT / "data" / "raw" / "hira_disease"
OUTPUT_PATH = PROJECT_ROOT / "data" / "interim" / "j45_chungnam_monthly_2024_2025.csv"
MONTH_PATTERN = re.compile(r"^(20\d{2})년\s*(\d{1,2})월$")


def source_path() -> Path:
    files = sorted(SOURCE_DIR.glob("*.xlsx"))
    if len(files) != 1:
        raise RuntimeError(f"Expected one J45 workbook in {SOURCE_DIR}, found {len(files)}")
    return files[0]


def extract() -> pd.DataFrame:
    workbook = load_workbook(source_path(), read_only=True, data_only=True)
    if len(workbook.sheetnames) != 1:
        raise RuntimeError("Expected a single worksheet in the J45 workbook")
    sheet = workbook[workbook.sheetnames[0]]

    target_row = None
    for row in range(5, sheet.max_row + 1):
        if (
            str(sheet.cell(row, 1).value).strip() == "J45"
            and str(sheet.cell(row, 2).value).strip() == "충남"
        ):
            target_row = row
            break
    if target_row is None:
        raise RuntimeError("J45 / 충남 row was not found")

    records: list[dict[str, object]] = []
    for col in range(3, sheet.max_column + 1):
        month_value = sheet.cell(3, col).value
        metric = str(sheet.cell(4, col).value or "").strip()
        if not month_value or metric != "환자수":
            continue
        match = MONTH_PATTERN.match(str(month_value).strip())
        if not match:
            raise RuntimeError(f"Unexpected month label: {month_value!r}")
        year_month = f"{match.group(1)}-{int(match.group(2)):02d}"
        value = sheet.cell(target_row, col).value
        patient_count = pd.NA if value is None else int(value)
        records.append(
            {
                "year_month": year_month,
                "region": "충청남도",
                "disease_code": "J45",
                "patient_count": patient_count,
            }
        )

    frame = pd.DataFrame.from_records(records).sort_values("year_month")
    expected = pd.period_range("2024-01", "2025-12", freq="M").astype(str).tolist()
    if frame["year_month"].tolist() != expected:
        raise RuntimeError("J45 month coverage is not exactly 2024-01 through 2025-12")
    if frame["patient_count"].isna().any():
        raise RuntimeError("J45 patient_count contains missing values")
    frame["patient_count"] = frame["patient_count"].astype("Int64")
    return frame


def main() -> int:
    frame = extract()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")
    print(f"J45 rows: {len(frame)}")
    print(f"Period: {frame['year_month'].min()} to {frame['year_month'].max()}")
    print(f"Missing patient_count: {int(frame['patient_count'].isna().sum())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
