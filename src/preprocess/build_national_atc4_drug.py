from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import openpyxl
import pandas as pd


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "hira_drug" / "national"
INVENTORY_PATH = (
    PROJECT_ROOT / "data" / "interim" / "hira_drug_national_inventory.csv"
)
REGION_MASTER_PATH = PROJECT_ROOT / "config" / "region_master_sido.csv"
GROUP_CROSSWALK_PATH = (
    PROJECT_ROOT / "config" / "hira_region_group_crosswalk.csv"
)
POC_PATH = PROJECT_ROOT / "data" / "processed" / "j45_chungnam_poc_v4_air.csv"
LONG_PATH = (
    PROJECT_ROOT
    / "data"
    / "interim"
    / "drug_atc4_sido_monthly_2018_2025_long.csv"
)
WIDE_PATH = (
    PROJECT_ROOT
    / "data"
    / "interim"
    / "drug_atc4_sido_monthly_2018_2025_wide.csv"
)

EXPECTED_ATC = {"R03AK", "R03DC"}
EXPECTED_MONTHS = pd.period_range("2018-01", "2025-12", freq="M").astype(str).tolist()
MONTH_RE = re.compile(r"(20\d{2})년\s*(\d{1,2})월")


def is_blank(value: object) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def parse_number(value: object) -> tuple[float | None, bool]:
    """Return numeric value and whether the source cell is unavailable/suppressed."""
    if isinstance(value, bool):
        return None, True
    if isinstance(value, (int, float)):
        numeric = float(value)
        return (numeric, False) if math.isfinite(numeric) else (None, True)
    if is_blank(value) or (isinstance(value, str) and value.strip() == "-"):
        return None, True
    if isinstance(value, str):
        try:
            numeric = float(value.replace(",", "").strip())
            return (numeric, False) if math.isfinite(numeric) else (None, True)
        except ValueError:
            return None, True
    return None, True


def workbook_rows(path: Path) -> tuple[str, list[tuple[object, ...]]]:
    workbook = openpyxl.load_workbook(path, read_only=False, data_only=True)
    try:
        if len(workbook.sheetnames) != 1:
            raise RuntimeError(f"Expected one sheet: {path.name}")
        worksheet = workbook[workbook.sheetnames[0]]
        return worksheet.title, list(worksheet.values)
    finally:
        workbook.close()


def month_columns(rows: list[tuple[object, ...]], filename: str) -> list[tuple[str, int, int]]:
    if len(rows) < 6:
        raise RuntimeError(f"Workbook has too few rows: {filename}")
    header = list(rows[3])
    if header[:4] != ["ATC코드", "ATC코드명", "시도명칭", "시군구명칭"]:
        raise RuntimeError(f"Unexpected header: {filename}")
    period_row = list(rows[2])
    columns: list[tuple[str, int, int]] = []
    for column_index in range(4, len(period_row)):
        value = period_row[column_index]
        if not isinstance(value, str):
            continue
        matched = MONTH_RE.search(value)
        if not matched:
            continue
        year_month = f"{matched.group(1)}-{int(matched.group(2)):02d}"
        if column_index + 1 >= len(header):
            raise RuntimeError(f"Missing cost column: {filename} {year_month}")
        if header[column_index] != "수량" or header[column_index + 1] != "금액":
            raise RuntimeError(f"Unexpected metric columns: {filename} {year_month}")
        columns.append((year_month, column_index, column_index + 1))
    months = [item[0] for item in columns]
    if sorted(months) != EXPECTED_MONTHS or len(months) != 96:
        raise RuntimeError(f"Invalid month coverage: {filename}")
    return columns


def detail_values(
    rows: list[tuple[object, ...]], usage_column: int, cost_column: int
) -> tuple[float, float, bool, int]:
    usage_values: list[float] = []
    cost_values: list[float] = []
    suppressed = 0
    for row in rows:
        usage, usage_missing = parse_number(row[usage_column])
        cost, cost_missing = parse_number(row[cost_column])
        suppressed += int(usage_missing) + int(cost_missing)
        if usage is not None:
            usage_values.append(usage)
        if cost is not None:
            cost_values.append(cost)
    return sum(usage_values), sum(cost_values), suppressed == 0, suppressed


def validate_sources(
    inventory: pd.DataFrame,
    region_master: pd.DataFrame,
    group_crosswalk: pd.DataFrame,
) -> dict[str, object]:
    actual_files = sorted(path.name for path in RAW_DIR.glob("*.xlsx"))
    inventory_files = sorted(inventory["filename"].tolist())
    if actual_files != inventory_files:
        raise RuntimeError("Inventory and national XLSX filenames do not match")
    if len(actual_files) != 32 or inventory["atc4"].value_counts().to_dict() != {
        "R03AK": 16,
        "R03DC": 16,
    }:
        raise RuntimeError("Expected 16 source files for each ATC4")
    if set(inventory["validation_status"]) != {"VALIDATED"}:
        raise RuntimeError("Inventory contains a non-validated source")

    region_ids = set(region_master["region_id"])
    combinations: list[tuple[str, str]] = []
    for row in inventory.itertuples(index=False):
        if bool(row.is_group_file):
            covered = sorted(
                group_crosswalk.loc[
                    group_crosswalk["source_region_group"].eq(row.source_region_group),
                    "region_id",
                ].unique()
            )
            if covered != ["KR-29", "KR-46"]:
                raise RuntimeError("The Gwangju-Jeonnam crosswalk must cover KR-29 and KR-46")
            combinations.extend((row.atc4, region_id) for region_id in covered)
        else:
            combinations.append((row.atc4, row.region_id))

    expected = {(atc4, region_id) for atc4 in EXPECTED_ATC for region_id in region_ids}
    combination_set = set(combinations)
    duplicates = sorted(
        combination for combination in combination_set if combinations.count(combination) > 1
    )
    missing = sorted(expected - combination_set)
    extra = sorted(combination_set - expected)
    if duplicates or missing or extra or len(combination_set) != 34:
        raise RuntimeError(
            f"Region-ATC source validation failed: duplicates={duplicates}, "
            f"missing={missing}, extra={extra}"
        )
    return {
        "xlsx": len(actual_files),
        "R03AK": int(inventory["atc4"].eq("R03AK").sum()),
        "R03DC": int(inventory["atc4"].eq("R03DC").sum()),
        "group_files": int(inventory["is_group_file"].sum()),
        "region_atc_combinations": len(combination_set),
        "missing": len(missing),
        "duplicates": len(duplicates),
    }


def build_long() -> tuple[pd.DataFrame, dict[str, object]]:
    inventory = pd.read_csv(
        INVENTORY_PATH,
        encoding="utf-8-sig",
        dtype=str,
        keep_default_na=False,
    )
    inventory["is_group_file"] = inventory["is_group_file"].str.lower().eq("true")
    region_master = pd.read_csv(REGION_MASTER_PATH, encoding="utf-8-sig", dtype=str)
    group_crosswalk = pd.read_csv(
        GROUP_CROSSWALK_PATH, encoding="utf-8-sig", dtype=str
    )
    if region_master["region_id"].nunique() != 17:
        raise RuntimeError("Region master must contain 17 unique regions")
    if group_crosswalk["source_sggu"].duplicated().any() or len(group_crosswalk) != 27:
        raise RuntimeError("Group crosswalk must contain 27 unique city/county rows")
    source_checks = validate_sources(inventory, region_master, group_crosswalk)
    master_by_id = region_master.set_index("region_id")

    output_rows: list[dict[str, object]] = []
    group_audit: dict[str, dict[str, object]] = {}
    for inventory_row in inventory.sort_values(["atc4", "filename"]).itertuples(index=False):
        path = RAW_DIR / inventory_row.filename
        _, rows = workbook_rows(path)
        columns = month_columns(rows, inventory_row.filename)
        total_row = rows[4]
        detail_rows = rows[5:]
        atc_values = {str(row[0]).strip() for row in detail_rows if not is_blank(row[0])}
        atc_names = {str(row[1]).strip() for row in detail_rows if not is_blank(row[1])}
        sido_values = {str(row[2]).strip() for row in detail_rows if not is_blank(row[2])}
        if atc_values != {inventory_row.atc4} or len(atc_names) != 1:
            raise RuntimeError(f"ATC4 mismatch: {inventory_row.filename}")
        atc4_name = next(iter(atc_names))

        if inventory_row.is_group_file:
            if sido_values != {"광주전남"} or str(total_row[0]).strip() != "계":
                raise RuntimeError(f"Invalid grouped workbook: {inventory_row.filename}")
            mapped_names = set(group_crosswalk["source_sggu"])
            actual_names = {str(row[3]).strip() for row in detail_rows}
            if actual_names != mapped_names:
                raise RuntimeError(f"Grouped city/county mapping mismatch: {inventory_row.filename}")
            lookup = group_crosswalk.set_index("source_sggu")
            grouped_rows: dict[str, list[tuple[object, ...]]] = {"KR-29": [], "KR-46": []}
            for detail_row in detail_rows:
                source_sggu = str(detail_row[3]).strip()
                grouped_rows[lookup.loc[source_sggu, "region_id"]].append(detail_row)
            if len(grouped_rows["KR-29"]) != 5 or len(grouped_rows["KR-46"]) != 22:
                raise RuntimeError("Expected 5 Gwangju and 22 Jeonnam city/county rows")

            group_month_audit: list[dict[str, object]] = []
            for year_month, usage_column, cost_column in columns:
                combined_usage, combined_cost, combined_complete, combined_suppressed = (
                    detail_values(detail_rows, usage_column, cost_column)
                )
                total_usage, total_usage_missing = parse_number(total_row[usage_column])
                total_cost, total_cost_missing = parse_number(total_row[cost_column])
                group_month_audit.append(
                    {
                        "year_month": year_month,
                        "usage_delta": (
                            total_usage - combined_usage
                            if combined_complete and total_usage is not None
                            else None
                        ),
                        "cost_delta": (
                            total_cost - combined_cost
                            if combined_complete and total_cost is not None
                            else None
                        ),
                        "complete": (
                            combined_complete
                            and not total_usage_missing
                            and not total_cost_missing
                        ),
                        "suppressed": combined_suppressed,
                    }
                )
                for region_id, selected_rows in grouped_rows.items():
                    usage_sum, cost_sum, complete, suppressed = detail_values(
                        selected_rows, usage_column, cost_column
                    )
                    output_rows.append(
                        {
                            "year_month": year_month,
                            "region_id": region_id,
                            "region": master_by_id.loc[region_id, "region_name"],
                            "atc4": inventory_row.atc4,
                            "atc4_name": atc4_name,
                            "drug_usage": usage_sum,
                            "drug_cost": cost_sum,
                            "detail_usage_sum": usage_sum,
                            "detail_cost_sum": cost_sum,
                            "usage_audit_delta": None,
                            "cost_audit_delta": None,
                            "detail_complete": complete,
                            "suppressed_cell_count": suppressed,
                            "source_filename": inventory_row.filename,
                            "source_region_group": inventory_row.source_region_group,
                        }
                    )
            complete_audit = [item for item in group_month_audit if item["complete"]]
            group_audit[inventory_row.atc4] = {
                "months": len(group_month_audit),
                "complete_months": len(complete_audit),
                "suppressed_cells": sum(item["suppressed"] for item in group_month_audit),
                "max_abs_usage_delta": max(
                    (abs(item["usage_delta"]) for item in complete_audit), default=None
                ),
                "max_abs_cost_delta": max(
                    (abs(item["cost_delta"]) for item in complete_audit), default=None
                ),
            }
            continue

        if len(sido_values) != 1 or sido_values != {inventory_row.source_region_group}:
            raise RuntimeError(f"Internal region mismatch: {inventory_row.filename}")
        master_row = master_by_id.loc[inventory_row.region_id]
        if master_row["region_name_hira"] != inventory_row.source_region_group:
            raise RuntimeError(f"Region master mismatch: {inventory_row.filename}")
        if str(total_row[0]).strip() != "계":
            raise RuntimeError(f"Official total row not found: {inventory_row.filename}")
        for year_month, usage_column, cost_column in columns:
            drug_usage, usage_missing = parse_number(total_row[usage_column])
            drug_cost, cost_missing = parse_number(total_row[cost_column])
            detail_usage, detail_cost, detail_complete, suppressed = detail_values(
                detail_rows, usage_column, cost_column
            )
            complete = detail_complete and not usage_missing and not cost_missing
            output_rows.append(
                {
                    "year_month": year_month,
                    "region_id": inventory_row.region_id,
                    "region": master_row["region_name"],
                    "atc4": inventory_row.atc4,
                    "atc4_name": atc4_name,
                    "drug_usage": drug_usage,
                    "drug_cost": drug_cost,
                    "detail_usage_sum": detail_usage,
                    "detail_cost_sum": detail_cost,
                    "usage_audit_delta": (
                        drug_usage - detail_usage if complete and drug_usage is not None else None
                    ),
                    "cost_audit_delta": (
                        drug_cost - detail_cost if complete and drug_cost is not None else None
                    ),
                    "detail_complete": complete,
                    "suppressed_cell_count": suppressed,
                    "source_filename": inventory_row.filename,
                    "source_region_group": inventory_row.source_region_group,
                }
            )

    long = pd.DataFrame(output_rows).sort_values(
        ["year_month", "region_id", "atc4"]
    ).reset_index(drop=True)
    key = ["year_month", "region_id", "atc4"]
    expected_checks = {
        "rows": 3264,
        "regions": 17,
        "months": 96,
        "atc4": 2,
        "duplicates": 0,
        "R03AK_coverage": 1632,
        "R03DC_coverage": 1632,
    }
    checks = {
        "rows": len(long),
        "regions": long["region_id"].nunique(),
        "months": long["year_month"].nunique(),
        "atc4": long["atc4"].nunique(),
        "duplicates": int(long.duplicated(key).sum()),
        "R03AK_coverage": int(long["atc4"].eq("R03AK").sum()),
        "R03DC_coverage": int(long["atc4"].eq("R03DC").sum()),
    }
    if checks != expected_checks:
        raise RuntimeError(f"Long validation failed: {checks}")
    if set(long["year_month"]) != set(EXPECTED_MONTHS):
        raise RuntimeError("Long month coverage is incomplete")
    if long[["drug_usage", "drug_cost"]].isna().any().any():
        raise RuntimeError("Long contains missing primary drug values")

    quality = {
        "usage_missing": int(long["drug_usage"].isna().sum()),
        "cost_missing": int(long["drug_cost"].isna().sum()),
        "usage_zero": int(long["drug_usage"].eq(0).sum()),
        "cost_zero": int(long["drug_cost"].eq(0).sum()),
        "usage_negative": int(long["drug_usage"].lt(0).sum()),
        "cost_negative": int(long["drug_cost"].lt(0).sum()),
        "detail_incomplete": int((~long["detail_complete"]).sum()),
        "suppressed_cells": int(long["suppressed_cell_count"].sum()),
        "max_abs_usage_audit_delta": float(
            long["usage_audit_delta"].abs().max()
        ),
        "max_abs_cost_audit_delta": float(long["cost_audit_delta"].abs().max()),
    }
    summary = {
        "sources": source_checks,
        "long": checks,
        "quality": quality,
        "group_audit": group_audit,
    }
    return long, summary


def build_wide(long: pd.DataFrame) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for atc4 in sorted(EXPECTED_ATC):
        part = long.loc[
            long["atc4"].eq(atc4),
            [
                "year_month",
                "region_id",
                "region",
                "drug_usage",
                "drug_cost",
                "detail_complete",
                "suppressed_cell_count",
            ],
        ].rename(
            columns={
                "drug_usage": f"{atc4}_usage",
                "drug_cost": f"{atc4}_cost",
                "detail_complete": f"{atc4}_detail_complete",
                "suppressed_cell_count": f"{atc4}_suppressed_cells",
            }
        )
        parts.append(part)
    key = ["year_month", "region_id", "region"]
    wide = parts[0].merge(parts[1], on=key, how="outer", validate="one_to_one")
    wide = wide.sort_values(["year_month", "region_id"]).reset_index(drop=True)
    if len(wide) != 1632 or wide.duplicated(["year_month", "region_id"]).any():
        raise RuntimeError("Wide row or duplicate validation failed")
    if wide[["R03AK_usage", "R03AK_cost", "R03DC_usage", "R03DC_cost"]].isna().any().any():
        raise RuntimeError("Wide contains missing primary drug values")
    return wide


def poc_crosscheck(wide: pd.DataFrame) -> dict[str, dict[str, object]]:
    poc = pd.read_csv(POC_PATH, encoding="utf-8-sig", dtype={"year_month": str})
    target = wide.loc[
        wide["region_id"].eq("KR-44")
        & wide["year_month"].between("2024-01", "2025-12")
    ]
    comparison = poc.merge(target, on="year_month", how="inner", validate="one_to_one")
    if len(comparison) != 24:
        raise RuntimeError("Chungnam PoC comparison must contain 24 months")
    result: dict[str, dict[str, object]] = {}
    for atc4 in sorted(EXPECTED_ATC):
        usage_delta = comparison[f"{atc4}_usage_y"] - comparison[f"{atc4}_usage_x"]
        cost_delta = comparison[f"{atc4}_cost_y"] - comparison[f"{atc4}_cost_x"]
        result[atc4] = {
            "months": len(comparison),
            "exact_usage": int(usage_delta.eq(0).sum()),
            "plus_minus_1_usage": int(usage_delta.abs().eq(1).sum()),
            "over_1_usage": int(usage_delta.abs().gt(1).sum()),
            "cost_mismatch": int(cost_delta.ne(0).sum()),
            "max_abs_usage_delta": float(usage_delta.abs().max()),
            "max_abs_cost_delta": float(cost_delta.abs().max()),
        }
        if result[atc4]["cost_mismatch"]:
            raise RuntimeError(f"Chungnam PoC cost crosscheck failed: {result}")
    return result


def main() -> int:
    long, summary = build_long()
    wide = build_wide(long)
    summary["wide"] = {
        "rows": len(wide),
        "missing_primary": int(
            wide[["R03AK_usage", "R03AK_cost", "R03DC_usage", "R03DC_cost"]]
            .isna()
            .sum()
            .sum()
        ),
        "duplicates": int(wide.duplicated(["year_month", "region_id"]).sum()),
    }
    summary["poc_crosscheck"] = poc_crosscheck(wide)
    LONG_PATH.parent.mkdir(parents=True, exist_ok=True)
    long.to_csv(LONG_PATH, index=False, encoding="utf-8-sig")
    wide.to_csv(WIDE_PATH, index=False, encoding="utf-8-sig")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
