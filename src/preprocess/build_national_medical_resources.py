from __future__ import annotations

import io
import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from lxml import etree as LET


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOURCE_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "hospital"
    / "kosis"
    / "kosis_medical_institutions_sido_2018_2025.xlsx"
)
REGION_MASTER_PATH = PROJECT_ROOT / "config" / "region_master_sido.csv"
QUARTERLY_PATH = (
    PROJECT_ROOT / "data" / "interim" / "medical_resources_sido_quarterly_2018_2025.csv"
)
MONTHLY_PATH = (
    PROJECT_ROOT / "data" / "interim" / "medical_resources_sido_monthly_2018_2025.csv"
)
CROSSCHECK_PATH = (
    PROJECT_ROOT / "data" / "interim" / "medical_resources_hira_crosscheck_2021_2025.csv"
)

SHEET_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
EXPECTED_QUARTERS = [f"{year}.{quarter}/4" for year in range(2018, 2026) for quarter in range(1, 5)]
CORE_COLUMNS = [
    "medical_provider_count",
    "tertiary_hospital_count",
    "general_hospital_count",
    "hospital_count",
    "clinic_count",
    "pharmacy_count",
]
CATEGORY_MAP = {
    "상급종합병원": "tertiary_hospital_count",
    "종합병원": "general_hospital_count",
    "병원": "hospital_count",
    "요양병원": "long_term_care_hospital_count",
    "정신병원": "psychiatric_hospital_count",
    "의원": "clinic_count",
    "치과병원": "dental_hospital_count",
    "치과의원": "dental_clinic_count",
    "조산원": "midwifery_count",
    "한방병원": "oriental_hospital_count",
    "한의원": "oriental_clinic_count",
    "보건의료원": "public_health_medical_center_count",
    "보건소": "public_health_center_count",
    "보건지소": "public_health_subcenter_count",
    "보건진료소": "public_health_post_count",
}
COUNT_COLUMNS = list(CATEGORY_MAP.values())
PUBLIC_HEALTH_COLUMNS = [
    "public_health_medical_center_count",
    "public_health_center_count",
    "public_health_subcenter_count",
    "public_health_post_count",
]
HIRA_COMPARE = {
    "상급종합병원": "tertiary_hospital_count",
    "종합병원": "general_hospital_count",
    "병원": "hospital_count",
    "의원": "clinic_count",
    "약국": "pharmacy_count",
}


def column_index(reference: str) -> int:
    matched = re.match(r"[A-Z]+", reference)
    if not matched:
        raise RuntimeError(f"Invalid cell reference: {reference}")
    result = 0
    for character in matched.group(0):
        result = result * 26 + ord(character) - ord("A") + 1
    return result - 1


def shared_strings(archive: zipfile.ZipFile) -> list[str]:
    name = "xl/sharedStrings.xml"
    if name not in archive.namelist():
        return []
    root = LET.fromstring(archive.read(name))
    return [
        "".join(node.text or "" for node in item.iter(f"{{{SHEET_NS}}}t"))
        for item in root.findall(f"{{{SHEET_NS}}}si")
    ]


def read_sheet_rows(path: Path, sheet_index: int) -> list[tuple[object, ...]]:
    with zipfile.ZipFile(path) as archive:
        strings = shared_strings(archive)
        sheets = sorted(
            name
            for name in archive.namelist()
            if name.startswith("xl/worksheets/sheet") and name.endswith(".xml")
        )
        if sheet_index >= len(sheets):
            raise RuntimeError(f"Missing worksheet index {sheet_index}")
        rows: list[tuple[object, ...]] = []
        with archive.open(sheets[sheet_index]) as stream:
            context = LET.iterparse(
                stream, events=("end",), tag=f"{{{SHEET_NS}}}row", huge_tree=True
            )
            for _, row in context:
                values: dict[int, object] = {}
                for cell in row.findall(f"{{{SHEET_NS}}}c"):
                    value_node = cell.find(f"{{{SHEET_NS}}}v")
                    if value_node is None or value_node.text is None:
                        value: object = None
                    elif cell.attrib.get("t") == "s":
                        value = strings[int(value_node.text)]
                    else:
                        numeric = float(value_node.text)
                        value = int(numeric) if numeric.is_integer() else numeric
                    values[column_index(cell.attrib.get("r", ""))] = value
                width = max(values, default=-1) + 1
                rows.append(tuple(values.get(index) for index in range(width)))
                row.clear()
                while row.getprevious() is not None:
                    del row.getparent()[0]
    return rows


def build_region_lookup() -> tuple[pd.DataFrame, dict[str, tuple[str, str]]]:
    master = pd.read_csv(REGION_MASTER_PATH, encoding="utf-8-sig", dtype=str).fillna("")
    lookup: dict[str, tuple[str, str]] = {}
    for row in master.itertuples(index=False):
        names = {row.region_name, row.region_name_kosis, row.region_name_hira}
        names.update(item.strip() for item in row.region_aliases.split("|") if item.strip())
        for name in names:
            if name:
                lookup[name] = (row.region_id, row.region_name)
    return master, lookup


def parse_quarter(value: object) -> tuple[int, int, str]:
    text = str(value or "").strip()
    matched = re.fullmatch(r"(20\d{2})\.(\d)/4", text)
    if not matched:
        raise RuntimeError(f"Unexpected quarter label: {text!r}")
    return int(matched.group(1)), int(matched.group(2)), text


def parse_source() -> tuple[pd.DataFrame, dict[str, object]]:
    rows = read_sheet_rows(SOURCE_PATH, 0)
    meta_rows = read_sheet_rows(SOURCE_PATH, 1)
    if len(rows) != 21 or max(map(len, rows)) != 533:
        raise RuntimeError(f"Unexpected KOSIS sheet dimensions: {len(rows)} x {max(map(len, rows))}")
    header_start = next(
        index for index, row in enumerate(rows) if row and str(row[0] or "").startswith("시도별")
    )
    if header_start + 2 >= len(rows):
        raise RuntimeError("KOSIS three-row header was not found")
    h_quarter, h_group, h_category = rows[header_start : header_start + 3]
    width = max(len(h_quarter), len(h_group), len(h_category))
    quarter_values: list[object] = []
    current_quarter: object = None
    for column in range(width):
        value = h_quarter[column] if column < len(h_quarter) else None
        if value is not None:
            current_quarter = value
        quarter_values.append(current_quarter)
    quarter_labels = []
    for value in quarter_values[1:]:
        text = str(value or "").strip()
        if text and text not in quarter_labels:
            quarter_labels.append(text)
    if quarter_labels != EXPECTED_QUARTERS:
        raise RuntimeError(f"Quarter coverage mismatch: {quarter_labels}")

    master, region_lookup = build_region_lookup()
    records: dict[tuple[str, str], dict[str, object]] = {}
    mapping_failures: list[str] = []
    for source_row in rows[header_start + 3 :]:
        raw_region = str(source_row[0] or "").strip()
        if raw_region == "계":
            continue
        if raw_region not in region_lookup:
            mapping_failures.append(raw_region)
            continue
        region_id, region = region_lookup[raw_region]
        for column in range(1, width):
            quarter_label = quarter_values[column]
            if quarter_label is None:
                continue
            year, quarter, quarter_label = parse_quarter(quarter_label)
            group = str(h_group[column] or "").strip()
            category = str(h_category[column] or "").strip()
            value = source_row[column] if column < len(source_row) else None
            if value is None or (isinstance(value, str) and not value.strip()):
                numeric = np.nan
            else:
                numeric = float(value)
                if numeric < 0 or not numeric.is_integer():
                    raise RuntimeError(
                        f"Invalid institution count: {raw_region}, {quarter_label}, {group}, {category}, {value}"
                    )
                numeric = int(numeric)
            key = (region_id, quarter_label)
            record = records.setdefault(
                key,
                {
                    "year": year,
                    "quarter": quarter,
                    "quarter_label": quarter_label,
                    "region_id": region_id,
                    "region": region,
                    "region_original_kosis": raw_region,
                },
            )
            if group == "계" and category == "소계":
                record["institution_total_including_pharmacy"] = numeric
            elif group == "약국" and category == "소계":
                record["pharmacy_count"] = numeric
            elif category in CATEGORY_MAP:
                record[CATEGORY_MAP[category]] = numeric
            else:
                raise RuntimeError(f"Unknown KOSIS category: {group}/{category}")
    if mapping_failures:
        raise RuntimeError(f"Region mapping failures: {sorted(set(mapping_failures))}")

    expected_keys = len(master) * len(EXPECTED_QUARTERS)
    if len(records) != expected_keys:
        raise RuntimeError(f"Expected {expected_keys} region-quarter records, found {len(records)}")
    quarterly = pd.DataFrame(records.values())
    for column in COUNT_COLUMNS:
        if column not in quarterly:
            quarterly[column] = np.nan
    quarterly["public_health_institution_count"] = quarterly[PUBLIC_HEALTH_COLUMNS].sum(
        axis=1, min_count=len(PUBLIC_HEALTH_COLUMNS)
    )
    quarterly["medical_provider_count"] = (
        quarterly["institution_total_including_pharmacy"] - quarterly["pharmacy_count"]
    )
    detail_for_check = [column for column in COUNT_COLUMNS if column != "psychiatric_hospital_count"]
    detail_sum = quarterly[detail_for_check].sum(axis=1, min_count=len(detail_for_check))
    psychiatric_available = quarterly["psychiatric_hospital_count"].notna()
    detail_sum.loc[psychiatric_available] += quarterly.loc[
        psychiatric_available, "psychiatric_hospital_count"
    ]
    if not quarterly["medical_provider_count"].eq(detail_sum).all():
        mismatch = quarterly.loc[
            ~quarterly["medical_provider_count"].eq(detail_sum),
            ["region_id", "quarter_label", "medical_provider_count"],
        ]
        raise RuntimeError(f"Provider total does not reconcile with detail: {mismatch.head().to_dict('records')}")

    quarterly["unit"] = "개소"
    quarterly["source_table_id"] = "DT_MIRE01"
    quarterly["source_table_name"] = "시도별 종별 요양기관 현황"
    quarterly["source_file"] = SOURCE_PATH.name
    quarterly["temporal_grain"] = "quarter"
    quarterly = quarterly.sort_values(["year", "quarter", "region_id"]).reset_index(drop=True)
    if len(quarterly) != 544 or quarterly.duplicated(["region_id", "year", "quarter"]).any():
        raise RuntimeError("Quarterly medical-resource panel validation failed")
    for column in CORE_COLUMNS:
        if quarterly[column].isna().any():
            raise RuntimeError(f"Core medical-resource variable has missing values: {column}")
    if not quarterly.loc[quarterly["year"].lt(2021), "psychiatric_hospital_count"].isna().all():
        raise RuntimeError("Psychiatric hospital values must be structurally unavailable before 2021")

    meta = {str(row[0] or "").strip(): row[1] if len(row) > 1 else None for row in meta_rows}
    info = {
        "sheet_rows": len(rows),
        "sheet_columns": width,
        "header_start_excel_row": header_start + 1,
        "region_source_rows_excluding_total": 17,
        "quarter_count": len(quarter_labels),
        "category_count_pre_2021": 16,
        "category_count_from_2021": 17,
        "unit": meta.get("○ 단위", "개소"),
        "source": meta.get("○ 출처", ""),
        "period": meta.get("○ 조회기간", ""),
    }
    return quarterly, info


def expand_monthly(quarterly: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for record in quarterly.to_dict(orient="records"):
        quarter = int(record["quarter"])
        for month in range((quarter - 1) * 3 + 1, quarter * 3 + 1):
            item = dict(record)
            item["month"] = month
            item["year_month"] = f"{int(record['year'])}-{month:02d}"
            item["temporal_grain"] = "quarter_value_repeated_for_three_months"
            item["monthly_assignment_rule"] = f"{quarter}/4분기 값을 {month}월에 연결"
            rows.append(item)
    monthly = pd.DataFrame(rows).sort_values(["year_month", "region_id"]).reset_index(drop=True)
    if len(monthly) != 1632 or monthly.duplicated(["year_month", "region_id"]).any():
        raise RuntimeError("Monthly medical-resource panel validation failed")
    if monthly[CORE_COLUMNS].isna().any().any():
        raise RuntimeError("Monthly core medical-resource coverage is incomplete")
    return monthly


def read_hira_csv(path: Path) -> pd.DataFrame:
    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "cp949", "euc-kr"):
        try:
            return pd.read_csv(path, encoding=encoding, dtype=str)
        except UnicodeDecodeError as error:
            last_error = error
    raise RuntimeError(f"Could not decode HIRA reference CSV: {path}") from last_error


def locate_hira_files() -> dict[int, Path]:
    candidates: list[Path] = []
    project_hospital = PROJECT_ROOT / "data" / "raw" / "hospital"
    if project_hospital.exists():
        candidates.extend(project_hospital.rglob("건강보험심사평가원_요양기관 개설 현황_*.csv"))
    downloads = Path.home() / "Downloads"
    if downloads.exists():
        candidates.extend(downloads.glob("건강보험심사평가원_요양기관 개설 현황_*.csv"))
    result: dict[int, Path] = {}
    for path in candidates:
        matched = re.search(r"_(20(?:21|22|23|24|25))1231\.csv$", path.name)
        if matched:
            year = int(matched.group(1))
            if year in result and result[year].resolve() != path.resolve():
                raise RuntimeError(f"Multiple HIRA reference files found for {year}")
            result[year] = path
    return result


def build_hira_crosscheck(
    quarterly: pd.DataFrame, region_lookup: dict[str, tuple[str, str]]
) -> tuple[pd.DataFrame, dict[int, str]]:
    paths = locate_hira_files()
    rows: list[dict[str, object]] = []
    used: dict[int, str] = {}
    kosis = quarterly.loc[quarterly["quarter"].eq(4)].copy()
    for year in range(2021, 2026):
        path = paths.get(year)
        if path is None:
            continue
        used[year] = str(path)
        frame = read_hira_csv(path)
        required = {"요양기관명", "요양종별", "시도명"}
        if not required.issubset(frame.columns):
            raise RuntimeError(f"HIRA reference columns missing for {year}: {frame.columns.tolist()}")
        frame = frame.loc[frame["요양종별"].isin(HIRA_COMPARE)].copy()
        frame["region_mapping"] = frame["시도명"].map(region_lookup)
        if frame["region_mapping"].isna().any():
            failed = sorted(frame.loc[frame["region_mapping"].isna(), "시도명"].dropna().unique())
            raise RuntimeError(f"HIRA region mapping failed for {year}: {failed}")
        frame["region_id"] = frame["region_mapping"].map(lambda item: item[0])
        frame["region"] = frame["region_mapping"].map(lambda item: item[1])
        if "암호화된요양기호" in frame.columns:
            encrypted = frame["암호화된요양기호"].fillna("").str.strip()
        else:
            encrypted = pd.Series("", index=frame.index)
        address_column = "도로명주소" if "도로명주소" in frame.columns else "주소"
        fallback_key = (
            frame["요양기관명"].fillna("").str.strip()
            + "|"
            + frame[address_column].fillna("").str.strip()
        )
        frame["institution_key"] = encrypted.where(encrypted.ne(""), fallback_key)
        deduped = frame.drop_duplicates(["region_id", "요양종별", "institution_key"])
        grouped = (
            deduped.groupby(["region_id", "region", "요양종별"], as_index=False)
            .size()
            .rename(columns={"size": "hira_count"})
        )
        for item, kosis_column in HIRA_COMPARE.items():
            hira_item = grouped.loc[grouped["요양종별"].eq(item), ["region_id", "hira_count"]]
            compared = kosis.loc[kosis["year"].eq(year), ["region_id", "region", kosis_column]].merge(
                hira_item, on="region_id", how="left", validate="one_to_one"
            )
            compared["hira_count"] = compared["hira_count"].fillna(0).astype(int)
            for record in compared.itertuples(index=False):
                kosis_count = int(getattr(record, kosis_column))
                difference = int(record.hira_count) - kosis_count
                rows.append(
                    {
                        "year": year,
                        "region_id": record.region_id,
                        "region": record.region,
                        "item": item,
                        "kosis_count": kosis_count,
                        "hira_count": int(record.hira_count),
                        "difference_hira_minus_kosis": difference,
                        "difference_pct_of_kosis": (
                            difference / kosis_count * 100 if kosis_count else np.nan
                        ),
                        "judgment": "reference_only_definitions_and_reference_dates_may_differ",
                        "hira_source_file": path.name,
                        "hira_dedup_key": (
                            "암호화된요양기호; missing values use institution name + address"
                            if "암호화된요양기호" in frame.columns
                            else "institution name + address"
                        ),
                    }
                )
    crosscheck = pd.DataFrame(rows)
    if not crosscheck.empty and crosscheck.duplicated(["year", "region_id", "item"]).any():
        raise RuntimeError("Duplicate HIRA crosscheck key")
    return crosscheck, used


def largest_changes(quarterly: pd.DataFrame) -> list[dict[str, object]]:
    value_columns = [
        "medical_provider_count",
        "pharmacy_count",
        *COUNT_COLUMNS,
        "public_health_institution_count",
    ]
    long = quarterly.melt(
        id_vars=["region_id", "region", "year", "quarter", "quarter_label"],
        value_vars=value_columns,
        var_name="variable",
        value_name="value",
    ).sort_values(["region_id", "variable", "year", "quarter"])
    long["previous"] = long.groupby(["region_id", "variable"])["value"].shift(1)
    long["change_pct"] = np.where(
        long["previous"].gt(0),
        (long["value"] - long["previous"]) / long["previous"] * 100,
        np.nan,
    )
    return (
        long.dropna(subset=["change_pct"])
        .assign(abs_change=lambda data: data["change_pct"].abs())
        .sort_values("abs_change", ascending=False)
        .head(20)[
            ["region_id", "region", "quarter_label", "variable", "previous", "value", "change_pct"]
        ]
        .to_dict(orient="records")
    )


def main() -> int:
    if not SOURCE_PATH.exists():
        raise FileNotFoundError(SOURCE_PATH)
    quarterly, source_info = parse_source()
    monthly = expand_monthly(quarterly)
    _, region_lookup = build_region_lookup()
    crosscheck, hira_files = build_hira_crosscheck(quarterly, region_lookup)

    QUARTERLY_PATH.parent.mkdir(parents=True, exist_ok=True)
    quarterly.to_csv(QUARTERLY_PATH, index=False, encoding="utf-8-sig")
    monthly.to_csv(MONTHLY_PATH, index=False, encoding="utf-8-sig")
    crosscheck.to_csv(CROSSCHECK_PATH, index=False, encoding="utf-8-sig")

    summary = {
        "source": source_info,
        "quarterly_rows": len(quarterly),
        "monthly_rows": len(monthly),
        "regions": int(monthly["region_id"].nunique()),
        "months": int(monthly["year_month"].nunique()),
        "quarterly_duplicates": int(quarterly.duplicated(["region_id", "year", "quarter"]).sum()),
        "monthly_duplicates": int(monthly.duplicated(["region_id", "year_month"]).sum()),
        "monthly_core_coverage": {
            column: int(monthly[column].notna().sum()) for column in CORE_COLUMNS
        },
        "psychiatric_hospital_coverage": int(monthly["psychiatric_hospital_count"].notna().sum()),
        "hira_reference_files": hira_files,
        "hira_crosscheck_rows": len(crosscheck),
        "largest_quarter_changes": largest_changes(quarterly),
        "outputs": [str(QUARTERLY_PATH), str(MONTHLY_PATH), str(CROSSCHECK_PATH)],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
