from __future__ import annotations

import io
import re
import sys
import zipfile
from collections import defaultdict
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
from lxml import etree as LET


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_ROOT = PROJECT_ROOT / "data" / "raw" / "air"
INTERIM_ROOT = PROJECT_ROOT / "data" / "interim"
STATION_OUTPUT = INTERIM_ROOT / "airkorea_chungnam_stations_2024_2025.csv"
STATION_MONTH_OUTPUT = (
    INTERIM_ROOT / "airkorea_chungnam_station_monthly_2024_2025.csv"
)
MONTHLY_OUTPUT = INTERIM_ROOT / "chungnam_air_quality_monthly_2024_2025.csv"

POLLUTANT_COLUMNS = {"PM10": "pm10", "PM25": "pm25", "O3": "o3", "NO2": "no2"}
GENERAL_NETWORKS = {"도시대기", "교외대기", "국가배경농도"}
MIN_VALID_HOURS_PER_DAY = 18
MIN_VALID_DAYS_PER_MONTH = 20
EXPECTED_MONTHS = pd.period_range("2024-01", "2025-12", freq="M").astype(str).tolist()
SENTINEL_VALUES = {-999.0, -9999.0}
SHEET_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"


def member_year_month(name: str) -> tuple[int, int]:
    match = re.search(r"(2024|2025)년\s*(\d{1,2})월\.xlsx$", name)
    if not match:
        raise ValueError(f"Unexpected ZIP member name: {name}")
    return int(match.group(1)), int(match.group(2))


def discover_members(zip_path: Path) -> list[str]:
    with zipfile.ZipFile(zip_path) as archive:
        members = [name for name in archive.namelist() if name.lower().endswith(".xlsx")]
    return sorted(members, key=member_year_month)


def clean_measurement(value: object, quality: dict[str, int]) -> float:
    if value is None or (isinstance(value, str) and not value.strip()):
        quality["blank"] += 1
        return np.nan
    try:
        number = float(value)
    except (TypeError, ValueError):
        quality["nonnumeric"] += 1
        return np.nan
    if number in SENTINEL_VALUES:
        quality[f"sentinel_{number:g}"] += 1
        return np.nan
    if number < 0:
        quality["other_negative"] += 1
        return np.nan
    return number


def is_chungnam(region: object, address: object) -> bool:
    region_text = str(region or "").strip()
    address_text = str(address or "").strip()
    region_match = region_text.startswith("충남 ") or region_text == "충남"
    address_match = address_text.startswith("충남 ") or address_text.startswith("충청남도 ")
    return region_match and address_match


def column_index(cell_reference: str) -> int:
    letters = re.match(r"[A-Z]+", cell_reference)
    if not letters:
        raise ValueError(f"Invalid cell reference: {cell_reference}")
    result = 0
    for character in letters.group(0):
        result = result * 26 + (ord(character) - ord("A") + 1)
    return result - 1


def shared_strings(archive: zipfile.ZipFile) -> list[str]:
    path = "xl/sharedStrings.xml"
    if path not in archive.namelist():
        return []
    root = LET.fromstring(archive.read(path))
    strings: list[str] = []
    for item in root.findall(f"{{{SHEET_NS}}}si"):
        strings.append("".join(node.text or "" for node in item.iter(f"{{{SHEET_NS}}}t")))
    return strings


def iter_xlsx_rows(workbook_bytes: bytes):
    with zipfile.ZipFile(io.BytesIO(workbook_bytes)) as archive:
        strings = shared_strings(archive)
        sheet_paths = sorted(
            name
            for name in archive.namelist()
            if name.startswith("xl/worksheets/sheet") and name.endswith(".xml")
        )
        if not sheet_paths:
            raise ValueError("XLSX has no worksheet XML")
        with archive.open(sheet_paths[0]) as stream:
            context = LET.iterparse(
                stream,
                events=("end",),
                tag=f"{{{SHEET_NS}}}row",
                huge_tree=True,
            )
            for _, row in context:
                row_number = int(row.attrib.get("r", "0"))
                cells = row.findall(f"{{{SHEET_NS}}}c")

                def decode_cell(cell) -> object:
                    value_node = cell.find(f"{{{SHEET_NS}}}v")
                    if value_node is None or value_node.text is None:
                        return None
                    if cell.attrib.get("t") == "s":
                        return strings[int(value_node.text)]
                    numeric = float(value_node.text)
                    return int(numeric) if numeric.is_integer() else numeric

                if row_number > 1:
                    first_cell = cells[0] if cells else None
                    if first_cell is None or not first_cell.attrib.get("r", "").startswith("A"):
                        row.clear()
                        continue
                    region = decode_cell(first_cell)
                    if not isinstance(region, str) or not (
                        region.startswith("충남 ") or region == "충남"
                    ):
                        row.clear()
                        continue
                values: dict[int, object] = {}
                for cell in cells:
                    index = column_index(cell.attrib.get("r", ""))
                    values[index] = decode_cell(cell)
                width = max(values, default=-1) + 1
                yield tuple(values.get(index) for index in range(width))
                row.clear()
                while row.getprevious() is not None:
                    del row.getparent()[0]


def read_chungnam_member(
    zip_path: Path,
    member: str,
    quality: dict[str, dict[str, int]],
) -> pd.DataFrame:
    year, month = member_year_month(member)
    with zipfile.ZipFile(zip_path) as archive:
        workbook_bytes = archive.read(member)
    rows = iter_xlsx_rows(workbook_bytes)
    header = next(rows)
    indices = {str(value).strip(): index for index, value in enumerate(header)}
    required = {
        "지역",
        "망",
        "측정소코드",
        "측정소명",
        "측정일시",
        "PM10",
        "PM25",
        "O3",
        "NO2",
        "주소",
    }
    missing = required - set(indices)
    if missing:
        raise ValueError(f"Missing columns in {member}: {sorted(missing)}")

    records: list[dict[str, object]] = []
    for row in rows:
        region = row[indices["지역"]]
        address = row[indices["주소"]]
        if not is_chungnam(region, address):
            continue
        raw_time = str(row[indices["측정일시"]]).strip()
        if raw_time.endswith(".0"):
            raw_time = raw_time[:-2]
        if len(raw_time) != 10 or not raw_time.isdigit():
            raise ValueError(f"Unexpected timestamp {raw_time!r} in {member}")
        record: dict[str, object] = {
            "station_code": str(row[indices["측정소코드"]]).strip(),
            "station_name": str(row[indices["측정소명"]]).strip(),
            "region_original": str(region).strip(),
            "network_type": str(row[indices["망"]]).strip(),
            "address": str(address).strip(),
            "timestamp": raw_time,
            "date": raw_time[:8],
            "year_month": f"{year:04d}-{month:02d}",
            "year": year,
        }
        for source_column, output_column in POLLUTANT_COLUMNS.items():
            record[output_column] = clean_measurement(
                row[indices[source_column]], quality[output_column]
            )
        records.append(record)
    frame = pd.DataFrame(records)
    if frame.empty:
        raise ValueError(f"No Chungcheongnam-do rows found in {member}")
    # A station can be relabelled between networks within one file. Keep one
    # observation per station-hour and preserve every network label in metadata.
    duplicate_keys = ["station_code", "timestamp"]
    if frame.duplicated(duplicate_keys).any():
        value_columns = list(POLLUTANT_COLUMNS.values())
        conflicts = frame.groupby(duplicate_keys)[value_columns].nunique(dropna=False).max(axis=1)
        if (conflicts > 1).any():
            raise ValueError(f"Conflicting duplicate station-hour values in {member}")
        network_aliases = frame.groupby(duplicate_keys)["network_type"].transform(
            lambda values: ";".join(sorted(set(values)))
        )
        frame["network_type"] = network_aliases
        frame = frame.drop_duplicates(duplicate_keys, keep="first")
    return frame


def station_month_from_hourly(hourly: pd.DataFrame) -> pd.DataFrame:
    pollutants = list(POLLUTANT_COLUMNS.values())
    daily_keys = ["station_code", "station_name", "date", "year_month"]
    daily_parts: list[pd.DataFrame] = []
    for pollutant in pollutants:
        summary = (
            hourly.groupby(daily_keys)[pollutant]
            .agg(["mean", "count"])
            .reset_index()
        )
        summary = summary.rename(
            columns={"mean": pollutant, "count": f"{pollutant}_valid_hours"}
        )
        summary.loc[
            summary[f"{pollutant}_valid_hours"] < MIN_VALID_HOURS_PER_DAY,
            pollutant,
        ] = np.nan
        daily_parts.append(summary)
    daily = daily_parts[0]
    for part in daily_parts[1:]:
        daily = daily.merge(
            part,
            on=["station_code", "station_name", "date", "year_month"],
            how="outer",
            validate="one_to_one",
        )

    monthly_base = hourly.groupby(
        ["station_code", "station_name", "year_month"], as_index=False
    ).agg(
        network_type=("network_type", lambda s: ";".join(sorted(set(s)))),
        region_original=("region_original", "first"),
        address=("address", "first"),
    )
    monthly = monthly_base.copy()
    for pollutant in pollutants:
        agg = daily.groupby(
            ["station_code", "station_name", "year_month"], as_index=False
        ).agg(
            **{
                pollutant: (pollutant, "mean"),
                f"{pollutant}_valid_count": (pollutant, "count"),
                f"{pollutant}_valid_hours": (f"{pollutant}_valid_hours", "sum"),
            }
        )
        agg.loc[
            agg[f"{pollutant}_valid_count"] < MIN_VALID_DAYS_PER_MONTH,
            pollutant,
        ] = np.nan
        monthly = monthly.merge(
            agg,
            on=["station_code", "station_name", "year_month"],
            how="left",
            validate="one_to_one",
        )
    monthly["network_scope"] = monthly["network_type"].map(
        lambda value: "general" if any(item in GENERAL_NETWORKS for item in value.split(";")) else "specialized"
    )
    return monthly


def build_station_table(metadata: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (code, name), group in metadata.groupby(["station_code", "station_name"]):
        years = set(group["year"])
        rows.append(
            {
                "station_code": code,
                "station_name": name,
                "region": "충청남도",
                "region_original": ";".join(sorted(set(group["region_original"]))),
                "network_type": ";".join(sorted(set(group["network_type"]))),
                "address": ";".join(sorted(set(group["address"]))),
                "active_2024": 2024 in years,
                "active_2025": 2025 in years,
            }
        )
    return pd.DataFrame(rows).sort_values(["station_code", "station_name"]).reset_index(drop=True)


def province_monthly(station_month: pd.DataFrame) -> pd.DataFrame:
    pollutants = list(POLLUTANT_COLUMNS.values())
    general = station_month.loc[station_month["network_scope"] == "general"].copy()
    rows: list[dict[str, object]] = []
    for year_month in EXPECTED_MONTHS:
        general_month = general.loc[general["year_month"] == year_month]
        all_month = station_month.loc[station_month["year_month"] == year_month]
        row: dict[str, object] = {
            "year_month": year_month,
            "region": "충청남도",
            "air_station_count": int(general_month["station_code"].nunique()),
            "all_network_station_count": int(all_month["station_code"].nunique()),
            "network_scope": "도시대기+교외대기+국가배경농도",
            "coverage_rule": "daily>=18 valid hours; station-month>=20 valid days",
            "source": "AirKorea final confirmed hourly measurements",
        }
        for pollutant in pollutants:
            row[pollutant] = general_month[pollutant].mean()
            row[f"{pollutant}_station_count"] = int(general_month[pollutant].count())
            row[f"all_network_{pollutant}"] = all_month[pollutant].mean()
            row[f"all_network_{pollutant}_station_count"] = int(all_month[pollutant].count())
        rows.append(row)
    monthly = pd.DataFrame(rows)
    required = pollutants + [f"{pollutant}_station_count" for pollutant in pollutants]
    if len(monthly) != 24 or monthly["year_month"].duplicated().any():
        raise ValueError("Province monthly output must contain 24 unique months")
    if monthly[required].isna().any().any():
        raise ValueError("Province monthly output contains missing pollutant values/counts")
    if (monthly[pollutants] < 0).any().any():
        raise ValueError("Province monthly output contains negative pollutant values")
    return monthly


def main() -> int:
    zip_paths = [RAW_ROOT / "2024.zip", RAW_ROOT / "2025.zip"]
    for path in zip_paths:
        if not path.exists():
            raise FileNotFoundError(path)

    quality: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    station_month_parts: list[pd.DataFrame] = []
    metadata_parts: list[pd.DataFrame] = []
    for zip_path in zip_paths:
        for member in discover_members(zip_path):
            year, month = member_year_month(member)
            print(f"Reading {year}-{month:02d}: {member}", flush=True)
            hourly = read_chungnam_member(zip_path, member, quality)
            metadata_parts.append(
                hourly[
                    [
                        "station_code",
                        "station_name",
                        "region_original",
                        "network_type",
                        "address",
                        "year",
                    ]
                ].drop_duplicates()
            )
            station_month_parts.append(station_month_from_hourly(hourly))
            print(
                f"  Chungnam station-hours: {len(hourly):,}; stations: {hourly['station_code'].nunique()}",
                flush=True,
            )

    station_month = pd.concat(station_month_parts, ignore_index=True)
    if station_month.duplicated(["station_code", "year_month"]).any():
        raise ValueError("Duplicate station-month rows detected")
    stations = build_station_table(pd.concat(metadata_parts, ignore_index=True))
    monthly = province_monthly(station_month)

    INTERIM_ROOT.mkdir(parents=True, exist_ok=True)
    stations.to_csv(STATION_OUTPUT, index=False, encoding="utf-8-sig")
    station_month.to_csv(STATION_MONTH_OUTPUT, index=False, encoding="utf-8-sig")
    monthly.to_csv(MONTHLY_OUTPUT, index=False, encoding="utf-8-sig")

    print(f"Station rows: {len(stations)}")
    print(f"Station-month rows: {len(station_month)}")
    print(f"Province-month rows: {len(monthly)}")
    print("Quality summary:")
    for pollutant in POLLUTANT_COLUMNS.values():
        print(f"  {pollutant}: {dict(quality[pollutant])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
