from __future__ import annotations

import hashlib
import io
import json
import math
import pickle
import re
import sys
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from lxml import etree as LET


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_ROOT = PROJECT_ROOT / "data" / "raw" / "air" / "national"
INTERIM_ROOT = PROJECT_ROOT / "data" / "interim"
REGION_MASTER_PATH = PROJECT_ROOT / "config" / "region_master_sido.csv"
INVENTORY_PATH = INTERIM_ROOT / "airkorea_national_raw_inventory.csv"
STATION_HISTORY_PATH = INTERIM_ROOT / "airkorea_station_history_2018_2025.csv"
STATION_MONTH_PATH = INTERIM_ROOT / "airkorea_station_monthly_2018_2025.csv"
SIDO_MONTH_PATH = INTERIM_ROOT / "air_quality_sido_monthly_2018_2025.csv"
CHUNGNAM_PATH = INTERIM_ROOT / "chungnam_air_quality_monthly_2024_2025.csv"
CACHE_ROOT = INTERIM_ROOT / "_airkorea_month_cache_v2"

POLLUTANTS = ["pm10", "pm25", "o3", "no2"]
SOURCE_COLUMN_ALIASES = {
    "pm10": ["PM10"],
    "pm25": ["PM25", "PM2.5", "PM2_5"],
    "o3": ["O3"],
    "no2": ["NO2"],
}
REQUIRED_METADATA = ["지역", "망", "측정소코드", "측정소명", "측정일시", "주소"]
GENERAL_NETWORKS = {"도시대기", "교외대기", "국가배경농도"}
MIN_VALID_HOURS_PER_DAY = 18
MIN_VALID_DAYS_PER_MONTH = 20
SENTINELS = {-999.0, -9999.0}
EXPECTED_MONTHS = pd.period_range("2018-01", "2025-12", freq="M").astype(str).tolist()
SHEET_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def member_year_month(name: str) -> str:
    matched = re.search(r"(20(?:18|19|20|21|22|23|24|25))년\s*(\d{1,2})월\.xlsx$", name)
    if not matched:
        raise RuntimeError(f"Unexpected monthly XLSX name: {name}")
    return f"{matched.group(1)}-{int(matched.group(2)):02d}"


def discover_members(path: Path) -> list[tuple[str, str]]:
    with zipfile.ZipFile(path) as archive:
        xlsx = [name for name in archive.namelist() if name.lower().endswith(".xlsx")]
    members = [(member_year_month(name), name) for name in xlsx]
    members.sort()
    return members


def validate_inventory() -> tuple[pd.DataFrame, dict[str, list[tuple[str, str]]]]:
    rows: list[dict[str, object]] = []
    by_year: dict[str, list[tuple[str, str]]] = {}
    all_months: list[str] = []
    for year in range(2018, 2026):
        path = RAW_ROOT / f"{year}.zip"
        if not path.exists():
            raise FileNotFoundError(path)
        members = discover_members(path)
        months = [month for month, _ in members]
        expected = pd.period_range(f"{year}-01", f"{year}-12", freq="M").astype(str).tolist()
        status = "VALIDATED" if months == expected else "FAILED"
        with zipfile.ZipFile(path) as archive:
            internal_count = len(archive.namelist())
        rows.append(
            {
                "year": year,
                "filename": path.name,
                "file_size": path.stat().st_size,
                "sha256": sha256(path),
                "internal_file_count": internal_count,
                "monthly_file_count": len(members),
                "first_month": min(months, default=""),
                "last_month": max(months, default=""),
                "validation_status": status,
                "source_action": (
                    "moved_from_downloads" if year <= 2023 else "copied_from_existing_project"
                ),
            }
        )
        if status != "VALIDATED":
            raise RuntimeError(f"ZIP month coverage failed for {year}: {months}")
        by_year[str(year)] = members
        all_months.extend(months)
    if sorted(all_months) != EXPECTED_MONTHS or len(all_months) != len(set(all_months)):
        raise RuntimeError("National ZIP month coverage is not exactly 96 unique months")
    inventory = pd.DataFrame(rows)
    INVENTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    inventory.to_csv(INVENTORY_PATH, index=False, encoding="utf-8-sig")
    return inventory, by_year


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


def iter_xlsx_rows(workbook_bytes: bytes):
    with zipfile.ZipFile(io.BytesIO(workbook_bytes)) as archive:
        strings = shared_strings(archive)
        sheets = sorted(
            name
            for name in archive.namelist()
            if name.startswith("xl/worksheets/sheet") and name.endswith(".xml")
        )
        if not sheets:
            raise RuntimeError("XLSX contains no worksheet XML")
        with archive.open(sheets[0]) as stream:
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
                yield tuple(values.get(index) for index in range(width))
                row.clear()
                while row.getprevious() is not None:
                    del row.getparent()[0]


def build_region_lookup() -> tuple[dict[str, tuple[str, str]], pd.DataFrame]:
    master = pd.read_csv(REGION_MASTER_PATH, encoding="utf-8-sig", dtype=str).fillna("")
    lookup: dict[str, tuple[str, str]] = {}
    for row in master.itertuples(index=False):
        names = {row.region_name_airkorea, row.region_name}
        names.update(item.strip() for item in row.region_aliases.split("|") if item.strip())
        for name in names:
            lookup[name] = (row.region_id, row.region_name)
    return lookup, master


def map_region(
    raw_region: object,
    address: object,
    lookup: dict[str, tuple[str, str]],
    station_code: str = "",
    station_fallback: dict[str, dict[str, str]] | None = None,
) -> tuple[str, str]:
    region_text = str(raw_region or "").strip()
    address_text = str(address or "").strip()
    candidates = [
        region_text.split()[0] if region_text else "",
        address_text.split()[0] if address_text else "",
    ]
    mapped = {lookup[item] for item in candidates if item in lookup}
    fallback = (station_fallback or {}).get(station_code)
    fallback_region = (
        (fallback["region_id"], fallback["region"]) if fallback is not None else None
    )
    if len(mapped) == 1:
        direct = next(iter(mapped))
        if fallback_region is not None and direct != fallback_region:
            raise RuntimeError(
                f"AirKorea region mapping conflicts with station history: station={station_code}"
            )
        return direct
    if not mapped and fallback_region is not None:
        return fallback_region
    if len(mapped) != 1:
        raise RuntimeError(
            f"AirKorea region mapping failed: station={station_code!r}, "
            f"region={region_text!r}, address={address_text!r}"
        )
    raise AssertionError("unreachable")


def clean_measurement(value: object, quality: dict[str, int]) -> float | None:
    if value is None or (isinstance(value, str) and not value.strip()):
        quality["blank"] += 1
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        quality["nonnumeric"] += 1
        return None
    if number in SENTINELS:
        quality[f"sentinel_{number:g}"] += 1
        return None
    if number < 0:
        quality["other_negative"] += 1
        return None
    return number


def header_indices(header: tuple[object, ...], member: str) -> dict[str, int]:
    normalized = {str(value).strip(): index for index, value in enumerate(header)}
    missing = set(REQUIRED_METADATA) - set(normalized)
    if missing:
        raise RuntimeError(f"Missing metadata columns in {member}: {sorted(missing)}")
    result = {column: normalized[column] for column in REQUIRED_METADATA}
    for pollutant, aliases in SOURCE_COLUMN_ALIASES.items():
        matched = [name for name in aliases if name in normalized]
        if len(matched) != 1:
            raise RuntimeError(f"Missing or ambiguous {pollutant} column in {member}")
        result[pollutant] = normalized[matched[0]]
    return result


def safe_value(row: tuple[object, ...], index: int) -> object:
    return row[index] if index < len(row) else None


def process_member(
    zip_path: Path,
    member: str,
    year_month: str,
    region_lookup: dict[str, tuple[str, str]],
    quality: dict[str, dict[str, int]],
    station_history: dict[str, dict[str, object]],
    station_fallback: dict[str, dict[str, str]] | None = None,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    with zipfile.ZipFile(zip_path) as archive:
        workbook_bytes = archive.read(member)
    rows = iter_xlsx_rows(workbook_bytes)
    indices = header_indices(next(rows), member)
    seen: dict[tuple[str, str], tuple[float | None, ...]] = {}
    daily: dict[tuple[str, str, str], dict[str, list[float]]] = {}
    monthly_meta: dict[str, dict[str, object]] = {}
    raw_rows = 0
    duplicate_rows = 0
    for row in rows:
        raw_rows += 1
        timestamp = str(safe_value(row, indices["측정일시"]) or "").strip()
        if timestamp.endswith(".0"):
            timestamp = timestamp[:-2]
        if len(timestamp) != 10 or not timestamp.isdigit():
            raise RuntimeError(f"Invalid timestamp in {member}: {timestamp!r}")
        if f"{timestamp[:4]}-{timestamp[4:6]}" != year_month:
            raise RuntimeError(f"Timestamp month mismatch in {member}: {timestamp}")
        station_code = str(safe_value(row, indices["측정소코드"]) or "").strip()
        station_name = str(safe_value(row, indices["측정소명"]) or "").strip()
        network = str(safe_value(row, indices["망"]) or "").strip()
        raw_region = safe_value(row, indices["지역"])
        address = str(safe_value(row, indices["주소"]) or "").strip()
        fallback = (station_fallback or {}).get(station_code)
        if fallback is not None:
            if "�" in station_name:
                station_name = fallback["station_name"]
            if "�" in network:
                network = fallback["network_type"]
            if "�" in address:
                address = fallback["address"]
        region_id, region = map_region(
            raw_region, address, region_lookup, station_code, station_fallback
        )
        values = tuple(
            clean_measurement(safe_value(row, indices[pollutant]), quality[pollutant])
            for pollutant in POLLUTANTS
        )
        duplicate_key = (station_code, timestamp)
        if duplicate_key in seen:
            duplicate_rows += 1
            if seen[duplicate_key] != values:
                raise RuntimeError(f"Conflicting duplicate station-hour values in {member}")
        else:
            seen[duplicate_key] = values
            date_value = timestamp[:8]
            daily_key = (station_code, station_name, date_value)
            if daily_key not in daily:
                daily[daily_key] = {
                    pollutant: [0.0, 0.0] for pollutant in POLLUTANTS
                }
            for pollutant, value in zip(POLLUTANTS, values):
                if value is not None:
                    daily[daily_key][pollutant][0] += value
                    daily[daily_key][pollutant][1] += 1
        metadata = monthly_meta.setdefault(
            station_code,
            {
                "station_names": set(),
                "region_ids": set(),
                "regions": set(),
                "network_types": set(),
                "addresses": set(),
                "first_seen": timestamp,
                "last_seen": timestamp,
            },
        )
        metadata["station_names"].add(station_name)
        metadata["region_ids"].add(region_id)
        metadata["regions"].add(region)
        metadata["network_types"].add(network)
        metadata["addresses"].add(address)
        metadata["first_seen"] = min(metadata["first_seen"], timestamp)
        metadata["last_seen"] = max(metadata["last_seen"], timestamp)

    monthly_values: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: {pollutant: [0.0, 0.0, 0.0] for pollutant in POLLUTANTS}
    )
    for (station_code, _station_name, _date), pollutant_data in daily.items():
        for pollutant in POLLUTANTS:
            total, hours = pollutant_data[pollutant]
            if hours >= MIN_VALID_HOURS_PER_DAY:
                monthly_values[station_code][pollutant][0] += total / hours
                monthly_values[station_code][pollutant][1] += 1
            monthly_values[station_code][pollutant][2] += hours

    output: list[dict[str, object]] = []
    for station_code, metadata in monthly_meta.items():
        if len(metadata["region_ids"]) != 1 or len(metadata["regions"]) != 1:
            raise RuntimeError(f"Station spans multiple regions in {member}: {station_code}")
        networks = sorted(item for item in metadata["network_types"] if item)
        network_scope = "general" if any(item in GENERAL_NETWORKS for item in networks) else "specialized"
        station_record: dict[str, object] = {
            "year_month": year_month,
            "station_code": station_code,
            "station_name": ";".join(sorted(metadata["station_names"])),
            "region_id": next(iter(metadata["region_ids"])),
            "region": next(iter(metadata["regions"])),
            "network_type": ";".join(networks),
            "network_scope": network_scope,
            "address": ";".join(sorted(metadata["addresses"])),
        }
        for pollutant in POLLUTANTS:
            total, valid_days, valid_hours = monthly_values[station_code][pollutant]
            station_record[pollutant] = (
                total / valid_days if valid_days >= MIN_VALID_DAYS_PER_MONTH else np.nan
            )
            station_record[f"{pollutant}_valid_days"] = int(valid_days)
            station_record[f"{pollutant}_valid_hours"] = int(valid_hours)
        output.append(station_record)

        history = station_history.setdefault(
            station_code,
            {
                "station_names": set(),
                "region_ids": set(),
                "regions": set(),
                "network_types": set(),
                "addresses": set(),
                "first_seen": metadata["first_seen"],
                "last_seen": metadata["last_seen"],
                "active_years": set(),
            },
        )
        history["station_names"].update(metadata["station_names"])
        history["region_ids"].update(metadata["region_ids"])
        history["regions"].update(metadata["regions"])
        history["network_types"].update(metadata["network_types"])
        history["addresses"].update(metadata["addresses"])
        history["first_seen"] = min(history["first_seen"], metadata["first_seen"])
        history["last_seen"] = max(history["last_seen"], metadata["last_seen"])
        history["active_years"].add(int(year_month[:4]))

    return output, {
        "raw_rows": raw_rows,
        "unique_station_hours": len(seen),
        "duplicate_rows_removed": duplicate_rows,
        "stations": len(monthly_meta),
        "columns": sorted(indices),
    }


def process_task(
    task: tuple[
        Path,
        str,
        str,
        dict[str, tuple[str, str]],
        dict[str, dict[str, str]],
    ]
):
    zip_path, member, year_month, region_lookup, station_fallback = task
    cache_path = CACHE_ROOT / f"{year_month}.pkl"
    if cache_path.exists():
        with cache_path.open("rb") as handle:
            return pickle.load(handle)
    local_quality: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    local_history: dict[str, dict[str, object]] = {}
    rows, summary = process_member(
        zip_path,
        member,
        year_month,
        region_lookup,
        local_quality,
        local_history,
        station_fallback,
    )
    quality_plain = {
        pollutant: dict(local_quality[pollutant]) for pollutant in POLLUTANTS
    }
    result = (rows, summary, quality_plain, local_history)
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    temp_path = cache_path.with_suffix(".tmp")
    with temp_path.open("wb") as handle:
        pickle.dump(result, handle, protocol=pickle.HIGHEST_PROTOCOL)
    temp_path.replace(cache_path)
    return result


def merge_station_history(
    target: dict[str, dict[str, object]], source: dict[str, dict[str, object]]
) -> None:
    for code, item in source.items():
        if code not in target:
            target[code] = item
            continue
        current = target[code]
        for field in (
            "station_names",
            "region_ids",
            "regions",
            "network_types",
            "addresses",
            "active_years",
        ):
            current[field].update(item[field])
        current["first_seen"] = min(current["first_seen"], item["first_seen"])
        current["last_seen"] = max(current["last_seen"], item["last_seen"])


def build_station_history(history: dict[str, dict[str, object]]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for code, item in history.items():
        if len(item["region_ids"]) != 1 or len(item["regions"]) != 1:
            raise RuntimeError(f"Station region changed across years: {code}")
        years = item["active_years"]
        row: dict[str, object] = {
            "station_code": code,
            "station_name": ";".join(sorted(item["station_names"])),
            "region_id": next(iter(item["region_ids"])),
            "region": next(iter(item["regions"])),
            "network_type": ";".join(sorted(item["network_types"])),
            "address": ";".join(sorted(item["addresses"])),
            "first_seen": item["first_seen"],
            "last_seen": item["last_seen"],
        }
        for year in range(2018, 2026):
            row[f"active_{year}"] = year in years
        rows.append(row)
    return pd.DataFrame(rows).sort_values("station_code").reset_index(drop=True)


def build_sido_month(station_month: pd.DataFrame, master: pd.DataFrame) -> pd.DataFrame:
    grid = pd.MultiIndex.from_product(
        [EXPECTED_MONTHS, master["region_id"]], names=["year_month", "region_id"]
    ).to_frame(index=False)
    grid = grid.merge(
        master[["region_id", "region_name"]].rename(columns={"region_name": "region"}),
        on="region_id",
        how="left",
        validate="many_to_one",
    )
    rows: list[dict[str, object]] = []
    for (year_month, region_id), group in station_month.groupby(["year_month", "region_id"]):
        general = group.loc[group["network_scope"].eq("general")]
        row: dict[str, object] = {
            "year_month": year_month,
            "region_id": region_id,
            "air_station_count": int(general["station_code"].nunique()),
            "all_network_station_count": int(group["station_code"].nunique()),
            "network_scope": "도시대기+교외대기+국가배경농도",
            "coverage_rule": "daily>=18 valid hours; station-month>=20 valid days",
            "source": "AirKorea final confirmed hourly measurements",
        }
        for pollutant in POLLUTANTS:
            row[pollutant] = general[pollutant].mean()
            row[f"{pollutant}_station_count"] = int(general[pollutant].count())
            row[f"all_network_{pollutant}"] = group[pollutant].mean()
            row[f"all_network_{pollutant}_station_count"] = int(group[pollutant].count())
            row[f"{pollutant}_available"] = bool(general[pollutant].notna().any())
        rows.append(row)
    aggregated = pd.DataFrame(rows)
    monthly = grid.merge(
        aggregated,
        on=["year_month", "region_id"],
        how="left",
        validate="one_to_one",
    ).sort_values(["year_month", "region_id"]).reset_index(drop=True)
    for pollutant in POLLUTANTS:
        monthly[f"{pollutant}_available"] = monthly[f"{pollutant}_available"].fillna(False)
    if len(monthly) != 1632 or monthly.duplicated(["year_month", "region_id"]).any():
        raise RuntimeError("Sido-month air-quality grid validation failed")
    return monthly


def chungnam_crosscheck(monthly: pd.DataFrame) -> dict[str, object]:
    old = pd.read_csv(CHUNGNAM_PATH, encoding="utf-8-sig", dtype={"year_month": str})
    new = monthly.loc[
        monthly["region_id"].eq("KR-44")
        & monthly["year_month"].between("2024-01", "2025-12")
    ]
    compared = old.merge(new, on="year_month", how="inner", suffixes=("_old", "_new"))
    if len(compared) != 24:
        raise RuntimeError("Chungnam crosscheck must contain 24 months")
    result: dict[str, object] = {"months": 24, "metrics": {}}
    for pollutant in POLLUTANTS:
        for column in (pollutant, f"{pollutant}_station_count"):
            delta = compared[f"{column}_new"] - compared[f"{column}_old"]
            tolerance = 0.0 if column.endswith("station_count") else 1e-12
            result["metrics"][column] = {
                "matched": int(delta.abs().le(tolerance).sum()),
                "mismatched": int(delta.abs().gt(tolerance).sum()),
                "max_abs_difference": float(delta.abs().max()),
            }
    if any(item["mismatched"] for item in result["metrics"].values()):
        raise RuntimeError(f"Chungnam crosscheck failed: {result}")
    return result


def main() -> int:
    inventory, members_by_year = validate_inventory()
    region_lookup, master = build_region_lookup()
    quality: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    station_history: dict[str, dict[str, object]] = {}
    station_month_parts: list[pd.DataFrame] = []
    month_summaries: list[dict[str, object]] = []
    def consume(tasks):
        with ProcessPoolExecutor(max_workers=4) as executor:
            results = executor.map(process_task, tasks)
            for rows, summary, local_quality, local_history in results:
                year_month = summary["year_month"] if "year_month" in summary else ""
                if not year_month:
                    year_month = rows[0]["year_month"]
                station_month_parts.append(pd.DataFrame(rows))
                summary["year_month"] = year_month
                month_summaries.append(summary)
                for pollutant, values in local_quality.items():
                    for key, value in values.items():
                        quality[pollutant][key] += value
                merge_station_history(station_history, local_history)
                print(
                    f"Completed {year_month}: rows={summary['raw_rows']:,}; "
                    f"stations={summary['stations']}; "
                    f"duplicates={summary['duplicate_rows_removed']}",
                    flush=True,
                )

    historical_tasks = [
        (RAW_ROOT / f"{year}.zip", member, year_month, region_lookup, {})
        for year in range(2018, 2025)
        for year_month, member in members_by_year[str(year)]
    ]
    consume(historical_tasks)

    historical_station_month = pd.concat(station_month_parts, ignore_index=True)
    latest = historical_station_month.sort_values("year_month").groupby(
        "station_code", as_index=False
    ).tail(1)
    station_fallback = {
        str(row.station_code): {
            "station_name": str(row.station_name),
            "region_id": str(row.region_id),
            "region": str(row.region),
            "network_type": str(row.network_type),
            "address": str(row.address),
        }
        for row in latest.itertuples(index=False)
    }
    tasks_2025 = [
        (RAW_ROOT / "2025.zip", member, year_month, region_lookup, station_fallback)
        for year_month, member in members_by_year["2025"]
    ]
    consume(tasks_2025)

    station_month = pd.concat(station_month_parts, ignore_index=True)
    if station_month.duplicated(["year_month", "station_code"]).any():
        raise RuntimeError("Duplicate station-month rows detected")
    history = build_station_history(station_history)
    monthly = build_sido_month(station_month, master)
    crosscheck = chungnam_crosscheck(monthly)

    INTERIM_ROOT.mkdir(parents=True, exist_ok=True)
    history.to_csv(STATION_HISTORY_PATH, index=False, encoding="utf-8-sig")
    station_month.to_csv(STATION_MONTH_PATH, index=False, encoding="utf-8-sig")
    monthly.to_csv(SIDO_MONTH_PATH, index=False, encoding="utf-8-sig")
    result = {
        "inventory_rows": len(inventory),
        "raw_hourly_rows": sum(item["raw_rows"] for item in month_summaries),
        "unique_station_hours": sum(item["unique_station_hours"] for item in month_summaries),
        "duplicate_rows_removed": sum(item["duplicate_rows_removed"] for item in month_summaries),
        "column_structures": sorted(
            {tuple(item["columns"]) for item in month_summaries}
        ),
        "quality": {pollutant: dict(quality[pollutant]) for pollutant in POLLUTANTS},
        "networks": station_month.groupby("network_type")["station_code"].nunique().to_dict(),
        "station_history_rows": len(history),
        "station_month_rows": len(station_month),
        "sido_month_rows": len(monthly),
        "coverage": {
            pollutant: int(monthly[pollutant].notna().sum()) for pollutant in POLLUTANTS
        },
        "chungnam_crosscheck": crosscheck,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
