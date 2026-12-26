from __future__ import annotations

import argparse
import calendar
import csv
import os
import sys
import time
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from urllib.parse import unquote

import pandas as pd
import requests
from dotenv import load_dotenv


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_PATH = PROJECT_ROOT / ".env"
RAW_ROOT = PROJECT_ROOT / "data" / "raw" / "weather" / "asos" / "national"
MANIFEST_PATH = (
    PROJECT_ROOT / "data" / "interim" / "kma_asos_national_collection_manifest.csv"
)
STATION_HISTORY_PATH = (
    PROJECT_ROOT / "data" / "interim" / "kma_asos_station_history_2018_2025.csv"
)
REGION_MASTER_PATH = PROJECT_ROOT / "config" / "region_master_sido.csv"
LAW_ID_EXCEPTION_PATH = PROJECT_ROOT / "config" / "kma_asos_law_id_exceptions.csv"

STATION_URL = "https://apihub.kma.go.kr/api/typ01/url/stn_inf.php"
DAILY_RANGE_URL = "https://apihub.kma.go.kr/api/typ01/url/kma_sfcdd3.php"
SNAPSHOTS = [
    date(year, month, 1)
    for year in range(2018, 2026)
    for month in range(1, 13)
] + [date(2025, 12, 31)]
START_MONTH = "2018-01"
END_MONTH = "2025-12"
REQUEST_DELAY_SECONDS = 0.20
MAX_ATTEMPTS = 3
MANIFEST_FIELDS = [
    "year_month",
    "status",
    "rows",
    "requested_at",
    "retry_count",
    "filename",
]


@dataclass(frozen=True)
class StationSnapshot:
    snapshot_date: str
    station_id: str
    station_name: str
    longitude: float
    latitude: float
    law_id: str
    law_addr: str


def decode_kma(content: bytes) -> str:
    for encoding in ("cp949", "utf-8"):
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue
    return content.decode("cp949", errors="replace")


def data_lines(text: str) -> list[str]:
    return [
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def validate_response(response: requests.Response, minimum_fields: int) -> list[str]:
    if response.status_code != 200:
        raise RuntimeError(f"HTTP {response.status_code}")
    text = decode_kma(response.content)
    lowered = text.lower()
    if any(
        token in lowered
        for token in (
            "forbidden",
            "unauthorized",
            "invalid auth",
            "활용신청이 필요한",
        )
    ):
        raise RuntimeError("KMA API authentication or authorization error")
    rows = data_lines(text)
    if not rows:
        raise RuntimeError("KMA API returned no data rows")
    if min(len(row.split()) for row in rows) < minimum_fields:
        raise RuntimeError("KMA API returned an unexpected field structure")
    return rows


def request_kma(
    session: requests.Session,
    url: str,
    params: dict[str, str],
    *,
    minimum_fields: int,
) -> tuple[requests.Response, int]:
    last_error: Exception | None = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            response = session.get(url, params=params, timeout=120)
            validate_response(response, minimum_fields)
            return response, attempt
        except (requests.RequestException, RuntimeError) as exc:
            last_error = exc
            if "authentication or authorization" in str(exc):
                break
            if attempt < MAX_ATTEMPTS:
                time.sleep(float(attempt))
    raise RuntimeError(str(last_error) if last_error else "KMA request failed")


def save_bytes_once(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != content:
            raise RuntimeError(f"Existing raw file differs; not overwritten: {path}")
        return
    path.write_bytes(content)


def month_range(start: str, end: str) -> list[str]:
    start_period = pd.Period(start, freq="M")
    end_period = pd.Period(end, freq="M")
    return pd.period_range(start_period, end_period, freq="M").astype(str).tolist()


def station_params(snapshot: date, key: str) -> dict[str, str]:
    return {
        "inf": "SFC",
        "stn": "0",
        "tm": snapshot.strftime("%Y%m%d") + ("2359" if snapshot == date(2025, 12, 31) else "0000"),
        "help": "0",
        "authKey": key,
    }


def daily_params(year_month: str, key: str) -> dict[str, str]:
    year, month = map(int, year_month.split("-"))
    return {
        "tm1": f"{year:04d}{month:02d}01",
        "tm2": f"{year:04d}{month:02d}{calendar.monthrange(year, month)[1]:02d}",
        "stn": "0",
        "help": "0",
        "mode": "0",
        "authKey": key,
    }


def parse_station_response(text: str, snapshot: date) -> list[StationSnapshot]:
    records: list[StationSnapshot] = []
    for line in data_lines(text):
        parts = line.split(maxsplit=15)
        if len(parts) < 16 or not parts[0].isdigit():
            continue
        try:
            records.append(
                StationSnapshot(
                    snapshot_date=snapshot.isoformat(),
                    station_id=parts[0],
                    station_name=parts[10],
                    longitude=float(parts[1]),
                    latitude=float(parts[2]),
                    law_id=parts[13].strip(),
                    law_addr=parts[15].strip(),
                )
            )
        except ValueError as exc:
            raise RuntimeError(f"Invalid station row for {snapshot.isoformat()}") from exc
    if not records:
        raise RuntimeError(f"No station rows found for {snapshot.isoformat()}")
    return records


def build_region_code_map() -> tuple[
    dict[str, tuple[str, str]], dict[str, tuple[str, str]], pd.DataFrame
]:
    master = pd.read_csv(REGION_MASTER_PATH, encoding="utf-8-sig", dtype=str).fillna("")
    code_map: dict[str, tuple[str, str]] = {}
    for row in master.itertuples(index=False):
        for column in ("kosis_region_code_current", "kosis_region_code_legacy"):
            code = str(getattr(row, column)).strip()
            if code:
                if code in code_map and code_map[code][0] != row.region_id:
                    raise RuntimeError(f"Duplicate region code in master: {code}")
                code_map[code] = (row.region_id, row.region_name)
    exceptions = pd.read_csv(
        LAW_ID_EXCEPTION_PATH, encoding="utf-8-sig", dtype=str
    ).fillna("")
    if exceptions["law_id"].duplicated().any():
        raise RuntimeError("Duplicate LAW_ID in ASOS exception crosswalk")
    exception_map = {
        row.law_id: (row.region_id, row.region)
        for row in exceptions.itertuples(index=False)
    }
    return code_map, exception_map, master


def collect_station_history(
    session: requests.Session, key: str
) -> tuple[pd.DataFrame, int, int]:
    code_map, exception_map, _ = build_region_code_map()
    records: list[StationSnapshot] = []
    calls = 0
    retries = 0
    for snapshot in SNAPSHOTS:
        tm = station_params(snapshot, key)["tm"]
        raw_path = RAW_ROOT / "_stations" / f"stn_inf_{tm[:8]}.txt"
        if raw_path.exists():
            content = raw_path.read_bytes()

            class CachedResponse:
                status_code = 200

            cached = CachedResponse()
            cached.content = content
            validate_response(cached, minimum_fields=16)  # type: ignore[arg-type]
        else:
            response, attempts = request_kma(
                session,
                STATION_URL,
                station_params(snapshot, key),
                minimum_fields=16,
            )
            calls += 1
            retries += attempts - 1
            content = response.content
            save_bytes_once(raw_path, content)
            time.sleep(REQUEST_DELAY_SECONDS)
        records.extend(parse_station_response(decode_kma(content), snapshot))

    snapshot_frame = pd.DataFrame([record.__dict__ for record in records])
    history_rows: list[dict[str, object]] = []
    mapping_failures: list[dict[str, str]] = []
    for station_id, group in snapshot_frame.groupby("station_id", sort=True):
        mapped: set[tuple[str, str]] = set()
        for law_id in group["law_id"]:
            normalized = str(law_id).strip()
            if normalized in exception_map:
                mapped.add(exception_map[normalized])
            elif normalized[:2] in code_map:
                mapped.add(code_map[normalized[:2]])
        if len(mapped) != 1:
            mapping_failures.append(
                {
                    "station_id": station_id,
                    "station_name": str(group.iloc[-1]["station_name"]),
                    "law_ids": "|".join(sorted(set(group["law_id"].astype(str)))),
                }
            )
            region_id = ""
            region = ""
        else:
            region_id, region = next(iter(mapped))
        latest = group.sort_values("snapshot_date").iloc[-1]
        history_rows.append(
            {
                "station_id": station_id,
                "station_name": latest["station_name"],
                "law_id": latest["law_id"],
                "latitude": latest["latitude"],
                "longitude": latest["longitude"],
                "first_seen": group["snapshot_date"].min(),
                "last_seen": group["snapshot_date"].max(),
                "region_id": region_id,
                "region": region,
                "snapshot_count": group["snapshot_date"].nunique(),
            }
        )
    history = pd.DataFrame(history_rows).sort_values("station_id").reset_index(drop=True)
    STATION_HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    history.to_csv(STATION_HISTORY_PATH, index=False, encoding="utf-8-sig")
    if mapping_failures:
        raise RuntimeError(
            "Station LAW_ID mapping failed: "
            + "; ".join(
                f"{row['station_id']} {row['station_name']} ({row['law_ids']})"
                for row in mapping_failures
            )
        )
    if history["region_id"].nunique() != 17:
        raise RuntimeError("Station history does not cover all 17 regions")
    return history, calls, retries


def read_manifest() -> dict[str, dict[str, str]]:
    if not MANIFEST_PATH.exists():
        return {}
    with MANIFEST_PATH.open("r", encoding="utf-8-sig", newline="") as handle:
        return {row["year_month"]: row for row in csv.DictReader(handle)}


def write_manifest(rows: dict[str, dict[str, object]]) -> None:
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST_PATH.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows[key] for key in sorted(rows))


def collect_monthly_raw(
    session: requests.Session,
    key: str,
    start_month: str,
    end_month: str,
) -> tuple[dict[str, dict[str, object]], int, int]:
    existing = read_manifest()
    manifest: dict[str, dict[str, object]] = {key: value for key, value in existing.items()}
    calls = 0
    retries = 0
    for year_month in month_range(start_month, end_month):
        year = year_month[:4]
        filename = f"{year}/{year_month.replace('-', '')}.txt"
        raw_path = RAW_ROOT / filename
        requested_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        try:
            if raw_path.exists():
                content = raw_path.read_bytes()

                class CachedResponse:
                    status_code = 200

                cached = CachedResponse()
                cached.content = content
                rows = validate_response(cached, minimum_fields=39)  # type: ignore[arg-type]
                attempts = 0
            else:
                response, attempts = request_kma(
                    session,
                    DAILY_RANGE_URL,
                    daily_params(year_month, key),
                    minimum_fields=39,
                )
                content = response.content
                rows = validate_response(response, minimum_fields=39)
                save_bytes_once(raw_path, content)
                calls += 1
                retries += attempts - 1
                time.sleep(REQUEST_DELAY_SECONDS)
            manifest[year_month] = {
                "year_month": year_month,
                "status": "SUCCESS",
                "rows": len(rows),
                "requested_at": requested_at,
                "retry_count": max(attempts - 1, 0),
                "filename": filename,
            }
        except Exception as exc:
            manifest[year_month] = {
                "year_month": year_month,
                "status": "FAILED",
                "rows": 0,
                "requested_at": requested_at,
                "retry_count": MAX_ATTEMPTS - 1,
                "filename": filename,
            }
            write_manifest(manifest)
            raise RuntimeError(f"Collection failed for {year_month}: {type(exc).__name__}") from exc
        write_manifest(manifest)
    return manifest, calls, retries


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-month", default=START_MONTH)
    parser.add_argument("--end-month", default=END_MONTH)
    parser.add_argument("--station-history-only", action="store_true")
    args = parser.parse_args()
    requested_months = month_range(args.start_month, args.end_month)
    if not requested_months or requested_months[0] < START_MONTH or requested_months[-1] > END_MONTH:
        raise ValueError("Requested period must remain within 2018-01 through 2025-12")

    load_dotenv(ENV_PATH, override=False)
    raw_key = os.getenv("KMA_API_KEY", "").strip()
    if not raw_key:
        print("KMA_API_KEY: MISSING")
        return 1
    key = unquote(raw_key) if "%" in raw_key else raw_key

    RAW_ROOT.mkdir(parents=True, exist_ok=True)
    with requests.Session() as session:
        session.headers.update({"User-Agent": "asthma-forecast-national-asos/1.0"})
        history, station_calls, station_retries = collect_station_history(session, key)
        print(f"Station history: {len(history)} unique stations, 17 regions")
        if args.station_history_only:
            print(f"API calls: {station_calls}; retries: {station_retries}")
            return 0
        manifest, daily_calls, daily_retries = collect_monthly_raw(
            session, key, args.start_month, args.end_month
        )

    selected = [manifest[month] for month in requested_months]
    success = sum(row["status"] == "SUCCESS" for row in selected)
    print(f"Requested months: {success}/{len(selected)} SUCCESS")
    print(f"New API calls: {station_calls + daily_calls}")
    print(f"Retries: {station_retries + daily_retries}")
    return 0 if success == len(selected) else 1


if __name__ == "__main__":
    raise SystemExit(main())
