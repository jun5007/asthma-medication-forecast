from __future__ import annotations

import argparse
import calendar
import csv
import os
import sys
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from urllib.parse import unquote

import requests
from dotenv import load_dotenv


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_PATH = PROJECT_ROOT / ".env"
RAW_ROOT = PROJECT_ROOT / "data" / "raw" / "weather" / "asos" / "chungnam"
STATION_OUTPUT = (
    PROJECT_ROOT / "data" / "interim" / "kma_chungnam_asos_stations.csv"
)
MANIFEST_OUTPUT = (
    PROJECT_ROOT / "data" / "interim" / "kma_chungnam_asos_collection_manifest.csv"
)

STATION_URL = "https://apihub.kma.go.kr/api/typ01/url/stn_inf.php"
DAILY_RANGE_URL = "https://apihub.kma.go.kr/api/typ01/url/kma_sfcdd3.php"
SNAPSHOTS = {"2024": "202401010000", "2025": "202512312359"}
START_MONTH = "2024-01"
END_MONTH = "2025-12"
REQUEST_DELAY_SECONDS = 0.20
MAX_ATTEMPTS = 3


@dataclass(frozen=True)
class Station:
    stn_id: str
    station_name: str
    lon: float
    lat: float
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


def validate_response(response: requests.Response, minimum_fields: int) -> None:
    if response.status_code != 200:
        raise RuntimeError(f"HTTP {response.status_code}")
    text = decode_kma(response.content)
    lowered = text.lower()
    if any(token in lowered for token in ("forbidden", "unauthorized", "invalid auth")):
        raise RuntimeError("KMA API authentication or authorization error")
    rows = data_lines(text)
    if not rows:
        raise RuntimeError("KMA API returned no data rows")
    if min(len(row.split()) for row in rows) < minimum_fields:
        raise RuntimeError("KMA API returned an unexpected field structure")


def request_kma(
    session: requests.Session,
    url: str,
    params: dict[str, str],
    *,
    minimum_fields: int,
) -> requests.Response:
    last_error: Exception | None = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            response = session.get(url, params=params, timeout=40)
            validate_response(response, minimum_fields)
            return response
        except (requests.RequestException, RuntimeError) as exc:
            last_error = exc
            if attempt < MAX_ATTEMPTS:
                time.sleep(float(attempt))
    raise RuntimeError(str(last_error) if last_error else "KMA request failed")


def parse_station_response(text: str) -> dict[str, Station]:
    stations: dict[str, Station] = {}
    for line in data_lines(text):
        parts = line.split(maxsplit=15)
        if len(parts) < 16:
            continue
        stn_id, lon, lat = parts[0], parts[1], parts[2]
        station_name, law_id, law_addr = parts[10], parts[13], parts[15]
        # Both the official province name and the legal-district code are checked.
        if not law_addr.startswith("충청남도 ") or not law_id.startswith("44"):
            continue
        stations[stn_id] = Station(
            stn_id=stn_id,
            station_name=station_name,
            lon=float(lon),
            lat=float(lat),
            law_id=law_id,
            law_addr=law_addr.strip(),
        )
    return stations


def save_bytes_once(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != content:
            raise RuntimeError(f"Existing raw file differs; not overwritten: {path}")
        return
    path.write_bytes(content)


def month_range(start: str, end: str) -> list[str]:
    start_year, start_month = map(int, start.split("-"))
    end_year, end_month = map(int, end.split("-"))
    values: list[str] = []
    year, month = start_year, start_month
    while (year, month) <= (end_year, end_month):
        values.append(f"{year:04d}-{month:02d}")
        month += 1
        if month == 13:
            year += 1
            month = 1
    return values


def write_station_crosswalk(
    by_year: dict[str, dict[str, Station]],
) -> list[Station]:
    selected_ids = sorted(set().union(*(set(item) for item in by_year.values())), key=int)
    rows: list[dict[str, object]] = []
    selected: list[Station] = []
    for stn_id in selected_ids:
        station = by_year["2025"].get(stn_id) or by_year["2024"][stn_id]
        selected.append(station)
        rows.append(
            {
                "stn_id": station.stn_id,
                "station_name": station.station_name,
                "lon": station.lon,
                "lat": station.lat,
                "law_id": station.law_id,
                "law_addr": station.law_addr,
                "active_2024": stn_id in by_year["2024"],
                "active_2025": stn_id in by_year["2025"],
                "selection_basis": "LAW_ADDR=충청남도 and LAW_ID prefix=44",
            }
        )
    STATION_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with STATION_OUTPUT.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return selected


def collect_station_snapshots(
    session: requests.Session, key: str
) -> tuple[list[Station], dict[str, dict[str, Station]]]:
    by_year: dict[str, dict[str, Station]] = {}
    for year, tm in SNAPSHOTS.items():
        response = request_kma(
            session,
            STATION_URL,
            {"inf": "SFC", "stn": "0", "tm": tm, "help": "0", "authKey": key},
            minimum_fields=16,
        )
        raw_path = RAW_ROOT / "_stations" / f"stn_inf_{tm[:8]}.txt"
        save_bytes_once(raw_path, response.content)
        by_year[year] = parse_station_response(decode_kma(response.content))
        if not by_year[year]:
            raise RuntimeError(f"No Chungcheongnam-do stations found for {year}")
        time.sleep(REQUEST_DELAY_SECONDS)
    return write_station_crosswalk(by_year), by_year


def daily_params(stn_id: str, first_day: date, last_day: date, key: str) -> dict[str, str]:
    return {
        "tm1": first_day.strftime("%Y%m%d"),
        "tm2": last_day.strftime("%Y%m%d"),
        "stn": stn_id,
        "help": "0",
        "mode": "0",
        "authKey": key,
    }


def run_probe(session: requests.Session, station: Station, key: str) -> int:
    response = request_kma(
        session,
        DAILY_RANGE_URL,
        daily_params(station.stn_id, date(2024, 1, 1), date(2024, 1, 3), key),
        minimum_fields=39,
    )
    count = len(data_lines(decode_kma(response.content)))
    if count != 3:
        raise RuntimeError(f"Three-day probe returned {count} rows instead of 3")
    return count


def collect_monthly_raw(
    session: requests.Session,
    stations: list[Station],
    key: str,
) -> list[dict[str, object]]:
    manifest: list[dict[str, object]] = []
    for station in stations:
        station_dir = RAW_ROOT / station.stn_id
        station_dir.mkdir(parents=True, exist_ok=True)
        for year_month in month_range(START_MONTH, END_MONTH):
            year, month = map(int, year_month.split("-"))
            first_day = date(year, month, 1)
            last_day = date(year, month, calendar.monthrange(year, month)[1])
            raw_path = station_dir / f"{station.stn_id}_{year}{month:02d}.txt"
            started = time.perf_counter()
            status = "SUCCESS"
            error = ""
            row_count = 0
            try:
                if raw_path.exists():
                    content = raw_path.read_bytes()
                    class CachedResponse:
                        status_code = 200
                    cached = CachedResponse()
                    cached.content = content
                    validate_response(cached, minimum_fields=39)  # type: ignore[arg-type]
                else:
                    response = request_kma(
                        session,
                        DAILY_RANGE_URL,
                        daily_params(station.stn_id, first_day, last_day, key),
                        minimum_fields=39,
                    )
                    content = response.content
                    save_bytes_once(raw_path, content)
                row_count = len(data_lines(decode_kma(content)))
            except Exception as exc:  # concise sanitized manifest; secrets are never included
                status = "FAILED"
                error = type(exc).__name__
            manifest.append(
                {
                    "stn_id": station.stn_id,
                    "station_name": station.station_name,
                    "year_month": year_month,
                    "status": status,
                    "rows": row_count,
                    "elapsed_seconds": round(time.perf_counter() - started, 3),
                    "error_type": error,
                }
            )
            if status == "FAILED":
                raise RuntimeError(
                    f"Collection failed for station {station.stn_id}, {year_month}"
                )
            time.sleep(REQUEST_DELAY_SECONDS)
    with MANIFEST_OUTPUT.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe-only", action="store_true")
    args = parser.parse_args()

    load_dotenv(ENV_PATH, override=False)
    raw_key = os.getenv("KMA_API_KEY", "").strip()
    if not raw_key:
        print("KMA_API_KEY: MISSING")
        return 1
    key = unquote(raw_key) if "%" in raw_key else raw_key

    RAW_ROOT.mkdir(parents=True, exist_ok=True)
    with requests.Session() as session:
        session.headers.update({"User-Agent": "asthma-forecast-kma-validation/1.0"})
        stations, by_year = collect_station_snapshots(session, key)
        probe_rows = run_probe(session, stations[0], key)
        print(f"Chungnam ASOS stations: {len(stations)}")
        print("Stations: " + ", ".join(f"{s.station_name}({s.stn_id})" for s in stations))
        print(f"Station list changed: {set(by_year['2024']) != set(by_year['2025'])}")
        print(f"Three-day probe rows: {probe_rows}")
        if args.probe_only:
            return 0
        manifest = collect_monthly_raw(session, stations, key)

    success = sum(row["status"] == "SUCCESS" for row in manifest)
    print(f"Daily-range calls: {success}/{len(manifest)} SUCCESS")
    return 0 if success == len(manifest) else 1


if __name__ == "__main__":
    raise SystemExit(main())
