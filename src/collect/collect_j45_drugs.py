from __future__ import annotations

import argparse
import os
import sys
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import unquote

import requests
from dotenv import load_dotenv


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_PATH = PROJECT_ROOT / ".env"
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "hira_drug" / "api_j45"
HIRA_URL = (
    "https://apis.data.go.kr/B551182/"
    "msupUserInfoService1.2/getAtcStp4SickList1.2"
)

# Selected after a two-month screen of all R03 ATC4 groups present in the
# project mapping file. These cover major asthma controller, combination,
# systemic and severe-asthma treatment groups without querying all ATC codes.
ATC4_CODES = ("R03AK", "R03BA", "R03CC", "R03DA", "R03DC", "R03DX")
START_MONTH = "202401"
END_MONTH = "202512"
NUM_OF_ROWS = 5000
MAX_WORKERS = 2
REQUEST_DELAY_SECONDS = 0.15
MAX_RETRIES = 3


def month_range(start: str, end: str) -> list[str]:
    year, month = int(start[:4]), int(start[4:])
    end_year, end_month = int(end[:4]), int(end[4:])
    result: list[str] = []
    while (year, month) <= (end_year, end_month):
        result.append(f"{year:04d}{month:02d}")
        month += 1
        if month == 13:
            year += 1
            month = 1
    return result


def load_service_key() -> str:
    load_dotenv(ENV_PATH, override=False)
    raw = os.getenv("DATA_GO_KR_API_KEY", "").strip()
    if not raw:
        raise RuntimeError("DATA_GO_KR_API_KEY is missing")
    return unquote(raw) if "%" in raw else raw


def response_status(content: bytes) -> tuple[str, int]:
    root = ET.fromstring(content)
    code = (
        root.findtext(".//resultCode")
        or root.findtext(".//returnReasonCode")
        or ""
    ).strip()
    total = int((root.findtext(".//totalCount") or "0").strip() or 0)
    return code, total


def raw_path(atc4: str, month: str, page: int) -> Path:
    return RAW_DIR / f"j45_{atc4}_{month}_p{page:03d}.xml"


def request_page(
    key: str,
    atc4: str,
    month: str,
    page: int,
) -> tuple[bytes, int]:
    params = {
        "ServiceKey": key,
        "numOfRows": NUM_OF_ROWS,
        "pageNo": page,
        "diagYm": month,
        "atcStep4Cd": atc4,
        "insupTp": "0",
        "cpmdPrscTp": "01",
    }
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = requests.get(HIRA_URL, params=params, timeout=60)
            if response.status_code != 200:
                raise RuntimeError(f"HTTP {response.status_code}")
            code, total = response_status(response.content)
            if code != "00":
                raise RuntimeError(f"HIRA result code {code or 'UNKNOWN'}")
            return response.content, total
        except (requests.RequestException, ET.ParseError, RuntimeError):
            if attempt == MAX_RETRIES:
                raise RuntimeError(
                    f"Request failed for {atc4} {month} page {page}"
                ) from None
            time.sleep(attempt)
    raise AssertionError("unreachable")


def save_raw(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(content)
    temporary.replace(path)


def collect_one(key: str, atc4: str, month: str) -> dict[str, object]:
    first_path = raw_path(atc4, month, 1)
    if first_path.exists():
        content = first_path.read_bytes()
        code, total = response_status(content)
        if code != "00":
            raise RuntimeError(f"Invalid cached response: {first_path.name}")
        source = "cached"
    else:
        content, total = request_page(key, atc4, month, 1)
        save_raw(first_path, content)
        source = "downloaded"
        time.sleep(REQUEST_DELAY_SECONDS)

    pages = max(1, (total + NUM_OF_ROWS - 1) // NUM_OF_ROWS)
    for page in range(2, pages + 1):
        path = raw_path(atc4, month, page)
        if path.exists():
            code, _ = response_status(path.read_bytes())
            if code != "00":
                raise RuntimeError(f"Invalid cached response: {path.name}")
            continue
        page_content, _ = request_page(key, atc4, month, page)
        save_raw(path, page_content)
        time.sleep(REQUEST_DELAY_SECONDS)

    return {
        "atc4": atc4,
        "month": month,
        "pages": pages,
        "total_rows": total,
        "source": source,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Collect minimal HIRA ATC4-by-disease responses for J45."
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=MAX_WORKERS,
        choices=(1, 2),
        help="At most two concurrent requests.",
    )
    args = parser.parse_args()

    key = load_service_key()
    months = month_range(START_MONTH, END_MONTH)
    tasks = [(code, month) for code in ATC4_CODES for month in months]
    completed = 0
    downloaded = 0

    print(
        f"Collecting {len(ATC4_CODES)} ATC4 groups across "
        f"{len(months)} months ({len(tasks)} requests before caching)."
    )

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(collect_one, key, code, month): (code, month)
            for code, month in tasks
        }
        for future in as_completed(futures):
            code, month = futures[future]
            try:
                result = future.result()
            except RuntimeError as exc:
                print(f"FAILED {code} {month}: {exc}")
                return 1
            completed += 1
            downloaded += int(result["source"] == "downloaded")
            print(
                f"[{completed:03d}/{len(tasks):03d}] "
                f"{code} {month} {result['source']}"
            )

    print(f"Completed: {completed}")
    print(f"Downloaded now: {downloaded}")
    print(f"Raw directory: {RAW_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())