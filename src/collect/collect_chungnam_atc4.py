from __future__ import annotations

import argparse
import os
import sys
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import unquote

import pandas as pd
import requests
from dotenv import load_dotenv


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_PATH = PROJECT_ROOT / ".env"
CROSSWALK_PATH = PROJECT_ROOT / "config" / "region_crosswalk.csv"
RAW_ROOT = PROJECT_ROOT / "data" / "raw" / "hira_drug" / "regional"
HIRA_URL = (
    "https://apis.data.go.kr/B551182/"
    "msupUserInfoService1.2/getAtcStp4AreaList1.2"
)
ATC4_CODES = ("R03AK", "R03DC")
START_MONTH = "202401"
END_MONTH = "202512"
NUM_OF_ROWS = 5000
MAX_RETRIES = 3
REQUEST_DELAY_SECONDS = 0.12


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


def load_key() -> str:
    load_dotenv(ENV_PATH, override=False)
    raw = os.getenv("DATA_GO_KR_API_KEY", "").strip()
    if not raw:
        raise RuntimeError("DATA_GO_KR_API_KEY is missing")
    return unquote(raw) if "%" in raw else raw


def load_regions() -> list[dict[str, str]]:
    frame = pd.read_csv(CROSSWALK_PATH, dtype=str, encoding="utf-8-sig")
    frame = frame.loc[frame["current_status"].eq("current")].copy()
    if frame["hira_sggu_code"].duplicated().any():
        raise RuntimeError("Duplicate HIRA region code in crosswalk")
    if len(frame) != 16 or set(frame["hira_sido_code"]) != {"340000"}:
        raise RuntimeError("Expected 16 current Chungnam HIRA regions")
    return frame.fillna("").to_dict("records")


def raw_path(atc4: str, month: str, sggu_code: str, page: int = 1) -> Path:
    suffix = "" if page == 1 else f"_p{page:03d}"
    return RAW_ROOT / atc4 / f"{atc4}_{month}_{sggu_code}{suffix}.xml"


def parse_status(content: bytes) -> tuple[str, str, int]:
    root = ET.fromstring(content)
    code = (root.findtext(".//resultCode") or "").strip()
    message = (root.findtext(".//resultMsg") or "").strip()
    total = int((root.findtext(".//totalCount") or "0").strip() or 0)
    return code, message, total


def request_page(
    key: str,
    atc4: str,
    month: str,
    sido_code: str,
    sggu_code: str,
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
        "sidoCd": sido_code,
        "sgguCd": sggu_code,
    }
    last_reason = ""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = requests.get(HIRA_URL, params=params, timeout=60)
            if response.status_code != 200:
                last_reason = f"HTTP {response.status_code}"
                raise RuntimeError(last_reason)
            code, message, total = parse_status(response.content)
            if code != "00":
                last_reason = f"HIRA {code or 'UNKNOWN'}: {message or 'no message'}"
                raise RuntimeError(last_reason)
            return response.content, total
        except (requests.RequestException, ET.ParseError, RuntimeError) as exc:
            last_reason = str(exc) or last_reason
            if attempt == MAX_RETRIES:
                raise RuntimeError(
                    f"Request failed for {atc4} {month} {sggu_code}: {last_reason}"
                ) from None
            time.sleep(attempt)
    raise AssertionError("unreachable")


def save_raw(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(content)
    temporary.replace(path)


def collect_one(
    key: str, atc4: str, month: str, region: dict[str, str]
) -> dict[str, object]:
    path = raw_path(atc4, month, region["hira_sggu_code"])
    if path.exists():
        content = path.read_bytes()
        code, message, total = parse_status(content)
        if code != "00":
            raise RuntimeError(f"Invalid cached response: {path.name}: {message}")
        source = "cached"
    else:
        content, total = request_page(
            key,
            atc4,
            month,
            region["hira_sido_code"],
            region["hira_sggu_code"],
            1,
        )
        save_raw(path, content)
        source = "downloaded"
        time.sleep(REQUEST_DELAY_SECONDS)

    pages = max(1, (total + NUM_OF_ROWS - 1) // NUM_OF_ROWS)
    for page in range(2, pages + 1):
        page_path = raw_path(atc4, month, region["hira_sggu_code"], page)
        if page_path.exists():
            code, message, _ = parse_status(page_path.read_bytes())
            if code != "00":
                raise RuntimeError(f"Invalid cached response: {page_path.name}: {message}")
            continue
        page_content, _ = request_page(
            key,
            atc4,
            month,
            region["hira_sido_code"],
            region["hira_sggu_code"],
            page,
        )
        save_raw(page_path, page_content)
        time.sleep(REQUEST_DELAY_SECONDS)

    return {
        "atc4": atc4,
        "month": month,
        "sggu_code": region["hira_sggu_code"],
        "rows": total,
        "source": source,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Collect HIRA ATC4 regional usage for current Chungnam districts."
    )
    parser.add_argument("--probe", action="store_true", help="Collect 2024-01 only")
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()

    key = load_key()
    regions = load_regions()
    months = ["202401"] if args.probe else month_range(START_MONTH, END_MONTH)
    tasks = [
        (atc4, month, region)
        for atc4 in ATC4_CODES
        for month in months
        for region in regions
    ]
    completed = downloaded = raw_rows = 0
    print(
        f"Tasks: {len(tasks)} ({len(ATC4_CODES)} ATC4 x "
        f"{len(months)} months x {len(regions)} HIRA districts)"
    )

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(collect_one, key, atc4, month, region): (
                atc4,
                month,
                region["hira_sggu_code"],
            )
            for atc4, month, region in tasks
        }
        for future in as_completed(futures):
            atc4, month, sggu = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                print(f"FAILED {atc4} {month} {sggu}: {exc}")
                return 1
            completed += 1
            downloaded += int(result["source"] == "downloaded")
            raw_rows += int(result["rows"])
            if completed % 25 == 0 or completed == len(tasks):
                print(f"Progress: {completed}/{len(tasks)}")

    print(f"Completed requests: {completed}")
    print(f"Downloaded now: {downloaded}")
    print(f"Raw API rows reported: {raw_rows}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
