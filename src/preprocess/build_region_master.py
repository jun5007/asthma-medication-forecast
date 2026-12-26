from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REGION_PATH = PROJECT_ROOT / "config" / "region_master_sido.csv"
CALENDAR_PATH = PROJECT_ROOT / "config" / "calendar_monthly_2018_2025.csv"
PANEL_PATH = (
    PROJECT_ROOT / "data" / "interim" / "master_panel_sido_month_2018_2025.csv"
)


REGIONS = [
    ("KR-11", "서울특별시", "서울", "서울특별시", "서울특별시", "서울", "11", ""),
    ("KR-26", "부산광역시", "부산", "부산광역시", "부산광역시", "부산", "26", ""),
    ("KR-27", "대구광역시", "대구", "대구광역시", "대구광역시", "대구", "27", ""),
    ("KR-28", "인천광역시", "인천", "인천광역시", "인천광역시", "인천", "28", ""),
    ("KR-29", "광주광역시", "광주", "광주광역시", "광주광역시", "광주", "29", ""),
    ("KR-30", "대전광역시", "대전", "대전광역시", "대전광역시", "대전", "30", ""),
    ("KR-31", "울산광역시", "울산", "울산광역시", "울산광역시", "울산", "31", ""),
    ("KR-36", "세종특별자치시", "세종", "세종특별자치시", "세종특별자치시", "세종", "36", ""),
    ("KR-41", "경기도", "경기", "경기도", "경기도", "경기", "41", ""),
    ("KR-42", "강원특별자치도", "강원", "강원특별자치도", "강원특별자치도", "강원", "51", "42"),
    ("KR-43", "충청북도", "충북", "충청북도", "충청북도", "충북", "43", ""),
    ("KR-44", "충청남도", "충남", "충청남도", "충청남도", "충남", "44", ""),
    ("KR-45", "전북특별자치도", "전북", "전북특별자치도", "전북특별자치도", "전북", "52", "45"),
    ("KR-46", "전라남도", "전남", "전라남도", "전라남도", "전남", "46", ""),
    ("KR-47", "경상북도", "경북", "경상북도", "경상북도", "경북", "47", ""),
    ("KR-48", "경상남도", "경남", "경상남도", "경상남도", "경남", "48", ""),
    ("KR-50", "제주특별자치도", "제주", "제주특별자치도", "제주특별자치도", "제주", "50", ""),
]


def build_region_master() -> pd.DataFrame:
    columns = [
        "region_id",
        "region_name",
        "region_name_hira",
        "region_name_kosis",
        "region_name_kma",
        "region_name_airkorea",
        "kosis_region_code_current",
        "kosis_region_code_legacy",
    ]
    frame = pd.DataFrame(REGIONS, columns=columns)
    frame["region_aliases"] = frame.apply(
        lambda row: "|".join(
            dict.fromkeys(
                value
                for value in (
                    row["region_name"],
                    row["region_name_hira"],
                    row["region_name_kosis"],
                    "강원도" if row["region_id"] == "KR-42" else "",
                    "전라북도" if row["region_id"] == "KR-45" else "",
                )
                if value
            )
        ),
        axis=1,
    )
    if len(frame) != 17 or frame["region_id"].nunique() != 17:
        raise RuntimeError("Region master must contain exactly 17 unique regions")
    for column in ("region_name", "region_name_hira", "region_name_kosis"):
        if frame[column].duplicated().any() or frame[column].isna().any():
            raise RuntimeError(f"Invalid region mapping column: {column}")
    return frame


def build_calendar() -> pd.DataFrame:
    months = pd.period_range("2018-01", "2025-12", freq="M")
    frame = pd.DataFrame({"year_month": months.astype(str)})
    frame["year"] = months.year.astype(int)
    frame["month"] = months.month.astype(int)
    frame["quarter"] = "Q" + months.quarter.astype(str)
    season_map = {
        12: "winter",
        1: "winter",
        2: "winter",
        3: "spring",
        4: "spring",
        5: "spring",
        6: "summer",
        7: "summer",
        8: "summer",
        9: "autumn",
        10: "autumn",
        11: "autumn",
    }
    frame["season"] = frame["month"].map(season_map)
    if len(frame) != 96 or frame["year_month"].nunique() != 96:
        raise RuntimeError("Calendar must contain exactly 96 unique months")
    return frame


def build_panel(regions: pd.DataFrame, calendar: pd.DataFrame) -> pd.DataFrame:
    panel = calendar.merge(
        regions[["region_id", "region_name"]], how="cross", validate="many_to_many"
    ).rename(columns={"region_name": "region"})
    panel = panel[
        ["year_month", "year", "month", "quarter", "season", "region_id", "region"]
    ].sort_values(["year_month", "region_id"], ignore_index=True)
    checks = {
        "rows": len(panel),
        "regions": panel["region_id"].nunique(),
        "months": panel["year_month"].nunique(),
        "duplicates": int(panel.duplicated(["region_id", "year_month"]).sum()),
    }
    expected = {"rows": 1632, "regions": 17, "months": 96, "duplicates": 0}
    if checks != expected:
        raise RuntimeError(f"Master panel validation failed: {checks}")
    return panel


def main() -> int:
    regions = build_region_master()
    calendar = build_calendar()
    panel = build_panel(regions, calendar)
    REGION_PATH.parent.mkdir(parents=True, exist_ok=True)
    PANEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    regions.to_csv(REGION_PATH, index=False, encoding="utf-8-sig")
    calendar.to_csv(CALENDAR_PATH, index=False, encoding="utf-8-sig")
    panel.to_csv(PANEL_PATH, index=False, encoding="utf-8-sig")
    print(f"Regions: {len(regions)}")
    print(f"Months: {len(calendar)}")
    print(f"Master panel rows: {len(panel)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
