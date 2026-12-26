from __future__ import annotations

import calendar
import sys
from pathlib import Path

import numpy as np
import pandas as pd


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_ROOT = PROJECT_ROOT / "data" / "raw" / "weather" / "asos" / "chungnam"
STATION_FILE = PROJECT_ROOT / "data" / "interim" / "kma_chungnam_asos_stations.csv"
DAILY_OUTPUT = (
    PROJECT_ROOT / "data" / "interim" / "kma_chungnam_asos_daily_2024_2025.csv"
)
STATION_MONTH_OUTPUT = (
    PROJECT_ROOT
    / "data"
    / "interim"
    / "kma_chungnam_asos_station_monthly_2024_2025.csv"
)
MONTHLY_OUTPUT = (
    PROJECT_ROOT / "data" / "interim" / "chungnam_weather_monthly_2024_2025.csv"
)

DAILY_FIELDS = (
    "TM STN WS_AVG WR_DAY WD_MAX WS_MAX WS_MAX_TM WD_INS WS_INS WS_INS_TM "
    "TA_AVG TA_MAX TA_MAX_TM TA_MIN TA_MIN_TM TD_AVG TS_AVG TG_MIN HM_AVG "
    "HM_MIN HM_MIN_TM PV_AVG EV_S EV_L FG_DUR PA_AVG PS_AVG PS_MAX PS_MAX_TM "
    "PS_MIN PS_MIN_TM CA_TOT SS_DAY SS_DUR SS_CMB SI_DAY SI_60M_MAX "
    "SI_60M_MAX_TM RN_DAY"
).split()
CORE_FIELDS = ["TA_AVG", "TA_MIN", "TA_MAX", "HM_AVG", "RN_DAY"]
MISSING_TOKENS = {"", "NA", "N/A", "NULL", "-99", "-99.0", "-999", "-999.0"}
COVERAGE_THRESHOLD = 0.80


def decode_kma(content: bytes) -> str:
    for encoding in ("cp949", "utf-8"):
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue
    return content.decode("cp949", errors="replace")


def parse_value(token: str, field: str) -> float:
    if token.upper() in MISSING_TOKENS:
        return np.nan
    value = float(token)
    # KMA type-01 products use negative sentinels in fields where negatives are
    # physically impossible. Temperature is not mapped at -9 because -9 C is valid.
    if field == "HM_AVG" and not 0 <= value <= 100:
        return np.nan
    if field == "RN_DAY" and value < 0:
        return np.nan
    if field.startswith("TA_") and value < -90:
        return np.nan
    return value


def parse_raw_file(path: Path, station_names: dict[str, str]) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    text = decode_kma(path.read_bytes())
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        values = stripped.split()
        if len(values) < len(DAILY_FIELDS):
            raise ValueError(f"Unexpected field count in {path}")
        record = dict(zip(DAILY_FIELDS, values))
        stn_id = record["STN"]
        if stn_id not in station_names:
            raise ValueError(f"Unexpected station {stn_id} in {path}")
        records.append(
            {
                "date": pd.to_datetime(record["TM"], format="%Y%m%d"),
                "year_month": f"{record['TM'][:4]}-{record['TM'][4:6]}",
                "stn_id": stn_id,
                "station_name": station_names[stn_id],
                **{field: parse_value(record[field], field) for field in CORE_FIELDS},
            }
        )
    return records


def build_daily() -> pd.DataFrame:
    stations = pd.read_csv(STATION_FILE, dtype={"stn_id": str, "law_id": str})
    station_names = dict(zip(stations["stn_id"], stations["station_name"]))
    records: list[dict[str, object]] = []
    for stn_id in stations["stn_id"]:
        files = sorted((RAW_ROOT / stn_id).glob(f"{stn_id}_20*.txt"))
        if len(files) != 24:
            raise ValueError(f"Station {stn_id} has {len(files)} monthly files, expected 24")
        for path in files:
            records.extend(parse_raw_file(path, station_names))
    daily = pd.DataFrame(records).sort_values(["date", "stn_id"]).reset_index(drop=True)
    if daily.duplicated(["date", "stn_id"]).any():
        raise ValueError("Duplicate date/station rows detected")
    daily.to_csv(DAILY_OUTPUT, index=False, encoding="utf-8-sig")
    return daily


def build_station_month(daily: pd.DataFrame) -> pd.DataFrame:
    grouped = daily.groupby(["year_month", "stn_id", "station_name"], as_index=False)
    station_month = grouped.agg(
        station_month_avg_temp=("TA_AVG", "mean"),
        station_month_avg_min_temp=("TA_MIN", "mean"),
        station_month_avg_max_temp=("TA_MAX", "mean"),
        station_month_avg_humidity=("HM_AVG", "mean"),
        station_month_observed_rainfall_sum=("RN_DAY", lambda s: s.sum(min_count=1)),
        valid_temp_days=("TA_AVG", "count"),
        valid_humidity_days=("HM_AVG", "count"),
        valid_rain_days=("RN_DAY", "count"),
        observed_days=("date", "nunique"),
        cold_days=("TA_MIN", lambda s: int((s < 0).sum())),
    )
    station_month["expected_days"] = station_month["year_month"].map(
        lambda ym: calendar.monthrange(int(ym[:4]), int(ym[5:7]))[1]
    )
    station_month["temp_missing_rate"] = 1 - (
        station_month["valid_temp_days"] / station_month["expected_days"]
    )
    station_month["humidity_missing_rate"] = 1 - (
        station_month["valid_humidity_days"] / station_month["expected_days"]
    )
    station_month["rain_missing_rate"] = 1 - (
        station_month["valid_rain_days"] / station_month["expected_days"]
    )
    minimum = station_month["expected_days"] * COVERAGE_THRESHOLD
    station_month["low_coverage"] = (
        (station_month["valid_temp_days"] < minimum)
        | (station_month["valid_humidity_days"] < minimum)
    )
    station_month["low_rain_coverage"] = station_month["valid_rain_days"] < minimum
    # Never coerce missing RN_DAY values to zero. A monthly rainfall total is
    # published only when the station-month meets the stated coverage rule.
    station_month["station_month_total_rainfall"] = station_month[
        "station_month_observed_rainfall_sum"
    ].where(~station_month["low_rain_coverage"])
    station_month.to_csv(STATION_MONTH_OUTPUT, index=False, encoding="utf-8-sig")
    return station_month


def build_province_month(station_month: pd.DataFrame) -> pd.DataFrame:
    usable = station_month.loc[~station_month["low_coverage"]].copy()
    monthly = usable.groupby("year_month", as_index=False).agg(
        avg_temp=("station_month_avg_temp", "mean"),
        avg_min_temp=("station_month_avg_min_temp", "mean"),
        avg_max_temp=("station_month_avg_max_temp", "mean"),
        avg_humidity=("station_month_avg_humidity", "mean"),
        avg_monthly_rainfall=("station_month_total_rainfall", "mean"),
        weather_station_count=("stn_id", "nunique"),
        rainfall_station_count=("station_month_total_rainfall", "count"),
    )
    expected = pd.period_range("2024-01", "2025-12", freq="M").astype(str)
    monthly = monthly.set_index("year_month").reindex(expected).rename_axis("year_month").reset_index()
    monthly.insert(1, "region", "충청남도")
    if len(monthly) != 24 or monthly["year_month"].duplicated().any():
        raise ValueError("Monthly weather coverage is not exactly 24 unique months")
    weather_columns = [
        "avg_temp",
        "avg_min_temp",
        "avg_max_temp",
        "avg_humidity",
        "avg_monthly_rainfall",
        "weather_station_count",
        "rainfall_station_count",
    ]
    required_columns = [
        "avg_temp",
        "avg_min_temp",
        "avg_max_temp",
        "avg_humidity",
        "weather_station_count",
        "rainfall_station_count",
    ]
    if monthly[required_columns].isna().any().any():
        raise ValueError("Monthly temperature/humidity output contains missing values")
    if not monthly["avg_humidity"].between(0, 100).all():
        raise ValueError("Monthly humidity is outside 0-100%")
    if (monthly["avg_monthly_rainfall"].dropna() < 0).any():
        raise ValueError("Monthly rainfall contains negative values")
    monthly.to_csv(MONTHLY_OUTPUT, index=False, encoding="utf-8-sig")
    return monthly


def main() -> int:
    daily = build_daily()
    station_month = build_station_month(daily)
    monthly = build_province_month(station_month)
    print(f"Daily rows: {len(daily)}")
    print(f"Station-month rows: {len(station_month)}")
    print(f"Low-coverage temperature/humidity station-months: {int(station_month['low_coverage'].sum())}")
    print(f"Low-coverage rainfall station-months: {int(station_month['low_rain_coverage'].sum())}")
    print(f"Province-month rows: {len(monthly)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
