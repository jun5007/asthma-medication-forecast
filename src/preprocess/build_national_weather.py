from __future__ import annotations

import calendar
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_ROOT = PROJECT_ROOT / "data" / "raw" / "weather" / "asos" / "national"
MANIFEST_PATH = (
    PROJECT_ROOT / "data" / "interim" / "kma_asos_national_collection_manifest.csv"
)
STATION_HISTORY_PATH = (
    PROJECT_ROOT / "data" / "interim" / "kma_asos_station_history_2018_2025.csv"
)
REGION_MASTER_PATH = PROJECT_ROOT / "config" / "region_master_sido.csv"
DAILY_OUTPUT = (
    PROJECT_ROOT / "data" / "interim" / "kma_asos_national_daily_2018_2025.csv"
)
STATION_MONTH_OUTPUT = (
    PROJECT_ROOT / "data" / "interim" / "kma_asos_station_monthly_2018_2025.csv"
)
MONTHLY_OUTPUT = (
    PROJECT_ROOT / "data" / "interim" / "weather_sido_monthly_2018_2025.csv"
)
CHUNGNAM_WEATHER_PATH = (
    PROJECT_ROOT / "data" / "interim" / "chungnam_weather_monthly_2024_2025.csv"
)
CHUNGNAM_POC_PATH = (
    PROJECT_ROOT / "data" / "processed" / "j45_chungnam_poc_v4_air.csv"
)

DAILY_FIELDS = (
    "TM STN WS_AVG WR_DAY WD_MAX WS_MAX WS_MAX_TM WD_INS WS_INS WS_INS_TM "
    "TA_AVG TA_MAX TA_MAX_TM TA_MIN TA_MIN_TM TD_AVG TS_AVG TG_MIN HM_AVG "
    "HM_MIN HM_MIN_TM PV_AVG EV_S EV_L FG_DUR PA_AVG PS_AVG PS_MAX PS_MAX_TM "
    "PS_MIN PS_MIN_TM CA_TOT SS_DAY SS_DUR SS_CMB SI_DAY SI_60M_MAX "
    "SI_60M_MAX_TM RN_DAY"
).split()
CORE_MAP = {
    "TA_AVG": "avg_temp",
    "TA_MIN": "min_temp",
    "TA_MAX": "max_temp",
    "HM_AVG": "avg_humidity",
}
MISSING_TOKENS = {"", "NA", "N/A", "NULL", "-99", "-99.0", "-999", "-999.0"}
COVERAGE_THRESHOLD = 0.80
EXPECTED_MONTHS = pd.period_range("2018-01", "2025-12", freq="M").astype(str).tolist()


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
    if field == "HM_AVG" and not 0 <= value <= 100:
        return np.nan
    if field.startswith("TA_") and value < -90:
        return np.nan
    return value


def parse_raw_file(
    path: Path, station_lookup: dict[str, dict[str, str]], expected_month: str
) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for line in decode_kma(path.read_bytes()).splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        values = stripped.split()
        if len(values) < len(DAILY_FIELDS):
            raise RuntimeError(f"Unexpected field count: {path}")
        raw = dict(zip(DAILY_FIELDS, values))
        station_id = raw["STN"]
        if station_id not in station_lookup:
            raise RuntimeError(f"Station {station_id} is missing from station history")
        year_month = f"{raw['TM'][:4]}-{raw['TM'][4:6]}"
        if year_month != expected_month:
            raise RuntimeError(f"Month mismatch in raw file: {path}")
        metadata = station_lookup[station_id]
        records.append(
            {
                "date": pd.to_datetime(raw["TM"], format="%Y%m%d"),
                "station_id": station_id,
                "station_name": metadata["station_name"],
                "region_id": metadata["region_id"],
                "region": metadata["region"],
                **{
                    output_name: parse_value(raw[field], field)
                    for field, output_name in CORE_MAP.items()
                },
            }
        )
    return records


def build_daily() -> tuple[pd.DataFrame, dict[str, object]]:
    manifest = pd.read_csv(MANIFEST_PATH, encoding="utf-8-sig", dtype=str).fillna("")
    if len(manifest) != 96 or set(manifest["year_month"]) != set(EXPECTED_MONTHS):
        raise RuntimeError("Collection manifest must contain all 96 months")
    if set(manifest["status"]) != {"SUCCESS"}:
        raise RuntimeError("Collection manifest contains a failed month")
    stations = pd.read_csv(
        STATION_HISTORY_PATH,
        encoding="utf-8-sig",
        dtype={"station_id": str, "law_id": str},
    ).fillna("")
    if stations["station_id"].duplicated().any() or stations["region_id"].eq("").any():
        raise RuntimeError("Station history contains duplicates or unmapped stations")
    station_lookup = stations.set_index("station_id")[
        ["station_name", "region_id", "region"]
    ].to_dict(orient="index")

    records: list[dict[str, object]] = []
    for row in manifest.sort_values("year_month").itertuples(index=False):
        path = RAW_ROOT / row.filename
        if not path.exists():
            raise RuntimeError(f"Missing raw file: {row.filename}")
        records.extend(parse_raw_file(path, station_lookup, row.year_month))
    daily = pd.DataFrame(records).sort_values(["date", "station_id"]).reset_index(drop=True)
    duplicate_count = int(daily.duplicated(["date", "station_id"]).sum())
    unknown_regions = int(daily["region_id"].eq("").sum())
    max_below_min = int(
        (daily["max_temp"].notna() & daily["min_temp"].notna() & (daily["max_temp"] < daily["min_temp"])).sum()
    )
    humidity_outside = int(
        (~daily["avg_humidity"].between(0, 100) & daily["avg_humidity"].notna()).sum()
    )
    date_min = daily["date"].min()
    date_max = daily["date"].max()
    if duplicate_count or unknown_regions or max_below_min or humidity_outside:
        raise RuntimeError(
            "Daily validation failed: "
            f"duplicates={duplicate_count}, unmapped={unknown_regions}, "
            f"max_below_min={max_below_min}, humidity_outside={humidity_outside}"
        )
    if date_min != pd.Timestamp("2018-01-01") or date_max != pd.Timestamp("2025-12-31"):
        raise RuntimeError(f"Unexpected daily date range: {date_min} to {date_max}")
    daily.to_csv(DAILY_OUTPUT, index=False, encoding="utf-8-sig")
    summary = {
        "rows": len(daily),
        "date_min": date_min.strftime("%Y-%m-%d"),
        "date_max": date_max.strftime("%Y-%m-%d"),
        "stations": daily["station_id"].nunique(),
        "temperature_missing": int(
            daily[["avg_temp", "min_temp", "max_temp"]].isna().sum().sum()
        ),
        "humidity_missing": int(daily["avg_humidity"].isna().sum()),
        "duplicates": duplicate_count,
        "max_below_min": max_below_min,
        "humidity_outside": humidity_outside,
    }
    return daily, summary


def build_station_month(daily: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    daily = daily.copy()
    daily["year_month"] = daily["date"].dt.to_period("M").astype(str)
    station_month = (
        daily.groupby(
            ["year_month", "station_id", "station_name", "region_id", "region"],
            as_index=False,
        )
        .agg(
            station_month_avg_temp=("avg_temp", "mean"),
            station_month_avg_min_temp=("min_temp", "mean"),
            station_month_avg_max_temp=("max_temp", "mean"),
            station_month_avg_humidity=("avg_humidity", "mean"),
            valid_temp_days=("avg_temp", "count"),
            valid_min_temp_days=("min_temp", "count"),
            valid_max_temp_days=("max_temp", "count"),
            valid_humidity_days=("avg_humidity", "count"),
            observed_days=("date", "nunique"),
        )
        .sort_values(["year_month", "region_id", "station_id"])
        .reset_index(drop=True)
    )
    station_month["expected_days"] = station_month["year_month"].map(
        lambda value: calendar.monthrange(int(value[:4]), int(value[5:7]))[1]
    )
    station_month["temp_coverage"] = (
        station_month["valid_temp_days"] / station_month["expected_days"]
    )
    station_month["humidity_coverage"] = (
        station_month["valid_humidity_days"] / station_month["expected_days"]
    )
    minimum = station_month["expected_days"] * COVERAGE_THRESHOLD
    station_month["station_month_valid"] = (
        (station_month["valid_temp_days"] >= minimum)
        & (station_month["valid_humidity_days"] >= minimum)
    )
    station_month.to_csv(STATION_MONTH_OUTPUT, index=False, encoding="utf-8-sig")
    summary = {
        "rows": len(station_month),
        "coverage_below_threshold": int((~station_month["station_month_valid"]).sum()),
        "excluded_station_months": int((~station_month["station_month_valid"]).sum()),
        "missing_monthly_values": int(
            station_month[
                [
                    "station_month_avg_temp",
                    "station_month_avg_min_temp",
                    "station_month_avg_max_temp",
                    "station_month_avg_humidity",
                ]
            ]
            .isna()
            .sum()
            .sum()
        ),
    }
    return station_month, summary


def build_sido_month(
    station_month: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, object], pd.DataFrame]:
    usable = station_month.loc[station_month["station_month_valid"]].copy()
    aggregated = usable.groupby(["year_month", "region_id", "region"], as_index=False).agg(
        avg_temp=("station_month_avg_temp", "mean"),
        avg_min_temp=("station_month_avg_min_temp", "mean"),
        avg_max_temp=("station_month_avg_max_temp", "mean"),
        avg_humidity=("station_month_avg_humidity", "mean"),
        weather_station_count=("station_id", "nunique"),
        temp_station_count=("station_month_avg_temp", "count"),
        humidity_station_count=("station_month_avg_humidity", "count"),
    )
    master = pd.read_csv(REGION_MASTER_PATH, encoding="utf-8-sig", dtype=str)
    grid = pd.MultiIndex.from_product(
        [EXPECTED_MONTHS, master["region_id"]], names=["year_month", "region_id"]
    ).to_frame(index=False)
    grid = grid.merge(
        master[["region_id", "region_name"]].rename(columns={"region_name": "region"}),
        on="region_id",
        how="left",
        validate="many_to_one",
    )
    monthly = grid.merge(
        aggregated.drop(columns="region"),
        on=["year_month", "region_id"],
        how="left",
        validate="one_to_one",
    ).sort_values(["year_month", "region_id"]).reset_index(drop=True)
    if len(monthly) != 1632 or monthly.duplicated(["year_month", "region_id"]).any():
        raise RuntimeError("Sido-month grid validation failed")
    monthly.to_csv(MONTHLY_OUTPUT, index=False, encoding="utf-8-sig")

    count_grid = grid.merge(
        usable.groupby(["year_month", "region_id"])["station_id"]
        .nunique()
        .rename("station_count")
        .reset_index(),
        on=["year_month", "region_id"],
        how="left",
        validate="one_to_one",
    )
    count_grid["station_count"] = count_grid["station_count"].fillna(0)
    monthly_count_summary = (
        count_grid.groupby(["region_id", "region"])["station_count"]
        .agg(min_monthly_stations="min", max_monthly_stations="max")
        .reset_index()
    )
    yearly = (
        usable.assign(year=usable["year_month"].str[:4])
        .groupby(["region_id", "region", "year"])["station_id"]
        .nunique()
        .unstack("year")
        .reset_index()
    )
    station_coverage = monthly_count_summary.merge(
        yearly[["region_id", "region", "2018", "2025"]],
        on=["region_id", "region"],
        how="left",
        validate="one_to_one",
    ).rename(columns={"2018": "stations_2018", "2025": "stations_2025"})
    station_coverage[["stations_2018", "stations_2025"]] = station_coverage[
        ["stations_2018", "stations_2025"]
    ].fillna(0)
    summary = {
        "rows": len(monthly),
        "regions": monthly["region_id"].nunique(),
        "months": monthly["year_month"].nunique(),
        "duplicates": int(monthly.duplicated(["year_month", "region_id"]).sum()),
        "coverage": {
            column: int(monthly[column].notna().sum())
            for column in ["avg_temp", "avg_min_temp", "avg_max_temp", "avg_humidity"]
        },
    }
    return monthly, summary, station_coverage


def chungnam_crosscheck(monthly: pd.DataFrame) -> dict[str, object]:
    if CHUNGNAM_WEATHER_PATH.exists():
        old = pd.read_csv(CHUNGNAM_WEATHER_PATH, encoding="utf-8-sig", dtype={"year_month": str})
    else:
        old = pd.read_csv(CHUNGNAM_POC_PATH, encoding="utf-8-sig", dtype={"year_month": str})
    new = monthly.loc[
        monthly["region_id"].eq("KR-44")
        & monthly["year_month"].between("2024-01", "2025-12")
    ]
    compared = old.merge(new, on="year_month", how="inner", suffixes=("_old", "_new"))
    if len(compared) != 24:
        raise RuntimeError("Chungnam weather comparison must contain 24 months")
    result: dict[str, object] = {"months": 24, "metrics": {}}
    for column in [
        "avg_temp",
        "avg_min_temp",
        "avg_max_temp",
        "avg_humidity",
        "weather_station_count",
    ]:
        delta = compared[f"{column}_new"] - compared[f"{column}_old"]
        tolerance = 0.0 if column == "weather_station_count" else 1e-10
        result["metrics"][column] = {
            "matched": int(delta.abs().le(tolerance).sum()),
            "mismatched": int(delta.abs().gt(tolerance).sum()),
            "max_abs_difference": float(delta.abs().max()),
        }
    return result


def main() -> int:
    daily, daily_summary = build_daily()
    station_month, station_summary = build_station_month(daily)
    monthly, monthly_summary, station_coverage = build_sido_month(station_month)
    result = {
        "daily": daily_summary,
        "station_month": station_summary,
        "sido_month": monthly_summary,
        "station_coverage": station_coverage.to_dict(orient="records"),
        "chungnam_crosscheck": chungnam_crosscheck(monthly),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
