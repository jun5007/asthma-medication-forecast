from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PANEL_V2_PATH = (
    PROJECT_ROOT / "data" / "processed" / "national_j45_panel_v2_drug.csv"
)
WEATHER_PATH = (
    PROJECT_ROOT / "data" / "interim" / "weather_sido_monthly_2018_2025.csv"
)
OUTPUT_PATH = (
    PROJECT_ROOT / "data" / "processed" / "national_j45_panel_v3_weather.csv"
)

WEATHER_COLUMNS = [
    "avg_temp",
    "avg_min_temp",
    "avg_max_temp",
    "avg_humidity",
    "weather_station_count",
    "temp_station_count",
    "humidity_station_count",
]
CORRELATION_PAIRS = {
    "j45_per_1000_vs_avg_temp": ("j45_patients_per_1000", "avg_temp"),
    "R03AK_per_1000_vs_avg_temp": ("R03AK_usage_per_1000", "avg_temp"),
    "R03DC_per_1000_vs_avg_temp": ("R03DC_usage_per_1000", "avg_temp"),
}


def correlations(frame: pd.DataFrame) -> dict[str, dict[str, float | int]]:
    result: dict[str, dict[str, float | int]] = {}
    for label, (left, right) in CORRELATION_PAIRS.items():
        pair = frame[[left, right]].dropna()
        result[label] = {
            "n": int(len(pair)),
            "pearson": float(pair[left].corr(pair[right], method="pearson")),
            "spearman": float(pair[left].corr(pair[right], method="spearman")),
        }
    return result


def describe(series: pd.Series) -> dict[str, float]:
    return {
        "minimum": float(series.min()),
        "maximum": float(series.max()),
        "mean": float(series.mean()),
    }


def main() -> int:
    panel = pd.read_csv(
        PANEL_V2_PATH,
        encoding="utf-8-sig",
        dtype={"year_month": str, "region_id": str},
    )
    weather = pd.read_csv(
        WEATHER_PATH,
        encoding="utf-8-sig",
        dtype={"year_month": str, "region_id": str},
    )
    key = ["year_month", "region_id"]
    if panel.duplicated(key).any() or weather.duplicated(key).any():
        raise RuntimeError("Duplicate merge key found")
    if len(panel) != 1632 or len(weather) != 1632:
        raise RuntimeError("Panel and weather must each contain 1,632 rows")
    if not panel[key].sort_values(key).reset_index(drop=True).equals(
        weather[key].sort_values(key).reset_index(drop=True)
    ):
        raise RuntimeError("Panel and weather keys do not match")
    region_check = panel[[*key, "region"]].merge(
        weather[[*key, "region"]], on=key, how="inner", suffixes=("_panel", "_weather")
    )
    if not region_check["region_panel"].eq(region_check["region_weather"]).all():
        raise RuntimeError("Region names differ between panel and weather")

    result = panel.merge(
        weather[[*key, *WEATHER_COLUMNS]], on=key, how="left", validate="one_to_one"
    ).sort_values(["region_id", "year_month"]).reset_index(drop=True)
    result["avg_temp_lag1"] = result.groupby("region_id")["avg_temp"].shift(1)
    result["avg_humidity_lag1"] = result.groupby("region_id")["avg_humidity"].shift(1)
    result = result.sort_values(["year_month", "region_id"]).reset_index(drop=True)

    checks = {
        "rows": len(result),
        "regions": result["region_id"].nunique(),
        "months": result["year_month"].nunique(),
        "duplicates": int(result.duplicated(key).sum()),
        "J45_coverage": int(result["patient_count"].notna().sum()),
        "population_coverage": int(result["population_total"].notna().sum()),
        "R03AK_coverage": int(result["R03AK_usage"].notna().sum()),
        "R03DC_coverage": int(result["R03DC_usage"].notna().sum()),
        "avg_temp_coverage": int(result["avg_temp"].notna().sum()),
        "avg_humidity_coverage": int(result["avg_humidity"].notna().sum()),
        "avg_temp_lag1_missing": int(result["avg_temp_lag1"].isna().sum()),
        "avg_humidity_lag1_missing": int(result["avg_humidity_lag1"].isna().sum()),
    }
    expected_fixed = {
        "rows": 1632,
        "regions": 17,
        "months": 96,
        "duplicates": 0,
        "J45_coverage": 1632,
        "population_coverage": 1632,
        "R03AK_coverage": 1632,
        "R03DC_coverage": 1632,
    }
    for field, expected in expected_fixed.items():
        if checks[field] != expected:
            raise RuntimeError(f"Panel v3 validation failed: {checks}")

    missing_weather = result.loc[
        result["avg_temp"].isna() | result["avg_humidity"].isna(),
        ["year_month", "region_id", "region"],
    ]
    regional_means = (
        result.groupby(["region_id", "region"], as_index=False)[
            ["avg_temp", "avg_humidity", "weather_station_count"]
        ]
        .mean()
        .sort_values("region_id")
    )
    summary = {
        "checks": checks,
        "missing_weather_rows": missing_weather.to_dict(orient="records"),
        "eda": {
            "avg_temp": describe(result["avg_temp"]),
            "avg_humidity": describe(result["avg_humidity"]),
            "regional_96_month_means": regional_means.to_dict(orient="records"),
        },
        "correlations": correlations(result),
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
