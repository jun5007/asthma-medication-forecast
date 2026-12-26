from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


PROJECT_ROOT = Path(__file__).resolve().parents[2]
POC_V2 = PROJECT_ROOT / "data" / "processed" / "j45_chungnam_poc_v2_population.csv"
WEATHER = PROJECT_ROOT / "data" / "interim" / "chungnam_weather_monthly_2024_2025.csv"
OUTPUT = PROJECT_ROOT / "data" / "processed" / "j45_chungnam_poc_v3_weather.csv"
ANALYSIS_OUTPUT = PROJECT_ROOT / "data" / "interim" / "j45_chungnam_weather_correlations.json"


CORRELATION_PAIRS = {
    "patient_count_vs_avg_temp": ("patient_count", "avg_temp"),
    "j45_per_1000_vs_avg_temp": ("j45_patients_per_1000", "avg_temp"),
    "patient_count_vs_avg_humidity": ("patient_count", "avg_humidity"),
    "R03AK_usage_vs_avg_temp": ("R03AK_usage", "avg_temp"),
    "R03AK_per_1000_vs_avg_temp": ("R03AK_usage_per_1000", "avg_temp"),
    "R03DC_usage_vs_avg_temp": ("R03DC_usage", "avg_temp"),
    "R03DC_per_1000_vs_avg_temp": ("R03DC_usage_per_1000", "avg_temp"),
}


def correlations(frame: pd.DataFrame) -> dict[str, dict[str, float]]:
    results: dict[str, dict[str, float]] = {}
    for label, (left, right) in CORRELATION_PAIRS.items():
        pair = frame[[left, right]].dropna()
        results[label] = {
            "n": int(len(pair)),
            "pearson": float(pair[left].corr(pair[right], method="pearson")),
            "spearman": float(pair[left].corr(pair[right], method="spearman")),
        }
    return results


def main() -> int:
    base = pd.read_csv(POC_V2)
    weather = pd.read_csv(WEATHER)
    keys = ["year_month", "region"]
    if base.duplicated(keys).any() or weather.duplicated(keys).any():
        raise ValueError("Duplicate merge keys detected")
    merged = base.merge(weather, on=keys, how="left", validate="one_to_one", indicator=True)
    if len(merged) != 24:
        raise ValueError(f"Expected 24 PoC rows, found {len(merged)}")
    if not (merged["_merge"] == "both").all():
        raise ValueError("Some PoC months did not match weather data")
    merged = merged.drop(columns="_merge").sort_values("year_month").reset_index(drop=True)
    expected = pd.period_range("2024-01", "2025-12", freq="M").astype(str).tolist()
    if merged["year_month"].tolist() != expected:
        raise ValueError("PoC months are not continuous from 2024-01 through 2025-12")
    for column in ("avg_temp", "avg_humidity", "avg_monthly_rainfall"):
        merged[f"{column}_lag1"] = merged[column].shift(1)
    weather_columns = [
        "avg_temp",
        "avg_min_temp",
        "avg_max_temp",
        "avg_humidity",
        "weather_station_count",
        "rainfall_station_count",
    ]
    if merged[weather_columns].isna().any().any():
        raise ValueError("Merged current-month weather fields contain missing values")
    lag_columns = ["avg_temp_lag1", "avg_humidity_lag1"]
    if merged[lag_columns].isna().sum().to_dict() != {column: 1 for column in lag_columns}:
        raise ValueError("Temperature/humidity lag fields should be missing only in the first month")
    merged.to_csv(OUTPUT, index=False, encoding="utf-8-sig")
    result = correlations(merged)
    ANALYSIS_OUTPUT.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"PoC v3 rows: {len(merged)}")
    print("Merge success: 24/24")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
