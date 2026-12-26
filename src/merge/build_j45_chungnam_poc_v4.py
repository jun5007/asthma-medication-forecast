from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


PROJECT_ROOT = Path(__file__).resolve().parents[2]
POC_V3 = PROJECT_ROOT / "data" / "processed" / "j45_chungnam_poc_v3_weather.csv"
AIR_MONTHLY = PROJECT_ROOT / "data" / "interim" / "chungnam_air_quality_monthly_2024_2025.csv"
OUTPUT = PROJECT_ROOT / "data" / "processed" / "j45_chungnam_poc_v4_air.csv"
CORRELATION_OUTPUT = PROJECT_ROOT / "data" / "interim" / "j45_chungnam_air_correlations.csv"

POLLUTANTS = ["pm10", "pm25", "o3", "no2"]
TARGETS = [
    "j45_patients_per_1000",
    "R03AK_usage_per_1000",
    "R03DC_usage_per_1000",
]


def build_correlations(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for target in TARGETS:
        for pollutant in POLLUTANTS:
            for time_basis, environmental_column in (
                ("current", pollutant),
                ("lag1", f"{pollutant}_lag1"),
            ):
                pair = frame[[target, environmental_column]].dropna()
                rows.append(
                    {
                        "target": target,
                        "time_basis": time_basis,
                        "environment_variable": environmental_column,
                        "n": len(pair),
                        "pearson": pair[target].corr(pair[environmental_column], method="pearson"),
                        "spearman": pair[target].corr(pair[environmental_column], method="spearman"),
                    }
                )
    return pd.DataFrame(rows)


def main() -> int:
    base = pd.read_csv(POC_V3)
    air = pd.read_csv(AIR_MONTHLY)
    keys = ["year_month", "region"]
    if base.duplicated(keys).any() or air.duplicated(keys).any():
        raise ValueError("Duplicate merge keys detected")

    original_columns = base.columns.tolist()
    merged = base.merge(air, on=keys, how="left", validate="one_to_one", indicator=True)
    if len(merged) != 24 or not (merged["_merge"] == "both").all():
        raise ValueError("AirKorea merge did not match all 24 PoC months")
    merged = merged.drop(columns="_merge").sort_values("year_month").reset_index(drop=True)
    expected = pd.period_range("2024-01", "2025-12", freq="M").astype(str).tolist()
    if merged["year_month"].tolist() != expected:
        raise ValueError("PoC v4 months are not continuous")

    for pollutant in POLLUTANTS:
        merged[f"{pollutant}_lag1"] = merged[pollutant].shift(1)
    if merged[POLLUTANTS].isna().any().any():
        raise ValueError("Current-month air-quality values contain missing data")
    lag_columns = [f"{pollutant}_lag1" for pollutant in POLLUTANTS]
    if merged[lag_columns].isna().sum().to_dict() != {
        column: 1 for column in lag_columns
    }:
        raise ValueError("Each lag1 field must be missing only for 2024-01")
    if (merged[POLLUTANTS] < 0).any().any():
        raise ValueError("Negative air-quality concentration detected")

    # Ensure all pre-existing PoC values, including deferred rainfall, are unchanged.
    pd.testing.assert_frame_equal(
        merged[original_columns].reset_index(drop=True),
        base.sort_values("year_month").reset_index(drop=True),
        check_dtype=False,
    )
    merged.to_csv(OUTPUT, index=False, encoding="utf-8-sig")
    correlations = build_correlations(merged)
    correlations.to_csv(CORRELATION_OUTPUT, index=False, encoding="utf-8-sig")

    print(f"PoC v4 rows: {len(merged)}")
    print("Merge success: 24/24")
    print(f"Correlation rows: {len(correlations)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
