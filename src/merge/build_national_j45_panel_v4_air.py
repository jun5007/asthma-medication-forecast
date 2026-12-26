from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PANEL_V3_PATH = PROJECT_ROOT / "data" / "processed" / "national_j45_panel_v3_weather.csv"
AIR_PATH = PROJECT_ROOT / "data" / "interim" / "air_quality_sido_monthly_2018_2025.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "national_j45_panel_v4_air.csv"
EDA_PATH = PROJECT_ROOT / "data" / "interim" / "national_j45_air_correlation_eda.csv"

POLLUTANTS = ["pm10", "pm25", "o3", "no2"]
TARGETS = [
    "j45_patients_per_1000",
    "R03AK_usage_per_1000",
    "R03DC_usage_per_1000",
]


def build_eda(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for target in TARGETS:
        for pollutant in POLLUTANTS:
            for timing, exposure in (
                ("current", pollutant),
                ("lag1", f"{pollutant}_lag1"),
            ):
                pair = frame[[target, exposure]].dropna()
                rows.append(
                    {
                        "target": target,
                        "pollutant": pollutant,
                        "timing": timing,
                        "n": int(len(pair)),
                        "pearson": float(pair[target].corr(pair[exposure], method="pearson")),
                        "spearman": float(pair[target].corr(pair[exposure], method="spearman")),
                        "interpretation_scope": "pooled descriptive correlation; not causal",
                    }
                )
    return pd.DataFrame(rows)


def main() -> int:
    key = ["year_month", "region_id"]
    panel = pd.read_csv(
        PANEL_V3_PATH,
        encoding="utf-8-sig",
        dtype={"year_month": str, "region_id": str},
    )
    air = pd.read_csv(
        AIR_PATH,
        encoding="utf-8-sig",
        dtype={"year_month": str, "region_id": str},
    )
    if len(panel) != 1632 or len(air) != 1632:
        raise RuntimeError("Panel v3 and air data must each contain 1,632 rows")
    if panel.duplicated(key).any() or air.duplicated(key).any():
        raise RuntimeError("Duplicate merge key found")
    panel_keys = panel[key].sort_values(key).reset_index(drop=True)
    air_keys = air[key].sort_values(key).reset_index(drop=True)
    if not panel_keys.equals(air_keys):
        raise RuntimeError("Panel v3 and air keys do not match")
    region_check = panel[[*key, "region"]].merge(
        air[[*key, "region"]], on=key, validate="one_to_one", suffixes=("_panel", "_air")
    )
    if not region_check["region_panel"].eq(region_check["region_air"]).all():
        raise RuntimeError("Panel v3 and air region names differ")

    air_columns = [column for column in air.columns if column not in {*key, "region"}]
    air_for_merge = air[[*key, *air_columns]].rename(
        columns={
            "network_scope": "air_network_scope",
            "coverage_rule": "air_coverage_rule",
            "source": "air_source",
        }
    )
    result = panel.merge(air_for_merge, on=key, how="left", validate="one_to_one")
    result = result.sort_values(["region_id", "year_month"]).reset_index(drop=True)
    for pollutant in POLLUTANTS:
        result[f"{pollutant}_lag1"] = result.groupby("region_id")[pollutant].shift(1)
    result = result.sort_values(["year_month", "region_id"]).reset_index(drop=True)

    checks: dict[str, object] = {
        "rows": int(len(result)),
        "regions": int(result["region_id"].nunique()),
        "months": int(result["year_month"].nunique()),
        "duplicates": int(result.duplicated(key).sum()),
        "J45_coverage": int(result["patient_count"].notna().sum()),
        "population_coverage": int(result["population_total"].notna().sum()),
        "R03AK_coverage": int(result["R03AK_usage"].notna().sum()),
        "R03DC_coverage": int(result["R03DC_usage"].notna().sum()),
        "avg_temp_coverage": int(result["avg_temp"].notna().sum()),
        "avg_humidity_coverage": int(result["avg_humidity"].notna().sum()),
    }
    for pollutant in POLLUTANTS:
        checks[f"{pollutant}_coverage"] = int(result[pollutant].notna().sum())
        first_month_missing = result["year_month"].eq("2018-01") & result[
            f"{pollutant}_lag1"
        ].isna()
        source_missing_effect = (
            ~result["year_month"].eq("2018-01")
            & result[f"{pollutant}_lag1"].isna()
        )
        checks[f"{pollutant}_lag1_first_month_missing"] = int(first_month_missing.sum())
        checks[f"{pollutant}_lag1_source_missing_effect"] = int(source_missing_effect.sum())

    expected = {
        "rows": 1632,
        "regions": 17,
        "months": 96,
        "duplicates": 0,
        "J45_coverage": 1632,
        "population_coverage": 1632,
        "R03AK_coverage": 1632,
        "R03DC_coverage": 1632,
    }
    for field, value in expected.items():
        if checks[field] != value:
            raise RuntimeError(f"Panel v4 validation failed: {field}={checks[field]}")
    for pollutant in POLLUTANTS:
        if checks[f"{pollutant}_coverage"] != 1632:
            raise RuntimeError(f"Unexpected {pollutant} coverage loss")
        if checks[f"{pollutant}_lag1_first_month_missing"] != 17:
            raise RuntimeError(f"Unexpected {pollutant} first-month lag missing count")
        if checks[f"{pollutant}_lag1_source_missing_effect"] != 0:
            raise RuntimeError(f"Unexpected {pollutant} source-related lag missing count")

    eda = build_eda(result)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    EDA_PATH.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")
    eda.to_csv(EDA_PATH, index=False, encoding="utf-8-sig")
    print(
        json.dumps(
            {
                "checks": checks,
                "eda_rows": int(len(eda)),
                "output": str(OUTPUT_PATH),
                "eda_output": str(EDA_PATH),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
