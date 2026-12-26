from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PANEL_V4_PATH = PROJECT_ROOT / "data" / "processed" / "national_j45_panel_v4_air.csv"
MEDICAL_PATH = (
    PROJECT_ROOT / "data" / "interim" / "medical_resources_sido_monthly_2018_2025.csv"
)
OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "national_j45_panel_v5_medical_resources.csv"
)

RESOURCE_COLUMNS = [
    "medical_provider_count",
    "tertiary_hospital_count",
    "general_hospital_count",
    "hospital_count",
    "long_term_care_hospital_count",
    "psychiatric_hospital_count",
    "clinic_count",
    "dental_hospital_count",
    "dental_clinic_count",
    "midwifery_count",
    "oriental_hospital_count",
    "oriental_clinic_count",
    "public_health_medical_center_count",
    "public_health_center_count",
    "public_health_subcenter_count",
    "public_health_post_count",
    "public_health_institution_count",
    "pharmacy_count",
]
CORE_RESOURCE_COLUMNS = [
    "medical_provider_count",
    "tertiary_hospital_count",
    "general_hospital_count",
    "hospital_count",
    "clinic_count",
    "pharmacy_count",
]


def main() -> int:
    key = ["year_month", "region_id"]
    panel = pd.read_csv(
        PANEL_V4_PATH,
        encoding="utf-8-sig",
        dtype={"year_month": str, "region_id": str},
    )
    medical = pd.read_csv(
        MEDICAL_PATH,
        encoding="utf-8-sig",
        dtype={"year_month": str, "region_id": str},
    )
    if len(panel) != 1632 or len(medical) != 1632:
        raise RuntimeError("Panel v4 and medical-resource data must each contain 1,632 rows")
    if panel.duplicated(key).any() or medical.duplicated(key).any():
        raise RuntimeError("Duplicate merge key found")
    if not panel[key].sort_values(key).reset_index(drop=True).equals(
        medical[key].sort_values(key).reset_index(drop=True)
    ):
        raise RuntimeError("Panel v4 and medical-resource keys do not match")
    region_check = panel[[*key, "region"]].merge(
        medical[[*key, "region"]],
        on=key,
        how="inner",
        validate="one_to_one",
        suffixes=("_panel", "_medical"),
    )
    if not region_check["region_panel"].eq(region_check["region_medical"]).all():
        raise RuntimeError("Region names differ between panel v4 and medical-resource data")
    if panel["population_total"].isna().any() or panel["population_total"].le(0).any():
        raise RuntimeError("Population denominator is missing, zero, or negative")

    metadata_columns = [
        "quarter_label",
        "source_table_id",
        "source_table_name",
        "source_file",
        "unit",
        "temporal_grain",
        "monthly_assignment_rule",
    ]
    result = panel.merge(
        medical[[*key, *RESOURCE_COLUMNS, *metadata_columns]].rename(
            columns={
                "source_table_id": "medical_resource_source_table_id",
                "source_table_name": "medical_resource_source_table_name",
                "source_file": "medical_resource_source_file",
                "unit": "medical_resource_unit",
                "temporal_grain": "medical_resource_temporal_grain",
                "monthly_assignment_rule": "medical_resource_monthly_assignment_rule",
                "quarter_label": "medical_resource_quarter_label",
            }
        ),
        on=key,
        how="left",
        validate="one_to_one",
    )

    result["medical_providers_per_10000"] = (
        result["medical_provider_count"] / result["population_total"] * 10_000
    )
    result["clinics_per_10000"] = result["clinic_count"] / result["population_total"] * 10_000
    result["pharmacies_per_10000"] = (
        result["pharmacy_count"] / result["population_total"] * 10_000
    )
    result["general_hospitals_per_100000"] = (
        result["general_hospital_count"] / result["population_total"] * 100_000
    )
    result["tertiary_hospitals_per_100000"] = (
        result["tertiary_hospital_count"] / result["population_total"] * 100_000
    )
    result = result.sort_values(["year_month", "region_id"]).reset_index(drop=True)

    checks = {
        "rows": int(len(result)),
        "regions": int(result["region_id"].nunique()),
        "months": int(result["year_month"].nunique()),
        "duplicates": int(result.duplicated(key).sum()),
        "J45_coverage": int(result["patient_count"].notna().sum()),
        "population_coverage": int(result["population_total"].notna().sum()),
        "R03AK_coverage": int(result["R03AK_usage"].notna().sum()),
        "R03DC_coverage": int(result["R03DC_usage"].notna().sum()),
        "PM10_coverage": int(result["pm10"].notna().sum()),
        "PM25_coverage": int(result["pm25"].notna().sum()),
        "O3_coverage": int(result["o3"].notna().sum()),
        "NO2_coverage": int(result["no2"].notna().sum()),
        "avg_temp_coverage": int(result["avg_temp"].notna().sum()),
        "avg_humidity_coverage": int(result["avg_humidity"].notna().sum()),
        "medical_resource_coverage": {
            column: int(result[column].notna().sum()) for column in CORE_RESOURCE_COLUMNS
        },
        "psychiatric_hospital_coverage": int(result["psychiatric_hospital_count"].notna().sum()),
        "derived_resource_rate_coverage": {
            column: int(result[column].notna().sum())
            for column in (
                "medical_providers_per_10000",
                "clinics_per_10000",
                "pharmacies_per_10000",
                "general_hospitals_per_100000",
                "tertiary_hospitals_per_100000",
            )
        },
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
        "PM10_coverage": 1632,
        "PM25_coverage": 1632,
        "O3_coverage": 1632,
        "NO2_coverage": 1632,
        "avg_temp_coverage": 1617,
        "avg_humidity_coverage": 1617,
    }
    for field, expected in expected_fixed.items():
        if checks[field] != expected:
            raise RuntimeError(f"Panel v5 validation failed: {field}={checks[field]}")
    if any(value != 1632 for value in checks["medical_resource_coverage"].values()):
        raise RuntimeError("Core medical-resource coverage is incomplete")
    if any(value != 1632 for value in checks["derived_resource_rate_coverage"].values()):
        raise RuntimeError("Population-adjusted medical-resource coverage is incomplete")
    sejong_weather_missing = result.loc[
        result["region_id"].eq("KR-36")
        & result["year_month"].between("2018-01", "2019-03"),
        ["avg_temp", "avg_humidity"],
    ]
    if len(sejong_weather_missing) != 15 or not sejong_weather_missing.isna().all().all():
        raise RuntimeError("Existing Sejong weather structural missingness was not preserved")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")
    print(json.dumps({"checks": checks, "output": str(OUTPUT_PATH)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
