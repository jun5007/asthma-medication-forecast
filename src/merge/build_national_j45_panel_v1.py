from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MASTER_PATH = (
    PROJECT_ROOT / "data" / "interim" / "master_panel_sido_month_2018_2025.csv"
)
J45_PATH = PROJECT_ROOT / "data" / "interim" / "j45_sido_monthly_2018_2025.csv"
POP_PATH = (
    PROJECT_ROOT / "data" / "interim" / "population_sido_monthly_2018_2025.csv"
)
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "national_j45_panel_v1.csv"


def main() -> int:
    master = pd.read_csv(MASTER_PATH, encoding="utf-8-sig", dtype={"year_month": str})
    j45 = pd.read_csv(J45_PATH, encoding="utf-8-sig", dtype={"year_month": str})
    population = pd.read_csv(POP_PATH, encoding="utf-8-sig", dtype={"year_month": str})
    key = ["year_month", "region_id"]
    for label, frame in (("master", master), ("J45", j45), ("population", population)):
        if frame.duplicated(key).any():
            raise RuntimeError(f"Duplicate {label} keys")

    j45_columns = [
        *key,
        "region_original",
        "disease_code",
        "patient_count",
        "visit_days",
        "claim_count",
        "total_cost",
        "insurer_cost",
        "source_file",
    ]
    result = master.merge(
        j45[j45_columns].rename(
            columns={
                "region_original": "region_original_hira",
                "source_file": "j45_source_file",
            }
        ),
        on=key,
        how="left",
        validate="one_to_one",
    )
    population_columns = [
        *key,
        "region_original",
        "population_total",
        "population_65plus",
        "elderly_ratio",
        "source_file",
    ]
    result = result.merge(
        population[population_columns].rename(
            columns={
                "region_original": "region_original_kosis",
                "source_file": "population_source_file",
            }
        ),
        on=key,
        how="left",
        validate="one_to_one",
    )
    result["j45_patients_per_1000"] = (
        result["patient_count"] / result["population_total"] * 1000.0
    ).where(result["population_total"].gt(0))

    checks = {
        "rows": len(result),
        "regions": result["region_id"].nunique(),
        "months": result["year_month"].nunique(),
        "duplicate_keys": int(result.duplicated(key).sum()),
        "j45_coverage": int(result["patient_count"].notna().sum()),
        "population_coverage": int(result["population_total"].notna().sum()),
        "derived_coverage": int(result["j45_patients_per_1000"].notna().sum()),
        "population_missing": int(result["population_total"].isna().sum()),
    }
    expected = {
        "rows": 1632,
        "regions": 17,
        "months": 96,
        "duplicate_keys": 0,
        "j45_coverage": 1632,
        "population_coverage": 1632,
        "derived_coverage": 1632,
        "population_missing": 0,
    }
    for field, value in expected.items():
        if checks[field] != value:
            raise RuntimeError(f"National panel validation failed: {checks}")
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")
    print("National panel validation:", checks)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
