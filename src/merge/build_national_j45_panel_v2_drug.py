from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PANEL_V1_PATH = PROJECT_ROOT / "data" / "processed" / "national_j45_panel_v1.csv"
DRUG_WIDE_PATH = (
    PROJECT_ROOT
    / "data"
    / "interim"
    / "drug_atc4_sido_monthly_2018_2025_wide.csv"
)
OUTPUT_PATH = (
    PROJECT_ROOT / "data" / "processed" / "national_j45_panel_v2_drug.csv"
)


def describe(series: pd.Series) -> dict[str, float]:
    return {
        "mean": float(series.mean()),
        "min": float(series.min()),
        "max": float(series.max()),
    }


def main() -> int:
    panel = pd.read_csv(
        PANEL_V1_PATH,
        encoding="utf-8-sig",
        dtype={"year_month": str, "region_id": str},
    )
    drug = pd.read_csv(
        DRUG_WIDE_PATH,
        encoding="utf-8-sig",
        dtype={"year_month": str, "region_id": str},
    )
    key = ["year_month", "region_id"]
    if panel.duplicated(key).any() or drug.duplicated(key).any():
        raise RuntimeError("Duplicate merge key found")
    if len(panel) != 1632 or len(drug) != 1632:
        raise RuntimeError("Both merge inputs must contain 1,632 rows")
    if not panel[key].sort_values(key).reset_index(drop=True).equals(
        drug[key].sort_values(key).reset_index(drop=True)
    ):
        raise RuntimeError("Panel and drug merge keys do not match")
    if not panel[[*key, "region"]].merge(
        drug[[*key, "region"]], on=key, how="inner", suffixes=("_panel", "_drug")
    ).eval("region_panel == region_drug").all():
        raise RuntimeError("Region names differ between panel and drug data")

    drug_columns = [
        *key,
        "R03AK_usage",
        "R03AK_cost",
        "R03DC_usage",
        "R03DC_cost",
        "R03AK_detail_complete",
        "R03AK_suppressed_cells",
        "R03DC_detail_complete",
        "R03DC_suppressed_cells",
    ]
    result = panel.merge(
        drug[drug_columns], on=key, how="left", validate="one_to_one"
    )
    result["R03AK_usage_per_1000"] = (
        result["R03AK_usage"] / result["population_total"] * 1000.0
    ).where(result["population_total"].gt(0))
    result["R03DC_usage_per_1000"] = (
        result["R03DC_usage"] / result["population_total"] * 1000.0
    ).where(result["population_total"].gt(0))
    result["R03AK_usage_per_patient"] = (
        result["R03AK_usage"] / result["patient_count"]
    ).where(result["patient_count"].gt(0))
    result["R03DC_usage_per_patient"] = (
        result["R03DC_usage"] / result["patient_count"]
    ).where(result["patient_count"].gt(0))

    checks = {
        "rows": len(result),
        "regions": result["region_id"].nunique(),
        "months": result["year_month"].nunique(),
        "duplicates": int(result.duplicated(key).sum()),
        "J45_coverage": int(result["patient_count"].notna().sum()),
        "population_coverage": int(result["population_total"].notna().sum()),
        "R03AK_coverage": int(result["R03AK_usage"].notna().sum()),
        "R03DC_coverage": int(result["R03DC_usage"].notna().sum()),
        "R03AK_per_1000_coverage": int(
            result["R03AK_usage_per_1000"].notna().sum()
        ),
        "R03DC_per_1000_coverage": int(
            result["R03DC_usage_per_1000"].notna().sum()
        ),
        "R03AK_per_patient_coverage": int(
            result["R03AK_usage_per_patient"].notna().sum()
        ),
        "R03DC_per_patient_coverage": int(
            result["R03DC_usage_per_patient"].notna().sum()
        ),
    }
    expected = {
        "rows": 1632,
        "regions": 17,
        "months": 96,
        "duplicates": 0,
        "J45_coverage": 1632,
        "population_coverage": 1632,
        "R03AK_coverage": 1632,
        "R03DC_coverage": 1632,
        "R03AK_per_1000_coverage": 1632,
        "R03DC_per_1000_coverage": 1632,
        "R03AK_per_patient_coverage": 1632,
        "R03DC_per_patient_coverage": 1632,
    }
    if checks != expected:
        raise RuntimeError(f"Panel v2 validation failed: {checks}")

    overall = {
        "patient_count": describe(result["patient_count"]),
        "j45_patients_per_1000": describe(result["j45_patients_per_1000"]),
        "R03AK_usage_per_1000": describe(result["R03AK_usage_per_1000"]),
        "R03DC_usage_per_1000": describe(result["R03DC_usage_per_1000"]),
    }
    regional = (
        result.groupby(["region_id", "region"], as_index=False)[
            [
                "j45_patients_per_1000",
                "R03AK_usage_per_1000",
                "R03DC_usage_per_1000",
            ]
        ]
        .mean()
        .sort_values("region_id")
    )
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")
    print(
        json.dumps(
            {
                "checks": checks,
                "overall": overall,
                "regional_96_month_means": regional.to_dict(orient="records"),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
