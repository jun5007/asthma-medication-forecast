from __future__ import annotations

import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_ROOT = PROJECT_ROOT / "data" / "raw" / "hira_drug" / "regional"
CROSSWALK_PATH = PROJECT_ROOT / "config" / "region_crosswalk.csv"
J45_PATH = PROJECT_ROOT / "data" / "interim" / "j45_chungnam_monthly_2024_2025.csv"
LONG_PATH = PROJECT_ROOT / "data" / "interim" / "j45_chungnam_atc4_monthly_long_2024_2025.csv"
WIDE_PATH = PROJECT_ROOT / "data" / "interim" / "j45_chungnam_atc4_monthly_2024_2025.csv"
CHANGE_PATH = PROJECT_ROOT / "data" / "interim" / "j45_chungnam_poc_v1_monthly_changes.csv"
FINAL_PATH = PROJECT_ROOT / "data" / "processed" / "j45_chungnam_poc_v1.csv"
ATC4_CODES = ("R03AK", "R03DC")
RAW_PATTERN = re.compile(
    r"^(?P<atc>R03AK|R03DC)_(?P<month>20\d{4})_"
    r"(?P<sggu>\d{6})(?:_p(?P<page>\d{3}))?[.]xml$"
)


def expected_months() -> list[str]:
    return pd.period_range("2024-01", "2025-12", freq="M").astype(str).tolist()


def read_crosswalk() -> pd.DataFrame:
    frame = pd.read_csv(CROSSWALK_PATH, dtype=str, encoding="utf-8-sig")
    frame = frame.loc[frame["current_status"].eq("current")].copy()
    if len(frame) != 16 or frame["hira_sggu_code"].duplicated().any():
        raise RuntimeError("Invalid current Chungnam region crosswalk")
    return frame


def parse_raw() -> tuple[pd.DataFrame, pd.DataFrame]:
    crosswalk = read_crosswalk()
    region_codes = set(crosswalk["hira_sggu_code"])
    expected_keys = {
        (atc, month.replace("-", ""), region)
        for atc in ATC4_CODES
        for month in expected_months()
        for region in region_codes
    }
    seen_keys: set[tuple[str, str, str]] = set()
    records: list[dict[str, object]] = []
    response_rows: list[dict[str, object]] = []

    for path in sorted(RAW_ROOT.glob("R03*/R03*.xml")):
        match = RAW_PATTERN.match(path.name)
        if not match:
            continue
        key = (match["atc"], match["month"], match["sggu"])
        if key not in expected_keys:
            continue
        root = ET.fromstring(path.read_bytes())
        code = (root.findtext(".//resultCode") or "").strip()
        message = (root.findtext(".//resultMsg") or "").strip()
        if code != "00":
            raise RuntimeError(f"API error in {path.name}: {code} {message}")
        total = int((root.findtext(".//totalCount") or "0").strip() or 0)
        items = root.findall(".//item")
        if total != len(items):
            raise RuntimeError(
                f"Pagination or row-count mismatch in {path.name}: {total} vs {len(items)}"
            )
        seen_keys.add(key)
        response_rows.append(
            {
                "atc4": key[0],
                "year_month": f"{key[1][:4]}-{key[1][4:]}",
                "hira_sggu_code": key[2],
                "api_row_count": total,
                "successful_empty_response": total == 0,
            }
        )
        within_response: set[tuple[str, str]] = set()
        for item in items:
            atc = (item.findtext("atcStep4Cd") or "").strip()
            month = (item.findtext("diagYm") or "").strip()
            sggu = (item.findtext("sgguCd") or "").strip()
            sido_name = (item.findtext("sidoCdNm") or "").strip()
            sggu_name = (item.findtext("sgguCdNm") or "").strip()
            insurer = (item.findtext("insupTpCd") or "").strip()
            recu = (item.findtext("recuClCd") or "").strip()
            if (atc, month, sggu) != key:
                raise RuntimeError(f"Response key mismatch in {path.name}")
            if sido_name not in {"충남", "충청남도"} or sggu not in region_codes:
                raise RuntimeError(f"Non-Chungnam response in {path.name}")
            expected_name = crosswalk.loc[
                crosswalk["hira_sggu_code"].eq(sggu), "hira_sggu_name"
            ].iloc[0]
            if sggu_name != expected_name:
                raise RuntimeError(
                    f"Region name mismatch for {sggu}: {sggu_name} vs {expected_name}"
                )
            if insurer not in {"4", "5", "7"} or not recu:
                raise RuntimeError(f"Unexpected insurer/recu code in {path.name}")
            partition = (insurer, recu)
            if partition in within_response:
                raise RuntimeError(
                    f"Duplicate insurer/recu partition in {path.name}: {partition}"
                )
            within_response.add(partition)
            records.append(
                {
                    "year_month": f"{month[:4]}-{month[4:]}",
                    "region": "충청남도",
                    "atc4": atc,
                    "hira_sggu_code": sggu,
                    "hira_sggu_name": sggu_name,
                    "insurer_type": insurer,
                    "recu_cl_cd": recu,
                    "usage": pd.to_numeric(item.findtext("totUseQty"), errors="coerce"),
                    "cost": pd.to_numeric(item.findtext("msupUseAmt"), errors="coerce"),
                    "source_file": path.name,
                }
            )

    missing = expected_keys.difference(seen_keys)
    if missing:
        sample = sorted(missing)[:5]
        raise RuntimeError(f"Missing {len(missing)} successful raw responses; sample={sample}")

    detail = pd.DataFrame.from_records(records)
    responses = pd.DataFrame.from_records(response_rows)
    if detail[["usage", "cost"]].isna().any().any():
        raise RuntimeError("API detail contains non-numeric usage or cost")
    return detail, responses


def aggregate(detail: pd.DataFrame, responses: pd.DataFrame) -> pd.DataFrame:
    index = pd.MultiIndex.from_product(
        [expected_months(), ATC4_CODES], names=["year_month", "atc4"]
    ).to_frame(index=False)
    summed = (
        detail.groupby(["year_month", "atc4"], as_index=False)
        .agg(usage=("usage", "sum"), cost=("cost", "sum"), raw_rows=("usage", "size"))
    )
    coverage = (
        responses.groupby(["year_month", "atc4"], as_index=False)
        .agg(
            region_responses=("hira_sggu_code", "nunique"),
            successful_empty_responses=("successful_empty_response", "sum"),
            api_rows=("api_row_count", "sum"),
        )
    )
    result = index.merge(summed, how="left", on=["year_month", "atc4"])
    result = result.merge(coverage, how="left", on=["year_month", "atc4"])
    if not result["region_responses"].eq(16).all():
        raise RuntimeError("Not every month/ATC4 has all 16 successful region responses")

    fully_empty = result["api_rows"].eq(0)
    result.loc[fully_empty, ["usage", "cost", "raw_rows"]] = 0
    result.insert(1, "region", "충청남도")
    return result[
        [
            "year_month",
            "region",
            "atc4",
            "usage",
            "cost",
            "raw_rows",
            "region_responses",
            "successful_empty_responses",
        ]
    ]


def correlations(frame: pd.DataFrame, drug: str) -> tuple[float, float]:
    pearson = frame["patient_count"].corr(frame[f"{drug}_usage"], method="pearson")
    spearman = frame["patient_count"].corr(frame[f"{drug}_usage"], method="spearman")
    return float(pearson), float(spearman)


def main() -> int:
    detail, responses = parse_raw()
    long = aggregate(detail, responses)
    LONG_PATH.parent.mkdir(parents=True, exist_ok=True)
    long.to_csv(LONG_PATH, index=False, encoding="utf-8-sig")

    wide = long.pivot(
        index=["year_month", "region"], columns="atc4", values=["usage", "cost"]
    )
    wide.columns = [f"{atc}_{metric}" for metric, atc in wide.columns]
    wide = wide.reset_index()[
        [
            "year_month",
            "region",
            "R03AK_usage",
            "R03AK_cost",
            "R03DC_usage",
            "R03DC_cost",
        ]
    ].sort_values("year_month")
    wide.to_csv(WIDE_PATH, index=False, encoding="utf-8-sig")

    j45 = pd.read_csv(J45_PATH, encoding="utf-8-sig", dtype={"year_month": str})
    final = j45.merge(
        wide, how="left", on=["year_month", "region"], validate="one_to_one"
    )
    final = final[
        [
            "year_month",
            "region",
            "disease_code",
            "patient_count",
            "R03AK_usage",
            "R03AK_cost",
            "R03DC_usage",
            "R03DC_cost",
        ]
    ]

    expected = expected_months()
    checks = {
        "rows": len(final),
        "months_exact": final["year_month"].tolist() == expected,
        "regions": final["region"].nunique(),
        "duplicate_months": int(final["year_month"].duplicated().sum()),
        "patient_missing": int(final["patient_count"].isna().sum()),
        "r03ak_missing": int(final["R03AK_usage"].isna().sum()),
        "r03dc_missing": int(final["R03DC_usage"].isna().sum()),
        "negative_usage": int(
            (final[["R03AK_usage", "R03DC_usage"]].fillna(0) < 0).sum().sum()
        ),
    }
    expected_checks = {
        "rows": 24,
        "months_exact": True,
        "regions": 1,
        "duplicate_months": 0,
        "patient_missing": 0,
        "r03ak_missing": 0,
        "r03dc_missing": 0,
        "negative_usage": 0,
    }
    if checks != expected_checks:
        raise RuntimeError(f"Final validation failed: {checks}")

    FINAL_PATH.parent.mkdir(parents=True, exist_ok=True)
    final.to_csv(FINAL_PATH, index=False, encoding="utf-8-sig")

    changes = final[["year_month", "region"]].copy()
    for column in ("patient_count", "R03AK_usage", "R03DC_usage"):
        changes[f"{column}_pct_change"] = final[column].pct_change(fill_method=None)
    CHANGE_PATH.parent.mkdir(parents=True, exist_ok=True)
    changes.to_csv(CHANGE_PATH, index=False, encoding="utf-8-sig")

    print("VALIDATION", checks)
    for column in ("patient_count", "R03AK_usage", "R03DC_usage"):
        series = final[column]
        print(
            f"STATS {column}: min={series.min():.6g} max={series.max():.6g} "
            f"mean={series.mean():.6g}"
        )
    for drug in ATC4_CODES:
        pearson, spearman = correlations(final, drug)
        print(f"CORR J45-{drug}: pearson={pearson:.6f} spearman={spearman:.6f}")
    for year in ("2024", "2025"):
        subset = final.loc[final["year_month"].str.startswith(year)]
        x = np.arange(len(subset), dtype=float)
        for column in ("patient_count", "R03AK_usage", "R03DC_usage"):
            slope = float(np.polyfit(x, subset[column].astype(float), 1)[0])
            print(f"TREND {year} {column}: monthly_linear_slope={slope:.6g}")
    print("RAW_ROWS", detail.groupby("atc4").size().to_dict())
    print("EMPTY_RESPONSES", responses.groupby("atc4")["successful_empty_response"].sum().to_dict())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
