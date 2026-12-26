from __future__ import annotations

import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import unquote

import pandas as pd
import requests
from dotenv import load_dotenv


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_PATH = (
    PROJECT_ROOT / "data" / "interim" / "j45_drug_usage_2024_2025.csv"
)
SUMMARY_PATH = (
    PROJECT_ROOT / "data" / "interim" / "j45_atc4_summary.csv"
)
CANDIDATE_PATH = (
    PROJECT_ROOT / "data" / "interim" / "j45_atc4_candidates.csv"
)
AREA_URL = (
    "https://apis.data.go.kr/B551182/"
    "msupUserInfoService1.2/getAtcStp4AreaList1.2"
)

CLINICAL_PRIORITY = {
    "R03BA": 3.0,
    "R03AK": 3.0,
    "R03DC": 3.0,
    "R03DX": 2.5,
    "R03DA": 1.5,
    "R03CC": 1.0,
}
SELECTION_REASONS = {
    "R03BA": "흡입 코르티코스테로이드 계열로 천식 조절치료의 핵심이며 지속 관찰됨",
    "R03AK": "흡입 스테로이드 병용군으로 사용금액과 임상 관련성이 높고 제품·성분이 다양함",
    "R03DC": "류코트리엔 수용체 길항제로 사용규모와 제품·성분 다양성이 큼",
    "R03DX": "중증 천식 생물학적 제제를 포함해 사용량은 작아도 임상적 중요성과 비용 규모가 큼",
    "R03DA": "잔틴계 약물로 사용량과 제품·성분 다양성이 크고 24개월 지속성을 확인함",
    "R03CC": "전신 선택적 베타2 작용제로 사용량은 크지만 현대 천식 치료의 대표성은 상대적으로 낮음",
}


def load_key() -> str:
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    raw = os.getenv("DATA_GO_KR_API_KEY", "").strip()
    if not raw:
        raise RuntimeError("DATA_GO_KR_API_KEY is missing")
    return unquote(raw) if "%" in raw else raw


def regional_check(key: str, atc4: str) -> tuple[bool, int]:
    try:
        response = requests.get(
            AREA_URL,
            params={
                "ServiceKey": key,
                "numOfRows": 1,
                "pageNo": 1,
                "diagYm": "202501",
                "atcStep4Cd": atc4,
                "insupTp": "0",
                "cpmdPrscTp": "01",
                "sidoCd": "110000",
                "sgguCd": "110001",
            },
            timeout=45,
        )
        if response.status_code != 200:
            return False, 0
        root = ET.fromstring(response.content)
        code = (root.findtext(".//resultCode") or "").strip()
        total = int((root.findtext(".//totalCount") or "0").strip() or 0)
        return code == "00" and total > 0, total
    except (requests.RequestException, ET.ParseError, ValueError):
        return False, 0


def main() -> int:
    usage = pd.read_csv(
        INPUT_PATH,
        encoding="utf-8-sig",
        dtype={
            "year_month": str,
            "disease_code": str,
            "disease_code_raw": str,
            "atc_code": str,
            "insurer_type": str,
        },
    )
    usage["usage"] = pd.to_numeric(usage["usage"], errors="coerce")
    usage["cost"] = pd.to_numeric(usage["cost"], errors="coerce")

    summary = (
        usage.groupby(["atc_code", "atc_name"], as_index=False)
        .agg(
            total_usage=("usage", "sum"),
            total_cost=("cost", "sum"),
            observed_months=("year_month", "nunique"),
            product_count=("product_count", "max"),
            ingredient_count=("ingredient_count", "max"),
            mapped_full_atc_count=("mapped_full_atc_count", "max"),
        )
        .rename(columns={"atc_code": "atc4", "atc_name": "atc4_name"})
    )
    summary["monthly_avg_usage"] = (
        summary["total_usage"] / summary["observed_months"]
    )
    years = (
        usage.assign(year=usage["year_month"].str[:4])
        .groupby("atc_code")["year"]
        .nunique()
    )
    summary["years_present"] = summary["atc4"].map(years).fillna(0).astype(int)
    summary["clinical_priority"] = (
        summary["atc4"].map(CLINICAL_PRIORITY).fillna(0.0)
    )
    summary["usage_unit_note"] = (
        "HIRA totUseQty; unit not exposed, compare across ATC4 with caution"
    )

    for metric, weight in (
        ("total_cost", 0.35),
        ("observed_months", 0.25),
        ("product_count", 0.15),
        ("ingredient_count", 0.10),
        ("clinical_priority", 0.15),
    ):
        summary[f"{metric}_pct"] = summary[metric].rank(
            pct=True, method="average"
        )
        summary["selection_score"] = summary.get(
            "selection_score", 0.0
        ) + summary[f"{metric}_pct"] * weight

    summary = summary.sort_values(
        ["selection_score", "total_cost"], ascending=False
    ).reset_index(drop=True)
    summary["rank"] = summary.index + 1

    candidates = summary[
        (summary["observed_months"] >= 20)
        & (summary["years_present"] == 2)
    ].head(5).copy()

    key = load_key()
    checks = [
        regional_check(key, atc4) for atc4 in candidates["atc4"]
    ]
    candidates["regional_query_success"] = [ok for ok, _ in checks]
    candidates["regional_total_count"] = [count for _, count in checks]
    candidates["selection_reason"] = candidates["atc4"].map(
        SELECTION_REASONS
    )

    summary_columns = [
        "rank",
        "atc4",
        "atc4_name",
        "total_usage",
        "total_cost",
        "observed_months",
        "monthly_avg_usage",
        "product_count",
        "ingredient_count",
        "mapped_full_atc_count",
        "years_present",
        "selection_score",
        "usage_unit_note",
    ]
    candidate_columns = summary_columns + [
        "regional_query_success",
        "regional_total_count",
        "selection_reason",
    ]

    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    summary[summary_columns].to_csv(
        SUMMARY_PATH, index=False, encoding="utf-8-sig"
    )
    candidates[candidate_columns].to_csv(
        CANDIDATE_PATH, index=False, encoding="utf-8-sig"
    )

    print(f"ATC4 summary rows: {len(summary)}")
    print(f"Candidate rows: {len(candidates)}")
    for row in candidates.itertuples(index=False):
        print(
            f"CANDIDATE={row.rank}|{row.atc4}|{row.atc4_name}|"
            f"MONTHS={row.observed_months}|USAGE={row.total_usage:.0f}|"
            f"COST={row.total_cost:.0f}|PRODUCTS={int(row.product_count)}|"
            f"INGREDIENTS={int(row.ingredient_count)}|"
            f"REGIONAL={bool(row.regional_query_success)}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())