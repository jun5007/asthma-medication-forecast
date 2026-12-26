from __future__ import annotations

import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "hira_drug" / "api_j45"
ATC_DIR = PROJECT_ROOT / "data" / "raw" / "hira_atc"
OUTPUT_PATH = (
    PROJECT_ROOT / "data" / "interim" / "j45_drug_usage_2024_2025.csv"
)
UNMAPPED_PATH = (
    PROJECT_ROOT / "data" / "interim" / "j45_unmapped_drugs.csv"
)
RAW_NAME_PATTERN = re.compile(
    r"^j45_(?P<atc4>[A-Z][0-9]{2}[A-Z]{2})_"
    r"(?P<month>[0-9]{6})_p(?P<page>[0-9]{3})[.]xml$"
)
VALID_ATC = re.compile(r"^[A-Z][0-9]{2}(?:[A-Z](?:[A-Z](?:[0-9]{2})?)?)?$")


def read_atc_mapping() -> tuple[pd.DataFrame, Path, str]:
    files = sorted(ATC_DIR.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No ATC mapping CSV found in {ATC_DIR}")
    path = files[0]
    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "cp949", "euc-kr"):
        try:
            frame = pd.read_csv(
                path,
                encoding=encoding,
                dtype=str,
                keep_default_na=False,
            )
            return frame, path, encoding
        except UnicodeDecodeError as exc:
            last_error = exc
    raise RuntimeError(f"Unable to decode {path.name}") from last_error


def derive_atc4(code: str) -> str:
    normalized = str(code).strip().upper()
    if not VALID_ATC.fullmatch(normalized):
        return ""
    # ATC level 4 has five characters. Three- and four-character rows are
    # higher-level codes and cannot be promoted to ATC4 without guessing.
    return normalized[:5] if len(normalized) >= 5 else ""


def parse_raw_files() -> pd.DataFrame:
    records: list[dict[str, object]] = []
    files = sorted(RAW_DIR.glob("j45_*.xml"))
    if not files:
        raise FileNotFoundError(f"No HIRA XML files found in {RAW_DIR}")

    for path in files:
        match = RAW_NAME_PATTERN.match(path.name)
        if not match:
            continue
        root = ET.fromstring(path.read_bytes())
        result_code = (root.findtext(".//resultCode") or "").strip()
        if result_code != "00":
            raise RuntimeError(
                f"Non-success HIRA response in {path.name}: {result_code}"
            )
        for item in root.findall(".//item"):
            disease_raw = (item.findtext("st3SickSym") or "").strip()
            if not disease_raw.endswith("J45"):
                continue
            records.append(
                {
                    "year_month": (item.findtext("diagYm") or "").strip(),
                    "disease_code": "J45",
                    "disease_code_raw": disease_raw,
                    "disease_name": (
                        item.findtext("st3SickSymNm") or ""
                    ).strip(),
                    "atc_code": (
                        item.findtext("atcStep4Cd") or ""
                    ).strip(),
                    "atc_name": (
                        item.findtext("atcStep4CdNm") or ""
                    ).strip(),
                    "insurer_type": (
                        item.findtext("insupTpCd") or ""
                    ).strip(),
                    "usage": pd.to_numeric(
                        item.findtext("totUseQty"), errors="coerce"
                    ),
                    "cost": pd.to_numeric(
                        item.findtext("msupUseAmt"), errors="coerce"
                    ),
                    "source_file": path.name,
                }
            )

    return pd.DataFrame.from_records(records)


def main() -> int:
    mapping, mapping_path, encoding = read_atc_mapping()
    required = {
        "주성분코드",
        "제품코드",
        "제품명",
        "ATC코드",
        "ATC코드 명칭",
    }
    missing_columns = required.difference(mapping.columns)
    if missing_columns:
        raise RuntimeError(
            "Missing mapping columns: " + ", ".join(sorted(missing_columns))
        )

    mapping = mapping.copy()
    mapping["ATC4"] = mapping["ATC코드"].map(derive_atc4)
    valid_mapping = mapping[mapping["ATC4"].ne("")].copy()

    mapping_stats = (
        valid_mapping.groupby("ATC4", as_index=False)
        .agg(
            product_count=("제품코드", "nunique"),
            ingredient_count=("주성분코드", "nunique"),
            mapped_full_atc_count=("ATC코드", "nunique"),
        )
    )

    usage = parse_raw_files()
    if usage.empty:
        raise RuntimeError("No J45 rows were found in the collected responses")

    usage = usage.merge(
        mapping_stats,
        how="left",
        left_on="atc_code",
        right_on="ATC4",
        validate="many_to_one",
    )
    usage["mapping_success"] = usage["ATC4"].notna()
    usage = usage.drop(columns=["ATC4"])

    output_columns = [
        "year_month",
        "disease_code",
        "disease_code_raw",
        "disease_name",
        "atc_code",
        "atc_name",
        "insurer_type",
        "usage",
        "cost",
        "product_count",
        "ingredient_count",
        "mapped_full_atc_count",
        "mapping_success",
        "source_file",
    ]
    usage = usage[output_columns].sort_values(
        ["year_month", "atc_code", "insurer_type"]
    )

    unmapped = usage.loc[
        ~usage["mapping_success"],
        [
            "year_month",
            "disease_code_raw",
            "atc_code",
            "atc_name",
            "source_file",
        ],
    ].drop_duplicates()

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    usage.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")
    unmapped.to_csv(UNMAPPED_PATH, index=False, encoding="utf-8-sig")

    print(f"ATC mapping file: {mapping_path.name}")
    print(f"ATC mapping encoding: {encoding}")
    print(f"ATC mapping rows: {len(mapping)}")
    print(f"Exact duplicate mapping rows: {int(mapping.duplicated().sum())}")
    print(
        "Missing ATC codes: "
        f"{int(mapping['ATC코드'].astype(str).str.strip().eq('').sum())}"
    )
    print(f"J45 rows: {len(usage)}")
    print(f"Observed months: {usage['year_month'].nunique()}")
    print(f"ATC4 targets: {usage['atc_code'].nunique()}")
    print(f"Mapped ATC4 targets: {usage.loc[usage['mapping_success'], 'atc_code'].nunique()}")
    print(f"Unmapped ATC4 targets: {usage.loc[~usage['mapping_success'], 'atc_code'].nunique()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())