from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "final_test"
FIGURE_DIR = OUTPUT_DIR / "figures"
CONFORMAL_PATH = PROJECT_ROOT / "outputs" / "modeling" / "conformal_calibration.json"


def interval_score(actual: np.ndarray, lower: np.ndarray, upper: np.ndarray, alpha: float) -> np.ndarray:
    score = upper - lower
    score = score + (2.0 / alpha) * (lower - actual) * (actual < lower)
    score = score + (2.0 / alpha) * (actual - upper) * (actual > upper)
    return score


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    conformal = json.loads(CONFORMAL_PATH.read_text(encoding="utf-8"))
    q90 = float(conformal["q90"])
    q95 = float(conformal["q95"])
    predictions_path = OUTPUT_DIR / "final_test_2025_predictions.csv"
    frame = pd.read_csv(predictions_path, encoding="utf-8-sig", dtype={"region_id": str})
    if len(frame) != 204 or frame["actual"].isna().any() or frame["prediction"].isna().any():
        raise RuntimeError("Final predictions are incomplete")

    for coverage, q in ((90, q90), (95, q95)):
        frame[f"lower_{coverage}_raw"] = frame["prediction"] - q
        frame[f"upper_{coverage}_raw"] = frame["prediction"] + q
        frame[f"lower_{coverage}_display"] = frame[f"lower_{coverage}_raw"].clip(lower=0)
        frame[f"covered_{coverage}"] = frame["actual"].between(
            frame[f"lower_{coverage}_raw"], frame[f"upper_{coverage}_raw"], inclusive="both"
        )
        frame[f"high_exceedance_{coverage}"] = frame["actual"] > frame[f"upper_{coverage}_raw"]
        frame[f"low_exceedance_{coverage}"] = frame["actual"] < frame[f"lower_{coverage}_raw"]
        frame[f"exceedance_score_{coverage}"] = np.where(
            frame[f"high_exceedance_{coverage}"],
            (frame["actual"] - frame[f"upper_{coverage}_raw"]) / q,
            np.where(
                frame[f"low_exceedance_{coverage}"],
                (frame[f"lower_{coverage}_raw"] - frame["actual"]) / q,
                0.0,
            ),
        )
    frame.to_csv(predictions_path, index=False, encoding="utf-8-sig")

    actual = frame["actual"].to_numpy(dtype=float)
    metric_rows = []
    for nominal, q in ((0.90, q90), (0.95, q95)):
        label = int(nominal * 100)
        lower = frame[f"lower_{label}_raw"].to_numpy(dtype=float)
        upper = frame[f"upper_{label}_raw"].to_numpy(dtype=float)
        covered = frame[f"covered_{label}"].to_numpy(dtype=bool)
        empirical = float(covered.mean())
        scores = interval_score(actual, lower, upper, 1.0 - nominal)
        metric_rows.append({
            "nominal_coverage": nominal,
            "q": q,
            "empirical_coverage": empirical,
            "coverage_error": abs(empirical - nominal),
            "average_interval_width": float(np.mean(upper - lower)),
            "mean_interval_score": float(np.mean(scores)),
            "outside_count": int((~covered).sum()),
            "high_count": int(frame[f"high_exceedance_{label}"].sum()),
            "low_count": int(frame[f"low_exceedance_{label}"].sum()),
            "n": int(len(frame)),
        })
    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(OUTPUT_DIR / "conformal_metrics.csv", index=False, encoding="utf-8-sig")

    regional_rows = []
    for (region_id, region), group in frame.groupby(["region_id", "region"], sort=True):
        regional_rows.append({
            "region_id": region_id,
            "region": region,
            "coverage_90": float(group["covered_90"].mean()),
            "coverage_95": float(group["covered_95"].mean()),
            "outside_90": int((~group["covered_90"]).sum()),
            "outside_95": int((~group["covered_95"]).sum()),
            "n": int(len(group)),
            "interpretation_scope": "기술적 참고값; pooled conformal의 지역별 사후 요약",
        })
    pd.DataFrame(regional_rows).to_csv(
        OUTPUT_DIR / "conformal_regional_coverage.csv", index=False, encoding="utf-8-sig"
    )

    map_ready = frame[[
        "region_id", "region", "feature_month", "target_month", "actual", "prediction", "residual",
        "lower_90_raw", "upper_90_raw", "lower_95_raw", "upper_95_raw",
        "high_exceedance_90", "low_exceedance_90", "high_exceedance_95", "low_exceedance_95",
        "exceedance_score_90", "exceedance_score_95",
    ]].copy()
    map_ready.to_csv(FIGURE_DIR / "conformal_exceedances_map_ready.csv", index=False, encoding="utf-8-sig")
    print(metrics.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
