"""2025년 예측구간 적중률이 낮았던 이유를 보는 사후 실험과 RMSE 개선폭의 신뢰구간.

동결한 모델과 공식 결과(적중률 75.0%)는 바꾸지 않는다. 2025년 결과를 본 뒤에 만든 실험이므로
새로운 자료로 확인하기 전에는 개선된 성능으로 주장할 수 없다.

    python src/analysis/evaluate_rolling_calibration.py
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"
WINDOW = 12  # 보정에 쓰는 최근 개월 수. 원래 보정 구간(2024년 12개월)과 같은 길이
SEED = 42


def conformal_quantile(values: np.ndarray, coverage: float) -> float:
    ordered = np.sort(values)
    return float(ordered[min(math.ceil((len(ordered) + 1) * coverage), len(ordered)) - 1])


def rolling_intervals(residuals: pd.DataFrame, months: list[str], coverage: float, *, recenter: bool) -> pd.DataFrame:
    """각 달의 구간을 그 달보다 앞선 WINDOW개월 잔차로만 정한다. recenter면 최근 평균 오차만큼 중심도 옮긴다."""
    history = sorted(residuals["target_month"].unique())
    rows = []
    for month in months:
        past_months = [m for m in history if m < month][-WINDOW:]
        past = residuals.loc[residuals["target_month"].isin(past_months), "residual"].to_numpy()
        center = float(past.mean()) if recenter else 0.0
        q = conformal_quantile(np.abs(past - center), coverage)
        current = residuals.loc[residuals["target_month"].eq(month), "residual"].to_numpy()
        rows.append({"target_month": month, "q": q, "center": center, "n": len(current),
                     "covered": int((np.abs(current - center) <= q).sum())})
    return pd.DataFrame(rows)


def rmse_difference_interval(errors: pd.DataFrame, model: str, base: str, draws: int = 10_000) -> dict[str, float]:
    """같은 달의 지역 오차는 함께 움직이므로 지역·월이 아니라 월 단위로 다시 뽑는다."""
    squared = (errors[[model, base]] ** 2).groupby(errors["target_month"]).mean().to_numpy()
    picks = np.random.default_rng(SEED).integers(0, len(squared), (draws, len(squared)))
    sampled = np.sqrt(squared[picks].mean(axis=1))
    low, high = np.quantile(sampled[:, 0] - sampled[:, 1], [0.025, 0.975])
    point = np.sqrt(squared.mean(axis=0))
    return {"model": model, "baseline": base, "rmse_difference": float(point[0] - point[1]), "ci95_low": float(low),
            "ci95_high": float(high), "months_better": int((squared[:, 0] < squared[:, 1]).sum()), "months": len(squared)}


def main() -> int:
    read = lambda path: pd.read_csv(ROOT / path, encoding="utf-8-sig", dtype={"region_id": str})  # noqa: E731
    calibration = read("outputs/modeling/calibration_2024_predictions.csv")
    test = read("outputs/final_test/final_test_2025_predictions.csv")
    panel = read("data/processed/national_j45_modeling_base_v2_novel_features.csv").sort_values(["region_id", "year_month"])
    residuals = pd.concat([calibration, test])[["region_id", "target_month", "residual"]]
    months = sorted(test["target_month"].unique())

    rows = []
    for coverage in (0.90, 0.95):
        q = conformal_quantile(calibration["residual"].abs().to_numpy(), coverage)
        fixed = pd.DataFrame({"q": q, "center": 0.0, "n": 1, "covered": test["residual"].abs().le(q).astype(int)})
        for name, table in (
            ("2024년 고정 (공식 결과)", fixed),
            ("직전 12개월로 매달 갱신", rolling_intervals(residuals, months, coverage, recenter=False)),
            ("매달 갱신 + 중심 보정", rolling_intervals(residuals, months, coverage, recenter=True)),
        ):
            rows.append({"nominal_coverage": coverage, "method": name, "empirical_coverage": table["covered"].sum() / table["n"].sum(),
                         "average_interval_width": float(2 * np.average(table["q"], weights=table["n"])), "n": int(table["n"].sum())})
    coverage_table = pd.DataFrame(rows)

    usage = panel.set_index(["region_id", "year_month"])["R03AK_usage_per_1000"]
    grouped = usage.groupby(level="region_id")
    keys = pd.MultiIndex.from_frame(test[["region_id", "target_month"]])
    errors = pd.DataFrame({
        "target_month": test["target_month"], "Ridge": test["residual"],
        "SeasonalNaive": test["actual"].to_numpy() - grouped.shift(12).loc[keys].to_numpy(),
        "Persistence": test["actual"].to_numpy() - grouped.shift(1).loc[keys].to_numpy(),
    })
    difference = pd.DataFrame([rmse_difference_interval(errors, "Ridge", base) for base in ("SeasonalNaive", "Persistence")])

    coverage_table.to_csv(REPORTS / "posthoc_rolling_calibration.csv", index=False, encoding="utf-8-sig", lineterminator="\n")
    difference.to_csv(REPORTS / "rmse_difference_ci.csv", index=False, encoding="utf-8-sig", lineterminator="\n")
    print(coverage_table.to_string(index=False), difference.to_string(index=False), sep="\n\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
