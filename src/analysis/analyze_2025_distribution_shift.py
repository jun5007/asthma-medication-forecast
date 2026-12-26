from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import ks_2samp

from explainability_utils import FIGURE_DIR, OUTPUT_DIR, ensure_dirs, load_frozen_pipeline, set_korean_font


PERIODS = {
    "Development": "development",
    "Calibration_2024": "calibration",
    "Final_Test_2025": "test",
}


def describe(values: pd.Series) -> dict[str, float | int]:
    clean = pd.to_numeric(values, errors="coerce").dropna()
    return {
        "n": int(len(values)),
        "nonmissing_n": int(len(clean)),
        "missing_n": int(len(values) - len(clean)),
        "mean": float(clean.mean()),
        "median": float(clean.median()),
        "std": float(clean.std(ddof=1)),
        "min": float(clean.min()),
        "max": float(clean.max()),
        "q05": float(clean.quantile(0.05)),
        "q25": float(clean.quantile(0.25)),
        "q50": float(clean.quantile(0.50)),
        "q75": float(clean.quantile(0.75)),
        "q95": float(clean.quantile(0.95)),
    }


def psi(reference: pd.Series, comparison: pd.Series, bins: int = 10) -> float:
    ref = pd.to_numeric(reference, errors="coerce").dropna().to_numpy(dtype=float)
    cmp = pd.to_numeric(comparison, errors="coerce").dropna().to_numpy(dtype=float)
    if len(ref) == 0 or len(cmp) == 0:
        return np.nan
    cut_points = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(cut_points) < 3:
        return 0.0
    cut_points[0] = -np.inf
    cut_points[-1] = np.inf
    ref_counts, _ = np.histogram(ref, bins=cut_points)
    cmp_counts, _ = np.histogram(cmp, bins=cut_points)
    epsilon = 1e-6
    ref_pct = np.clip(ref_counts / ref_counts.sum(), epsilon, None)
    cmp_pct = np.clip(cmp_counts / cmp_counts.sum(), epsilon, None)
    return float(np.sum((cmp_pct - ref_pct) * np.log(cmp_pct / ref_pct)))


def standardized_mean_difference(reference: pd.Series, comparison: pd.Series) -> float:
    ref = pd.to_numeric(reference, errors="coerce").dropna().to_numpy(dtype=float)
    cmp = pd.to_numeric(comparison, errors="coerce").dropna().to_numpy(dtype=float)
    pooled = np.sqrt((np.var(ref, ddof=1) + np.var(cmp, ddof=1)) / 2.0)
    if pooled == 0 or not np.isfinite(pooled):
        return 0.0 if np.isclose(np.mean(ref), np.mean(cmp)) else np.nan
    return float((np.mean(cmp) - np.mean(ref)) / pooled)


def main() -> int:
    ensure_dirs()
    plt.style.use("seaborn-v0_8-whitegrid")
    set_korean_font(plt)
    bundle = load_frozen_pipeline()
    frame = bundle["transformed"]
    numeric_features = [feature for feature in bundle["features"] if feature not in {"month", "region_id"}]

    distribution_rows = []
    for feature in numeric_features:
        for period_label, split_value in PERIODS.items():
            subset = frame.loc[frame["split"].eq(split_value), feature]
            distribution_rows.append({"feature": feature, "period": period_label, **describe(subset)})
    distribution = pd.DataFrame(distribution_rows)
    distribution.to_csv(OUTPUT_DIR / "feature_distribution_summary.csv", index=False, encoding="utf-8-sig")

    shift_rows = []
    development = frame.loc[frame["split"].eq("development")]
    for feature in numeric_features:
        reference = development[feature]
        for period_label, split_value in (("Calibration_2024", "calibration"), ("Final_Test_2025", "test")):
            comparison = frame.loc[frame["split"].eq(split_value), feature]
            ref_clean = pd.to_numeric(reference, errors="coerce").dropna()
            cmp_clean = pd.to_numeric(comparison, errors="coerce").dropna()
            ks = ks_2samp(ref_clean, cmp_clean, alternative="two-sided", method="auto")
            shift_rows.append({
                "feature": feature,
                "comparison_period": period_label,
                "development_mean": float(ref_clean.mean()),
                "comparison_mean": float(cmp_clean.mean()),
                "mean_difference": float(cmp_clean.mean() - ref_clean.mean()),
                "standardized_mean_difference": standardized_mean_difference(reference, comparison),
                "PSI": psi(reference, comparison),
                "KS_statistic": float(ks.statistic),
                "KS_pvalue_descriptive_only": float(ks.pvalue),
                "development_missing_rate": float(reference.isna().mean()),
                "comparison_missing_rate": float(comparison.isna().mean()),
                "notes": "PSI는 monitoring 지표이며 KS p-value는 시공간 의존성 때문에 기술적으로만 제시",
            })
    shift = pd.DataFrame(shift_rows)
    shift.to_csv(OUTPUT_DIR / "feature_shift_2025.csv", index=False, encoding="utf-8-sig")

    target_rows = []
    development_target_mean = float(frame.loc[frame["split"].eq("development"), "target_R03AK_t1"].mean())
    for period_label, split_value in PERIODS.items():
        subset = frame.loc[frame["split"].eq(split_value)].copy()
        target = subset["target_R03AK_t1"]
        stats = describe(target)
        month_means = subset.groupby("month")["target_R03AK_t1"].mean()
        region_means = subset.groupby("region_id")["target_R03AK_t1"].mean()
        target_rows.append({
            "period": period_label,
            **stats,
            "mean_change_vs_development": float(target.mean() - development_target_mean),
            "monthly_mean_std": float(month_means.std(ddof=1)),
            "monthly_mean_min": float(month_means.min()),
            "monthly_mean_max": float(month_means.max()),
            "monthly_mean_range": float(month_means.max() - month_means.min()),
            "region_mean_std": float(region_means.std(ddof=1)),
            "region_mean_min": float(region_means.min()),
            "region_mean_max": float(region_means.max()),
            "region_mean_range": float(region_means.max() - region_means.min()),
        })
    target_shift = pd.DataFrame(target_rows)
    target_shift.to_csv(OUTPUT_DIR / "target_shift_summary.csv", index=False, encoding="utf-8-sig")

    plot = shift.loc[shift["comparison_period"].eq("Final_Test_2025")].nlargest(10, "PSI").sort_values("PSI")
    fig, ax = plt.subplots(figsize=(9, 5.8))
    ax.barh(plot["feature"], plot["PSI"], color="#2563EB")
    ax.set_xlabel("PSI (Development vs 2025)")
    ax.set_title("Top Frozen-Feature Distribution Shifts in 2025")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "feature_shift_top.png", dpi=180)
    plt.close(fig)

    print(shift.loc[shift["comparison_period"].eq("Final_Test_2025")].nlargest(10, "PSI")[[
        "feature", "PSI", "standardized_mean_difference", "KS_statistic"
    ]].to_string(index=False))
    print(target_shift.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
