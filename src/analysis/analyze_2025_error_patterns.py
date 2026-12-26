from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import skew

from explainability_utils import (
    FIGURE_DIR,
    FINAL_TEST_DIR,
    OUTPUT_DIR,
    context_frame,
    ensure_dirs,
    load_frozen_pipeline,
    set_korean_font,
)


CONTEXT_COLUMNS = [
    "region_id", "region", "feature_month", "target_month",
    "R03AK_current", "R03AK_lag1", "R03AK_lag2", "R03AK_lag3", "R03AK_lag12",
    "R03AK_roll3_mean", "R03AK_roll6_mean", "R03AK_roll12_mean", "R03AK_current_change",
    "J45_current", "J45_lag1", "J45_lag2", "J45_lag3", "J45_lag12", "J45_current_change",
    "R03AK_seasonal_deviation_z", "J45_seasonal_deviation_z",
    "RSESI_total", "RSESI_pollution", "RSESI_weather", "AMUG",
    "pm10", "pm25", "o3", "no2", "avg_temp", "avg_humidity", "elderly_ratio",
]


def residual_summary(frame: pd.DataFrame) -> pd.DataFrame:
    residual = frame["residual"].astype(float)
    return pd.DataFrame([{
        "n": len(frame),
        "mean": residual.mean(),
        "median": residual.median(),
        "std": residual.std(ddof=1),
        "min": residual.min(),
        "q05": residual.quantile(0.05),
        "q25": residual.quantile(0.25),
        "q50": residual.quantile(0.50),
        "q75": residual.quantile(0.75),
        "q95": residual.quantile(0.95),
        "max": residual.max(),
        "skewness": float(skew(residual, bias=False)),
        "positive_count": int((residual > 0).sum()),
        "negative_count": int((residual < 0).sum()),
        "zero_count": int((residual == 0).sum()),
        "mean_absolute_error": frame["absolute_residual"].mean(),
    }])


def relationship_rows(frame: pd.DataFrame) -> pd.DataFrame:
    variables = [
        "R03AK_current_change", "J45_current_change", "R03AK_seasonal_deviation_z",
        "J45_seasonal_deviation_z", "RSESI_total", "AMUG",
    ]
    rows = []
    scopes = {
        "row_level": frame,
        "monthly_aggregate": frame.groupby("target_month", as_index=False)[["absolute_residual", *variables]].mean(numeric_only=True),
        "regional_aggregate": frame.groupby("region_id", as_index=False)[["absolute_residual", *variables]].mean(numeric_only=True),
    }
    for scope, data in scopes.items():
        for variable in variables:
            pair = data[["absolute_residual", variable]].dropna()
            rows.append({
                "scope": scope,
                "feature": variable,
                "n": len(pair),
                "pearson_correlation_with_absolute_error": pair["absolute_residual"].corr(pair[variable], method="pearson"),
                "spearman_correlation_with_absolute_error": pair["absolute_residual"].corr(pair[variable], method="spearman"),
                "interpretation_scope": "탐색적 동시 관찰 관계; 인과관계가 아님",
            })
    return pd.DataFrame(rows)


def main() -> int:
    ensure_dirs()
    plt.style.use("seaborn-v0_8-whitegrid")
    set_korean_font(plt)
    bundle = load_frozen_pipeline()
    transformed = context_frame(bundle["transformed"])
    context = transformed.loc[bundle["test_mask"], CONTEXT_COLUMNS].copy()
    predictions = pd.read_csv(
        FINAL_TEST_DIR / "final_test_2025_predictions.csv", encoding="utf-8-sig", dtype={"region_id": str}
    )
    frame = predictions.merge(
        context.drop(columns=["region", "feature_month"]),
        on=["region_id", "target_month"], how="left", validate="one_to_one",
    )
    if len(frame) != 204:
        raise RuntimeError("Expected 204 joined final-test rows")

    residual = residual_summary(frame)
    residual.to_csv(OUTPUT_DIR / "residual_summary_2025.csv", index=False, encoding="utf-8-sig")

    month_rows = []
    for month, group in frame.groupby("target_month", sort=True):
        error = group["actual"] - group["prediction"]
        month_rows.append({
            "target_month": month,
            "n": len(group),
            "RMSE": float(np.sqrt(np.mean(error**2))),
            "MAE": float(np.mean(np.abs(error))),
            "bias": float(error.mean()),
            "actual_mean": float(group["actual"].mean()),
            "prediction_mean": float(group["prediction"].mean()),
            "target_std": float(group["actual"].std(ddof=1)),
            "outside_90": int((~group["covered_90"]).sum()),
            "outside_95": int((~group["covered_95"]).sum()),
        })
    monthly = pd.DataFrame(month_rows)
    monthly.to_csv(OUTPUT_DIR / "error_by_month_2025.csv", index=False, encoding="utf-8-sig")

    region_rows = []
    for (region_id, region), group in frame.groupby(["region_id", "region"], sort=True):
        error = group["actual"] - group["prediction"]
        region_rows.append({
            "region_id": region_id,
            "region": region,
            "n": len(group),
            "actual_mean": float(group["actual"].mean()),
            "prediction_mean": float(group["prediction"].mean()),
            "RMSE": float(np.sqrt(np.mean(error**2))),
            "MAE": float(np.mean(np.abs(error))),
            "bias": float(error.mean()),
            "R03AK_current_std": float(group["R03AK_current"].std(ddof=1)),
            "J45_current_std": float(group["J45_current"].std(ddof=1)),
            "outside_90": int((~group["covered_90"]).sum()),
            "outside_95": int((~group["covered_95"]).sum()),
        })
    regional = pd.DataFrame(region_rows)
    regional.to_csv(OUTPUT_DIR / "error_by_region_2025.csv", index=False, encoding="utf-8-sig")

    relationships = relationship_rows(frame)
    relationships.to_csv(OUTPUT_DIR / "error_feature_relationships_2025.csv", index=False, encoding="utf-8-sig")

    top_columns = [
        "region_id", "region", "feature_month", "target_month", "actual", "prediction", "residual", "absolute_residual",
        "R03AK_current", "J45_current", "RSESI_total", "RSESI_pollution", "AMUG",
        "pm10", "pm25", "o3", "no2", "avg_temp", "avg_humidity",
    ]
    top20 = frame.nlargest(20, "absolute_residual")[top_columns].copy()
    top20.to_csv(OUTPUT_DIR / "top20_prediction_errors_2025.csv", index=False, encoding="utf-8-sig")

    contributions = pd.read_csv(
        OUTPUT_DIR / "final_test_2025_contributions.csv", encoding="utf-8-sig", dtype={"region_id": str}
    )
    contribution_columns = [
        "region_id", "target_month", "intercept", "contrib_R03AK_history", "contrib_J45",
        "contrib_Month", "contrib_Region", "contrib_Time_trend", "reconstruction_error",
    ]
    anomalies = pd.read_csv(
        FINAL_TEST_DIR / "anomaly_candidates_2025.csv", encoding="utf-8-sig", dtype={"region_id": str}
    )
    anomaly_context = anomalies.merge(
        contributions[contribution_columns], on=["region_id", "target_month"], how="left", validate="one_to_one"
    )
    context_extra = context.drop(columns=["region", "feature_month"])
    existing = set(anomaly_context.columns)
    context_extra = context_extra[[column for column in context_extra.columns if column in {"region_id", "target_month"} or column not in existing]]
    anomaly_context = anomaly_context.merge(
        context_extra, on=["region_id", "target_month"], how="left", validate="one_to_one"
    )
    anomaly_context.to_csv(OUTPUT_DIR / "anomaly_context_2025.csv", index=False, encoding="utf-8-sig")

    group_rows = []
    for label, group in frame.assign(interval_group=np.where(frame["covered_90"], "inside_90", "outside_90")).groupby("interval_group"):
        top_regions = group["region"].value_counts().head(5).to_dict()
        top_months = group["target_month"].value_counts().head(5).to_dict()
        group_rows.append({
            "interval_group": label,
            "n": len(group),
            "mean_absolute_error": float(group["absolute_residual"].mean()),
            "mean_R03AK_current_change": float(group["R03AK_current_change"].mean()),
            "mean_abs_R03AK_current_change": float(group["R03AK_current_change"].abs().mean()),
            "mean_J45_current_change": float(group["J45_current_change"].mean()),
            "mean_abs_J45_current_change": float(group["J45_current_change"].abs().mean()),
            "mean_RSESI_total": float(group["RSESI_total"].mean()),
            "mean_AMUG": float(group["AMUG"].mean()),
            "top_regions_json": json.dumps(top_regions, ensure_ascii=False),
            "top_months_json": json.dumps(top_months, ensure_ascii=False),
            "interpretation_scope": "90% raw interval 안/밖의 기술적 비교; 인과관계가 아님",
        })
    pd.DataFrame(group_rows).to_csv(
        OUTPUT_DIR / "conformal_inside_outside_comparison.csv", index=False, encoding="utf-8-sig"
    )

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.hist(frame["residual"], bins=20, color="#2563EB", alpha=0.85)
    ax.axvline(0, color="#334155", linewidth=1)
    ax.axvline(frame["residual"].mean(), color="#EA580C", linestyle="--", label=f"Mean {frame['residual'].mean():.3f}")
    ax.set_xlabel("Residual (actual - prediction)")
    ax.set_ylabel("Count")
    ax.set_title("2025 Frozen Ridge Residual Distribution")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "residual_distribution_2025.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.bar(monthly["target_month"], monthly["bias"], color=np.where(monthly["bias"] >= 0, "#2563EB", "#EA580C"))
    ax.axhline(0, color="#334155", linewidth=1)
    ax.set_ylabel("Bias (actual - prediction)")
    ax.set_title("2025 Residual Bias by Month")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "residual_by_month_2025.png", dpi=180)
    plt.close(fig)

    plot_region = regional.sort_values("bias")
    fig, ax = plt.subplots(figsize=(9, 6.5))
    ax.barh(plot_region["region"], plot_region["bias"], color=np.where(plot_region["bias"] >= 0, "#2563EB", "#EA580C"))
    ax.axvline(0, color="#334155", linewidth=1)
    ax.set_xlabel("Bias (actual - prediction)")
    ax.set_title("2025 Residual Bias by Region (n=12 each)")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "residual_by_region_2025.png", dpi=180)
    plt.close(fig)

    print(residual.to_string(index=False))
    print(monthly.loc[monthly["target_month"].isin(["2025-09", "2025-10", "2025-11"])].to_string(index=False))
    print(regional.loc[regional["region_id"].isin(["KR-30", "KR-42", "KR-27", "KR-36", "KR-43"])].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
