from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from explainability_utils import (
    FIGURE_DIR,
    FINAL_TEST_DIR,
    OUTPUT_DIR,
    ensure_dirs,
    load_frozen_pipeline,
    original_feature_and_group,
    set_korean_font,
)


GROUP_ORDER = ["Intercept", "R03AK_history", "J45", "Month", "Region", "Time_trend"]


def main() -> int:
    ensure_dirs()
    plt.style.use("seaborn-v0_8-whitegrid")
    font = set_korean_font(plt)
    bundle = load_frozen_pipeline()
    integrity = bundle["integrity"].copy()
    integrity["reconstructed_prediction_max_abs_difference"] = bundle["prediction_max_abs_difference"]
    integrity.to_csv(OUTPUT_DIR / "frozen_model_integrity_audit.csv", index=False, encoding="utf-8-sig")

    pipeline = bundle["pipeline"]
    preprocessor = pipeline.named_steps["preprocessor"]
    estimator = pipeline.named_steps["model"]
    transformed_names = list(preprocessor.get_feature_names_out())
    coefficients = np.asarray(estimator.coef_, dtype=float)
    if len(transformed_names) != len(coefficients):
        raise RuntimeError("Transformed feature names and Ridge coefficients do not align")

    coefficient_rows = []
    for name, coefficient in zip(transformed_names, coefficients, strict=True):
        original, group, feature_type, notes = original_feature_and_group(name)
        coefficient_rows.append({
            "transformed_feature": name,
            "original_feature_group": group,
            "original_feature": original,
            "coefficient": coefficient,
            "abs_coefficient": abs(coefficient),
            "direction": "positive" if coefficient > 0 else "negative" if coefficient < 0 else "zero",
            "feature_type": feature_type,
            "notes": notes,
        })
    coefficient_frame = pd.DataFrame(coefficient_rows).sort_values("abs_coefficient", ascending=False)
    coefficient_frame.to_csv(OUTPUT_DIR / "ridge_coefficients.csv", index=False, encoding="utf-8-sig")

    month_effects = coefficient_frame.loc[coefficient_frame["original_feature_group"].eq("Month")].copy()
    month_effects["month"] = month_effects["transformed_feature"].str.extract(r"month_([0-9.]+)$")[0].astype(float).astype(int)
    month_effects["reference_category"] = "없음: full one-hot encoding(drop=None)"
    month_effects["interpretation"] = "다른 FS1 feature를 조건부로 고려한 Ridge 내부 월별 상대효과"
    month_effects = month_effects[["month", "coefficient", "direction", "reference_category", "interpretation"]].sort_values("month")
    if len(month_effects) != 12:
        raise RuntimeError(f"Expected 12 month effects, found {len(month_effects)}")
    month_effects.to_csv(OUTPUT_DIR / "month_effects.csv", index=False, encoding="utf-8-sig")

    region_effects = coefficient_frame.loc[coefficient_frame["original_feature_group"].eq("Region")].copy()
    region_effects["region_id"] = region_effects["transformed_feature"].str.extract(r"region_id_(.+)$")[0]
    region_lookup = bundle["transformed"][["region_id", "region"]].drop_duplicates()
    region_effects = region_effects.merge(region_lookup, on="region_id", how="left", validate="one_to_one")
    region_effects["reference_category"] = "없음: full one-hot encoding(drop=None)"
    region_effects["interpretation"] = "다른 FS1 feature를 조건부로 고려한 지역별 예측 baseline 차이"
    region_effects = region_effects[["region_id", "region", "coefficient", "direction", "reference_category", "interpretation"]].sort_values("coefficient")
    if len(region_effects) != 17 or region_effects["region"].isna().any():
        raise RuntimeError("Expected 17 mapped region effects")
    region_effects.to_csv(OUTPUT_DIR / "region_effects.csv", index=False, encoding="utf-8-sig")

    test_mask = bundle["test_mask"]
    test_rows = bundle["transformed"].loc[test_mask].copy()
    x_transformed = preprocessor.transform(test_rows[bundle["features"]])
    if hasattr(x_transformed, "toarray"):
        x_transformed = x_transformed.toarray()
    x_transformed = np.asarray(x_transformed, dtype=float)
    individual_contributions = x_transformed * coefficients.reshape(1, -1)
    group_by_column = [original_feature_and_group(name)[1] for name in transformed_names]
    contribution = pd.DataFrame({
        "region_id": test_rows["region_id"].to_numpy(),
        "region": test_rows["region"].to_numpy(),
        "feature_month": test_rows["feature_month"].to_numpy(),
        "target_month": test_rows["target_month"].to_numpy(),
        "actual": test_rows["target_R03AK_t1"].to_numpy(dtype=float),
        "prediction": bundle["test_prediction"],
        "intercept": float(estimator.intercept_),
    })
    for group in ("R03AK_history", "J45", "Month", "Region", "Time_trend"):
        positions = [index for index, value in enumerate(group_by_column) if value == group]
        contribution[f"contrib_{group}"] = individual_contributions[:, positions].sum(axis=1)
    contribution["contribution_sum"] = contribution["intercept"] + contribution[[
        "contrib_R03AK_history", "contrib_J45", "contrib_Month", "contrib_Region", "contrib_Time_trend"
    ]].sum(axis=1)
    contribution["reconstruction_error"] = contribution["contribution_sum"] - contribution["prediction"]
    contribution["residual"] = contribution["actual"] - contribution["prediction"]
    if contribution["reconstruction_error"].abs().max() > 1e-10:
        raise RuntimeError("Ridge contribution decomposition does not reconstruct predictions")
    contribution.to_csv(OUTPUT_DIR / "final_test_2025_contributions.csv", index=False, encoding="utf-8-sig")

    summary_rows = []
    for group in GROUP_ORDER:
        column = "intercept" if group == "Intercept" else f"contrib_{group}"
        values = contribution[column].to_numpy(dtype=float)
        summary_rows.append({
            "feature_group": group,
            "mean_contribution": float(np.mean(values)),
            "mean_absolute_contribution": float(np.mean(np.abs(values))),
            "std_contribution": float(np.std(values, ddof=1)),
            "min_contribution": float(np.min(values)),
            "max_contribution": float(np.max(values)),
            "interpretation_scope": "예측값 분해의 기술적 크기; 인과적 중요도가 아님",
        })
    contribution_summary = pd.DataFrame(summary_rows)
    denominator = contribution_summary["mean_absolute_contribution"].sum()
    contribution_summary["share_of_group_mean_absolute_contribution"] = contribution_summary["mean_absolute_contribution"] / denominator
    nonintercept = contribution_summary.loc[
        contribution_summary["feature_group"].ne("Intercept"), "mean_absolute_contribution"
    ].sum()
    contribution_summary["share_of_nonintercept_mean_absolute_contribution"] = np.where(
        contribution_summary["feature_group"].eq("Intercept"),
        np.nan,
        contribution_summary["mean_absolute_contribution"] / nonintercept,
    )
    contribution_summary.to_csv(OUTPUT_DIR / "contribution_summary_2025.csv", index=False, encoding="utf-8-sig")

    numeric = coefficient_frame.loc[
        coefficient_frame["feature_type"].eq("numeric_standardized")
        & coefficient_frame["original_feature_group"].isin(["R03AK_history", "J45", "Time_trend"])
    ].sort_values("coefficient")
    colors = np.where(numeric["coefficient"] >= 0, "#2563EB", "#EA580C")
    fig, ax = plt.subplots(figsize=(9, 6.5))
    ax.barh(numeric["original_feature"], numeric["coefficient"], color=colors)
    ax.axvline(0, color="#334155", linewidth=1)
    ax.set_xlabel("Standardized Ridge coefficient")
    ax.set_title("Frozen Ridge FS1 Numeric Coefficients")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "ridge_numeric_coefficients.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.bar(month_effects["month"].astype(str), month_effects["coefficient"], color="#2563EB")
    ax.axhline(0, color="#334155", linewidth=1)
    ax.set_xlabel("Month")
    ax.set_ylabel("One-hot coefficient")
    ax.set_title("Frozen Ridge Month Effects (No Omitted Reference)")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "ridge_month_effects.png", dpi=180)
    plt.close(fig)

    plot_region = region_effects.sort_values("coefficient")
    fig, ax = plt.subplots(figsize=(9, 6.5))
    ax.barh(plot_region["region"], plot_region["coefficient"], color=np.where(plot_region["coefficient"] >= 0, "#2563EB", "#EA580C"))
    ax.axvline(0, color="#334155", linewidth=1)
    ax.set_xlabel("One-hot coefficient")
    ax.set_title("Frozen Ridge Region Effects (No Omitted Reference)")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "ridge_region_effects.png", dpi=180)
    plt.close(fig)

    plot_summary = contribution_summary.loc[
        contribution_summary["feature_group"].ne("Intercept")
    ].sort_values("mean_absolute_contribution")
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.barh(plot_summary["feature_group"], plot_summary["mean_absolute_contribution"], color="#2563EB")
    ax.set_xlabel("Mean absolute contribution")
    ax.set_title("2025 Frozen Ridge Feature-Group Contributions (Intercept Excluded)")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "feature_group_contribution.png", dpi=180)
    plt.close(fig)

    print(f"font={font}")
    print(f"coefficients={len(coefficient_frame)}, months={len(month_effects)}, regions={len(region_effects)}")
    print(f"max_reconstruction_error={contribution['reconstruction_error'].abs().max():.3e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
