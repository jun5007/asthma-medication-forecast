from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from explainability_utils import (
    FIGURE_DIR,
    FINAL_TEST_DIR,
    MODELING_DIR,
    OUTPUT_DIR,
    PROJECT_ROOT,
    context_frame,
    ensure_dirs,
    load_frozen_pipeline,
    set_korean_font,
)


DOC_PATH = PROJECT_ROOT / "docs" / "model_explanation_and_2025_diagnostics.md"


def combined_prediction_context() -> pd.DataFrame:
    calibration = pd.read_csv(
        MODELING_DIR / "calibration_2024_predictions.csv", encoding="utf-8-sig", dtype={"region_id": str}
    )
    final = pd.read_csv(
        FINAL_TEST_DIR / "final_test_2025_predictions.csv", encoding="utf-8-sig", dtype={"region_id": str}
    )
    conformal = json.loads((MODELING_DIR / "conformal_calibration.json").read_text(encoding="utf-8"))
    for label, q in ((90, float(conformal["q90"])), (95, float(conformal["q95"]))):
        if f"lower_{label}_raw" not in calibration:
            calibration[f"lower_{label}_raw"] = calibration["prediction"] - q
            calibration[f"upper_{label}_raw"] = calibration["prediction"] + q
    keep = [
        "region_id", "region", "feature_month", "target_month", "actual", "prediction", "residual", "absolute_residual",
        "lower_90_raw", "upper_90_raw", "lower_95_raw", "upper_95_raw",
    ]
    return pd.concat([calibration[keep], final[keep]], ignore_index=True)


def build_case_frame(
    all_predictions: pd.DataFrame,
    transformed: pd.DataFrame,
    contributions: pd.DataFrame,
    region_id: str,
    start: str,
    end: str,
) -> pd.DataFrame:
    context_columns = [
        "region_id", "region", "feature_month", "target_month", "R03AK_current", "R03AK_lag1", "R03AK_lag2",
        "R03AK_lag3", "R03AK_lag12", "R03AK_roll3_mean", "R03AK_roll6_mean", "R03AK_roll12_mean",
        "J45_current", "J45_lag1", "J45_lag2", "J45_lag3", "J45_lag12",
        "R03AK_current_change", "J45_current_change", "RSESI_total", "RSESI_pollution", "RSESI_weather", "AMUG",
        "pm10", "pm25", "o3", "no2", "avg_temp", "avg_humidity", "elderly_ratio",
    ]
    context = transformed.loc[
        transformed["region_id"].eq(region_id) & transformed["target_month"].between(start, end), context_columns
    ].copy()
    predictions = all_predictions.loc[
        all_predictions["region_id"].eq(region_id) & all_predictions["target_month"].between(start, end)
    ].copy()
    merged = context.merge(
        predictions.drop(columns=["region", "feature_month"]),
        on=["region_id", "target_month"], how="left", validate="one_to_one",
    )
    contribution_columns = [
        "region_id", "target_month", "intercept", "contrib_R03AK_history", "contrib_J45",
        "contrib_Month", "contrib_Region", "contrib_Time_trend",
    ]
    merged = merged.merge(
        contributions[contribution_columns], on=["region_id", "target_month"], how="left", validate="one_to_one"
    )
    return merged.sort_values("target_month")


def plot_case(frame: pd.DataFrame, title: str, filename: str, highlight_start: str, highlight_end: str) -> None:
    x = np.arange(len(frame))
    fig, ax = plt.subplots(figsize=(9, 4.9))
    ax.fill_between(x, frame["lower_95_raw"], frame["upper_95_raw"], color="#2563EB", alpha=0.12, label="95% interval")
    ax.fill_between(x, frame["lower_90_raw"], frame["upper_90_raw"], color="#2563EB", alpha=0.22, label="90% interval")
    ax.plot(x, frame["prediction"], color="#2563EB", marker="o", label="Prediction")
    ax.plot(x, frame["actual"], color="#EA580C", marker="o", label="Actual")
    highlighted = frame["target_month"].between(highlight_start, highlight_end)
    if highlighted.any():
        positions = np.where(highlighted)[0]
        ax.axvspan(positions.min() - 0.4, positions.max() + 0.4, color="#F59E0B", alpha=0.12, label="Case period")
    ax.set_xticks(x)
    ax.set_xticklabels(frame["target_month"], rotation=45)
    ax.set_ylabel("R03AK usage per 1,000")
    ax.set_title(title)
    ax.legend(frameon=False, ncol=3)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / filename, dpi=180)
    plt.close(fig)


def fmt(value: float) -> str:
    return f"{float(value):.6f}"


def main() -> int:
    ensure_dirs()
    plt.style.use("seaborn-v0_8-whitegrid")
    set_korean_font(plt)
    bundle = load_frozen_pipeline()
    transformed = context_frame(bundle["transformed"])
    contributions = pd.read_csv(
        OUTPUT_DIR / "final_test_2025_contributions.csv", encoding="utf-8-sig", dtype={"region_id": str}
    )
    all_predictions = combined_prediction_context()

    daejeon = build_case_frame(all_predictions, transformed, contributions, "KR-30", "2024-11", "2025-03")
    sejong = build_case_frame(all_predictions, transformed, contributions, "KR-36", "2025-07", "2025-12")
    gyeongbuk = build_case_frame(all_predictions, transformed, contributions, "KR-47", "2025-09", "2025-12")
    daejeon.to_csv(OUTPUT_DIR / "daejeon_2025_02_case_study.csv", index=False, encoding="utf-8-sig")
    sejong.to_csv(OUTPUT_DIR / "sejong_low_exceedance_case_study.csv", index=False, encoding="utf-8-sig")
    gyeongbuk.to_csv(OUTPUT_DIR / "gyeongbuk_low_exceedance_case_study.csv", index=False, encoding="utf-8-sig")

    plot_case(daejeon, "Daejeon: 2025-02 High Exceedance Context", "daejeon_2025_02_case.png", "2025-02", "2025-02")
    plot_case(sejong, "Sejong: 2025-09 to 2025-11 Low Exceedance Context", "sejong_low_exceedance_case.png", "2025-09", "2025-11")
    plot_case(gyeongbuk, "Gyeongbuk: 2025-10 to 2025-11 Low Exceedance Context", "gyeongbuk_low_exceedance_case.png", "2025-10", "2025-11")

    coefficients = pd.read_csv(OUTPUT_DIR / "ridge_coefficients.csv", encoding="utf-8-sig")
    numeric = coefficients.loc[coefficients["feature_type"].eq("numeric_standardized")].copy()
    numeric_positive = numeric.nlargest(5, "coefficient")[["original_feature", "coefficient"]]
    numeric_negative = numeric.nsmallest(5, "coefficient")[["original_feature", "coefficient"]]
    r03 = numeric.loc[numeric["original_feature_group"].eq("R03AK_history")].sort_values("abs_coefficient", ascending=False)
    j45 = numeric.loc[numeric["original_feature_group"].eq("J45")].sort_values("abs_coefficient", ascending=False)
    month_effects = pd.read_csv(OUTPUT_DIR / "month_effects.csv", encoding="utf-8-sig")
    region_effects = pd.read_csv(OUTPUT_DIR / "region_effects.csv", encoding="utf-8-sig")
    group_contribution = pd.read_csv(OUTPUT_DIR / "contribution_summary_2025.csv", encoding="utf-8-sig")
    feature_shift = pd.read_csv(OUTPUT_DIR / "feature_shift_2025.csv", encoding="utf-8-sig")
    shift_2025 = feature_shift.loc[feature_shift["comparison_period"].eq("Final_Test_2025")].sort_values("PSI", ascending=False)
    target_shift = pd.read_csv(OUTPUT_DIR / "target_shift_summary.csv", encoding="utf-8-sig")
    residual = pd.read_csv(OUTPUT_DIR / "residual_summary_2025.csv", encoding="utf-8-sig").iloc[0]
    monthly = pd.read_csv(OUTPUT_DIR / "error_by_month_2025.csv", encoding="utf-8-sig")
    regional = pd.read_csv(OUTPUT_DIR / "error_by_region_2025.csv", encoding="utf-8-sig")
    inside_outside = pd.read_csv(OUTPUT_DIR / "conformal_inside_outside_comparison.csv", encoding="utf-8-sig")
    relationships = pd.read_csv(OUTPUT_DIR / "error_feature_relationships_2025.csv", encoding="utf-8-sig")
    integrity = pd.read_csv(OUTPUT_DIR / "frozen_model_integrity_audit.csv", encoding="utf-8-sig")
    top20 = pd.read_csv(OUTPUT_DIR / "top20_prediction_errors_2025.csv", encoding="utf-8-sig")

    highest_month = month_effects.loc[month_effects["coefficient"].idxmax()]
    lowest_month = month_effects.loc[month_effects["coefficient"].idxmin()]
    highest_region = region_effects.loc[region_effects["coefficient"].idxmax()]
    lowest_region = region_effects.loc[region_effects["coefficient"].idxmin()]
    largest_error_month = monthly.loc[monthly["RMSE"].idxmax()]
    largest_error_region = regional.loc[regional["RMSE"].idxmax()]
    top_shift_table = shift_2025.head(10)[[
        "feature", "development_mean", "comparison_mean", "PSI", "standardized_mean_difference", "KS_statistic"
    ]]
    outside = inside_outside.loc[inside_outside["interval_group"].eq("outside_90")].iloc[0]
    inside = inside_outside.loc[inside_outside["interval_group"].eq("inside_90")].iloc[0]
    daejeon_case = daejeon.loc[daejeon["target_month"].eq("2025-02")].iloc[0]
    sejong_case = sejong.loc[sejong["target_month"].between("2025-09", "2025-11")]
    gyeongbuk_case = gyeongbuk.loc[gyeongbuk["target_month"].between("2025-10", "2025-11")]
    top20_months = top20["target_month"].value_counts().head(5).to_dict()
    top20_regions = top20["region"].value_counts().head(5).to_dict()
    row_relationships = relationships.loc[relationships["scope"].eq("row_level")].copy()
    row_relationships["abs_spearman"] = row_relationships["spearman_correlation_with_absolute_error"].abs()
    strongest_relation = row_relationships.sort_values("abs_spearman", ascending=False).iloc[0]

    report = f"""# 최종 모델 설명분석과 2025 성능저하 진단

## 1. Frozen model 확인

- Model: Ridge, FS1, alpha=1.0
- 학습: Development target_month 2018-02~2023-12
- 2024: Calibration only
- 2025: 사후 설명과 진단에만 사용
- Frozen 파일 hash 검사: {'PASS' if integrity['status'].eq('PASS').all() else 'FAIL'}
- 재구성 pipeline과 기존 2025 prediction 최대 절대차이: {integrity['reconstructed_prediction_max_abs_difference'].max():.3e}
- 모델 재선택, feature 변경, tuning, q 재조정: 없음

## 2. Ridge coefficient

### Numeric positive Top 5

{numeric_positive.to_markdown(index=False, floatfmt='.6f')}

### Numeric negative Top 5

{numeric_negative.to_markdown(index=False, floatfmt='.6f')}

Numeric coefficient는 Development train-only scaling 이후의 표준화 계수다. One-hot coefficient와 완전히 같은 의미로 크기를 비교하지 않는다.

## 3. R03AK history

{r03[['original_feature', 'coefficient', 'abs_coefficient', 'direction']].to_markdown(index=False, floatfmt='.6f')}

Ridge는 상관된 autoregressive·rolling feature를 함께 사용한다. 부호가 다른 계수는 다른 history feature를 조건부로 둔 회귀계수이며 개별 변수의 절대적 중요도나 인과효과가 아니다.

## 4. J45

{j45[['original_feature', 'coefficient', 'abs_coefficient', 'direction']].to_markdown(index=False, floatfmt='.6f')}

J45는 R03AK history를 조건부로 고려한 뒤 남는 예측적 방향성을 제공했다. 양·음 계수는 인과관계를 뜻하지 않는다.

## 5. Month effect

- 최고: {int(highest_month['month'])}월, coefficient={highest_month['coefficient']:.6f}
- 최저: {int(lowest_month['month'])}월, coefficient={lowest_month['coefficient']:.6f}
- Reference category: 없음. OneHotEncoder drop=None으로 12개월을 모두 포함했다.

월 계수는 단순 월평균 차이가 아니라 다른 FS1 feature를 함께 고려한 Ridge 내부 효과다.

## 6. Region effect

- 최고: {highest_region['region']}, coefficient={highest_region['coefficient']:.6f}
- 최저: {lowest_region['region']}, coefficient={lowest_region['coefficient']:.6f}
- Reference region: 없음. 17개 지역을 모두 one-hot으로 포함했다.

지역계수는 조건부 예측 baseline 차이다. 천식 위험, 의료수준 또는 처방 적정성 순위가 아니다.

## 7. Feature-group contribution

{group_contribution[['feature_group', 'mean_contribution', 'mean_absolute_contribution', 'share_of_group_mean_absolute_contribution', 'share_of_nonintercept_mean_absolute_contribution']].sort_values('mean_absolute_contribution', ascending=False).to_markdown(index=False, floatfmt='.6f')}

평균 absolute contribution은 모델이 예측값을 구성할 때 사용한 수치적 크기다. 인과적 중요도가 아니다.

## 8. Development에서 2025까지의 distribution shift

{top_shift_table.to_markdown(index=False, floatfmt='.6f')}

PSI는 monitoring 지표이고 KS p-value는 시공간 의존성을 고려해 공식적 유의성 판단에 사용하지 않았다. time_index의 이동은 시간 경과에 의해 구조적으로 예상되는 변화다.

## 9. Target shift

{target_shift[['period', 'mean', 'std', 'q05', 'q50', 'q95', 'monthly_mean_range', 'region_mean_range', 'mean_change_vs_development']].to_markdown(index=False, floatfmt='.6f')}

## 10. Residual 분석

- Mean: {residual['mean']:.6f}
- Median: {residual['median']:.6f}
- Std: {residual['std']:.6f}
- Skewness: {residual['skewness']:.6f}
- Positive: {int(residual['positive_count'])}
- Negative: {int(residual['negative_count'])}

평균 residual이 음수이므로 전반적으로 과대예측 경향이 있었으며, 월·지역별 집중 여부를 별도로 확인했다.

## 11. 월별 오차

- 최고 RMSE 월: {largest_error_month['target_month']} ({largest_error_month['RMSE']:.6f})

{monthly.loc[monthly['target_month'].isin(['2025-09', '2025-10', '2025-11'])].to_markdown(index=False, floatfmt='.6f')}

2025-10의 큰 음의 bias는 전체 성능저하와 under-coverage에 기여했지만 하나의 feature가 원인이라고 단정하지 않는다.

## 12. 지역별 오차

- 최고 RMSE 지역: {largest_error_region['region']} ({largest_error_region['RMSE']:.6f})

{regional.loc[regional['region_id'].isin(['KR-30','KR-42','KR-27','KR-36','KR-43'])].to_markdown(index=False, floatfmt='.6f')}

지역별 n=12이므로 강한 일반화는 하지 않는다.

## 13. Conformal under-coverage 진단

- 90% raw interval 내부 n={int(inside['n'])}, 평균 absolute error={inside['mean_absolute_error']:.6f}
- 90% raw interval 외부 n={int(outside['n'])}, 평균 absolute error={outside['mean_absolute_error']:.6f}
- 외부 그룹 mean |R03AK change|={outside['mean_abs_R03AK_current_change']:.6f}
- 내부 그룹 mean |R03AK change|={inside['mean_abs_R03AK_current_change']:.6f}
- 외부 그룹 mean |J45 change|={outside['mean_abs_J45_current_change']:.6f}
- 내부 그룹 mean |J45 change|={inside['mean_abs_J45_current_change']:.6f}
- 외부 집중 지역: {outside['top_regions_json']}
- 외부 집중 월: {outside['top_months_json']}

Residual scale 증가와 일부 지역·월의 오차 집중이 under-coverage와 함께 관찰됐다. q는 재조정하지 않았다.

## 14. 대전 2025-02 사례

### 확인된 사실

- Actual={daejeon_case['actual']:.6f}, prediction={daejeon_case['prediction']:.6f}
- Residual={daejeon_case['residual']:.6f}
- 90% interval=[{daejeon_case['lower_90_raw']:.6f}, {daejeon_case['upper_90_raw']:.6f}]
- R03AK_current={daejeon_case['R03AK_current']:.6f}, J45_current={daejeon_case['J45_current']:.6f}
- RSESI_total={daejeon_case['RSESI_total']:.6f}, AMUG={daejeon_case['AMUG']:.6f}

### 해석 후보

고정 모델의 예상범위를 벗어난 높은 사용패턴이 관찰됐다. history·J45·환경지표는 해당 시점에 함께 관찰된 특성이며 원인으로 해석하지 않는다.

## 15. 세종 지속 low 사례

### 확인된 사실

{sejong_case[['target_month','actual','prediction','residual','R03AK_current','J45_current','RSESI_total','AMUG']].to_markdown(index=False, floatfmt='.6f')}

### 해석 후보

단일 월이 아니라 3개월 연속 낮은 방향의 이탈이 관찰됐다. 지역 baseline, 최근 사용량 변화와 보조지표가 함께 움직였는지 기술적으로 검토할 수 있으나 처방부족을 의미하지 않는다.

## 16. 경북 지속 low 사례

### 확인된 사실

{gyeongbuk_case[['target_month','actual','prediction','residual','R03AK_current','J45_current','RSESI_total','AMUG']].to_markdown(index=False, floatfmt='.6f')}

### 해석 후보

2개월 연속 낮은 방향의 이탈이 관찰됐다. 세종과 마찬가지로 지속적 deviation의 사례이며 원인이나 적정성을 판정하지 않는다.

## 17. RSESI 역할

RSESI는 **유망한 보조 환경 예측지표**로 위치시킨다. Development와 2025 confirmatory에서 같은 개선 방향을 보였지만 최종 Ridge FS1보다 우수한 최종모델을 만들었다고 주장하지 않는다. 이상후보 시점에 함께 관찰된 환경 변동 맥락을 제공한다.

## 18. AMUG 역할

AMUG는 **탐색적 보조 연구지표 및 anomaly context 변수**로 위치시킨다. Development와 2025의 개선 방향이 일관되지 않아 최종 예측 feature의 핵심성과로 해석하지 않는다.

## 19. 연구적 해석

1. Ridge는 R03AK history와 시간·지역·월 baseline의 조합에 크게 의존했다.
2. J45 feature는 R03AK history를 조건부로 고려한 추가 예측 방향을 제공했지만 인과효과는 아니다.
3. 2025 성능저하는 모든 시점에 균등하지 않고 {largest_error_month['target_month']} 및 {largest_error_region['region']} 등에 더 크게 집중됐다.
4. Development 대비 2025의 feature·target 분포 변화가 관찰됐지만 성능저하의 단일 원인으로 확정할 수 없다.
5. 90% 구간 밖 사례의 평균 absolute error는 내부 사례보다 컸고 특정 월·지역에 집중됐다.
6. Row-level absolute error와 가장 큰 탐색적 Spearman 관계를 보인 변수는 {strongest_relation['feature']} ({strongest_relation['spearman_correlation_with_absolute_error']:.3f})였다. 인과관계가 아니다.
7. Top 20 오차 집중 월은 {json.dumps(top20_months, ensure_ascii=False)}, 지역은 {json.dumps(top20_regions, ensure_ascii=False)}였다.

## 20. 한계

- 상관된 history feature 때문에 개별 Ridge coefficient가 불안정하게 분배될 수 있다.
- Full one-hot encoding에는 단일 omitted reference category가 없다.
- 2025는 12개월이며 지역별 표본은 12개다.
- Distribution shift와 error 관계는 사후 탐색이며 인과추론이 아니다.
- Calibration quantile은 2025 under-coverage를 보고 변경하지 않았다.

## 21. 다음 단계

1. 지도 기반 이상패턴 시각화
2. 지역 유형화 및 클러스터링
3. 최종 연구 결과 통합
4. 웹 대시보드

최종 Ridge 모델과 q90/q95는 계속 동결한다.
"""
    DOC_PATH.write_text(report, encoding="utf-8")
    print(f"report={DOC_PATH}")
    print(f"daejeon_rows={len(daejeon)}, sejong_rows={len(sejong)}, gyeongbuk_rows={len(gyeongbuk)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
