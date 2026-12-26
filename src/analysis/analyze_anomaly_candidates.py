from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "src" / "models"
if str(MODELS_DIR) not in sys.path:
    sys.path.insert(0, str(MODELS_DIR))

from modeling_utils import build_fold_frame, load_modeling_data  # noqa: E402


OUTPUT_DIR = PROJECT_ROOT / "outputs" / "final_test"
FIGURE_DIR = OUTPUT_DIR / "figures"
DOCS_DIR = PROJECT_ROOT / "docs"

# Pre-specified before inspecting exceedance results.
LEVEL3_MIN_SAME_DIRECTION_RUN_90 = 2
LEVEL3_MIN_EXCEEDANCE_SCORE_95 = 1.0


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def add_run_lengths(frame: pd.DataFrame) -> pd.DataFrame:
    output = frame.sort_values(["region_id", "target_month"]).copy()
    output["exceedance_direction_90"] = np.select(
        [output["high_exceedance_90"], output["low_exceedance_90"]],
        ["high", "low"],
        default="inside",
    )
    output["same_direction_run_length_90"] = 0
    for _, indices in output.groupby("region_id", sort=False).groups.items():
        positions = list(indices)
        start = 0
        while start < len(positions):
            direction = output.at[positions[start], "exceedance_direction_90"]
            end = start + 1
            while end < len(positions) and output.at[positions[end], "exceedance_direction_90"] == direction:
                end += 1
            if direction != "inside":
                run_length = end - start
                output.loc[positions[start:end], "same_direction_run_length_90"] = run_length
            start = end
    output["consecutive_exceedance_90"] = output["same_direction_run_length_90"] >= LEVEL3_MIN_SAME_DIRECTION_RUN_90
    return output


def assign_levels(frame: pd.DataFrame) -> pd.DataFrame:
    outside90 = ~frame["covered_90"]
    outside95 = ~frame["covered_95"]
    frame["anomaly_level"] = 0
    frame.loc[outside90 & ~outside95, "anomaly_level"] = 1
    frame.loc[outside95, "anomaly_level"] = 2
    strong = outside95 & (
        frame["consecutive_exceedance_90"]
        | (frame["exceedance_score_95"] >= LEVEL3_MIN_EXCEEDANCE_SCORE_95)
    )
    frame.loc[strong, "anomaly_level"] = 3
    frame["anomaly_level_rule"] = np.select(
        [
            frame["anomaly_level"].eq(0),
            frame["anomaly_level"].eq(1),
            frame["anomaly_level"].eq(2),
            frame["anomaly_level"].eq(3),
        ],
        [
            "90% interval 내부",
            "90% interval 밖, 95% interval 내부",
            "95% interval 밖",
            "95% interval 밖이며 같은 방향 90% exceedance 2개월 이상 또는 exceedance_score_95>=1",
        ],
        default="",
    )
    return frame


def add_context(frame: pd.DataFrame) -> pd.DataFrame:
    base = load_modeling_data()
    fold = {"fold": "DevelopmentFrozen", "train_end": "2023-12", "validation_year": 2024}
    transformed, _, _, _ = build_fold_frame(base, fold)
    context_columns = [
        "region_id", "target_month", "J45_current", "R03AK_current", "RSESI_pollution",
        "RSESI_weather", "RSESI_total", "AMUG", "pm10", "pm25", "o3", "no2",
        "avg_temp", "avg_humidity", "elderly_ratio",
    ]
    context = transformed.loc[transformed["split"].eq("test"), context_columns].copy()
    merged = frame.merge(context, on=["region_id", "target_month"], how="left", validate="one_to_one")
    if merged[["J45_current", "R03AK_current", "elderly_ratio"]].isna().any().any():
        raise RuntimeError("Required anomaly context did not merge")
    return merged


def plot_results(predictions: pd.DataFrame) -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    blue = "#2563EB"
    orange = "#EA580C"
    gray = "#64748B"

    comparison = pd.read_csv(OUTPUT_DIR / "final_test_model_comparison.csv", encoding="utf-8-sig").sort_values("RMSE")
    fig, ax = plt.subplots(figsize=(8, 4.8))
    colors = [blue if model == "Ridge FS1 selected" else gray for model in comparison["model"]]
    ax.barh(comparison["model"], comparison["RMSE"], color=colors)
    ax.invert_yaxis()
    ax.set_xlabel("RMSE")
    ax.set_title("2025 Final Test: Model Comparison")
    for i, value in enumerate(comparison["RMSE"]):
        ax.text(value, i, f" {value:.3f}", va="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "final_model_vs_baselines.png", dpi=180)
    plt.close(fig)

    monthly = predictions.groupby("target_month", sort=True)[["actual", "prediction"]].mean().reset_index()
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(monthly["target_month"], monthly["actual"], marker="o", color=blue, label="Actual")
    ax.plot(monthly["target_month"], monthly["prediction"], marker="o", color=orange, label="Prediction")
    ax.set_title("2025 Monthly Mean Across 17 Regions")
    ax.set_ylabel("R03AK usage per 1,000")
    ax.tick_params(axis="x", rotation=45)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "actual_vs_prediction_2025.png", dpi=180)
    plt.close(fig)

    interval_monthly = predictions.groupby("target_month", sort=True)[
        ["actual", "prediction", "lower_90_raw", "upper_90_raw", "lower_95_raw", "upper_95_raw"]
    ].mean().reset_index()
    x = np.arange(len(interval_monthly))
    fig, ax = plt.subplots(figsize=(9, 5.0))
    ax.fill_between(x, interval_monthly["lower_95_raw"], interval_monthly["upper_95_raw"], color=blue, alpha=0.12, label="95% interval")
    ax.fill_between(x, interval_monthly["lower_90_raw"], interval_monthly["upper_90_raw"], color=blue, alpha=0.22, label="90% interval")
    ax.plot(x, interval_monthly["prediction"], color=blue, label="Prediction")
    ax.plot(x, interval_monthly["actual"], color=orange, marker="o", label="Actual")
    ax.set_xticks(x)
    ax.set_xticklabels(interval_monthly["target_month"], rotation=45)
    ax.set_ylabel("R03AK usage per 1,000")
    ax.set_title("2025 Mean Prediction Intervals Across 17 Regions")
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "prediction_interval_2025.png", dpi=180)
    plt.close(fig)

    regional = pd.read_csv(OUTPUT_DIR / "final_test_regional_metrics.csv", encoding="utf-8-sig").sort_values("RMSE")
    fig, ax = plt.subplots(figsize=(8, 6.5))
    ax.barh(regional["region"], regional["RMSE"], color=blue)
    ax.set_xlabel("RMSE")
    ax.set_title("2025 RMSE by Region (n=12 each)")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "regional_rmse_2025.png", dpi=180)
    plt.close(fig)

    month_metrics = pd.read_csv(OUTPUT_DIR / "final_test_monthly_metrics.csv", encoding="utf-8-sig")
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.plot(month_metrics["target_month"], month_metrics["RMSE"], marker="o", color=blue)
    ax.axhline(month_metrics["RMSE"].mean(), color=gray, linestyle="--", linewidth=1, label="Monthly RMSE mean")
    ax.set_ylabel("RMSE")
    ax.set_title("2025 RMSE by Target Month (n=17 each)")
    ax.tick_params(axis="x", rotation=45)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "monthly_rmse_2025.png", dpi=180)
    plt.close(fig)


def novel_position(comparison: str, confirmatory: pd.DataFrame) -> str:
    pair = confirmatory.loc[confirmatory["comparison"].eq(comparison)]
    dev_improvement = float(pair["Development_improvement_pct"].iloc[0])
    test_improvement = float(pair["Test_improvement_pct"].iloc[0])
    direction = str(pair["confirmatory_direction"].iloc[0])
    if dev_improvement >= 1.0 and test_improvement >= 1.0 and "같은 방향" in direction:
        return "핵심 예측변수 후보"
    if test_improvement >= -0.25 or direction == "거의 차이 없음":
        return "보조 연구지표"
    return "추가 예측효용 제한"


def write_reports(predictions: pd.DataFrame, candidates: pd.DataFrame) -> dict[str, object]:
    comparison = pd.read_csv(OUTPUT_DIR / "final_test_model_comparison.csv", encoding="utf-8-sig")
    regional = pd.read_csv(OUTPUT_DIR / "final_test_regional_metrics.csv", encoding="utf-8-sig")
    monthly = pd.read_csv(OUTPUT_DIR / "final_test_monthly_metrics.csv", encoding="utf-8-sig")
    conformal = pd.read_csv(OUTPUT_DIR / "conformal_metrics.csv", encoding="utf-8-sig")
    confirmatory = pd.read_csv(OUTPUT_DIR / "novel_feature_confirmatory_test.csv", encoding="utf-8-sig")
    generalization = pd.read_csv(OUTPUT_DIR / "generalization_summary.csv", encoding="utf-8-sig")
    selected = json.loads((PROJECT_ROOT / "outputs" / "modeling" / "selected_model.json").read_text(encoding="utf-8"))
    feature_sets = json.loads((PROJECT_ROOT / "outputs" / "modeling" / "feature_sets.json").read_text(encoding="utf-8"))

    ridge = comparison.loc[comparison["model"].eq("Ridge FS1 selected")].iloc[0]
    sarima = comparison.loc[comparison["model"].eq("SARIMA fixed")].iloc[0]
    c90 = conformal.loc[np.isclose(conformal["nominal_coverage"], 0.90)].iloc[0]
    c95 = conformal.loc[np.isclose(conformal["nominal_coverage"], 0.95)].iloc[0]
    rsesi = confirmatory.loc[confirmatory["comparison"].eq("RSESI")]
    amug = confirmatory.loc[confirmatory["comparison"].eq("AMUG")]
    rsesi_position = novel_position("RSESI", confirmatory)
    amug_position = novel_position("AMUG", confirmatory)
    largest = candidates.sort_values(["anomaly_level", "exceedance_score_90"], ascending=False).iloc[0] if len(candidates) else None
    high90 = int(predictions["high_exceedance_90"].sum())
    low90 = int(predictions["low_exceedance_90"].sum())
    high95 = int(predictions["high_exceedance_95"].sum())
    low95 = int(predictions["low_exceedance_95"].sum())
    consecutive = int(candidates["consecutive_exceedance_90"].sum()) if len(candidates) else 0

    coverage_good = abs(float(c90["empirical_coverage"]) - 0.90) <= 0.05 and abs(float(c95["empirical_coverage"]) - 0.95) <= 0.05
    research_rating = "보통 이상" if float(ridge["improvement_pct_vs_persistence"]) > 20 and coverage_good else "보통"
    largest_text = "없음" if largest is None else f"{largest['region']} {largest['target_month']} ({largest['exceedance_direction_90']}, score90={largest['exceedance_score_90']:.3f})"

    model_table = comparison[["model", "RMSE", "MAE", "R2", "improvement_pct_vs_persistence"]].copy()
    model_table.columns = ["Model", "RMSE", "MAE", "R²", "Persistence 대비 개선(%)"]
    report = f"""# 2025 Final Out-of-Time Test 결과

## 1. Frozen model

- Model: Ridge
- Feature set: FS1
- Alpha: 1.0
- 학습: Development 2018-02~2023-12 target rows만 사용
- 2024 Calibration은 모델 재학습에 사용하지 않음
- 2025 결과를 이용한 모델·feature·parameter 재선택 없음

## 2. Final test protocol

- 기간: 2025-01~2025-12
- 관측치: 204행, 17개 시도, 12개월
- 중복 및 target 결측: 0
- 예측 구조: 완료된 t월 정보로 t+1월 사용량 예측

## 3. Baseline and SARIMA comparison

{model_table.to_markdown(index=False, floatfmt='.6f')}

고정 SARIMA는 Development에 적합한 뒤 2024~2025를 순차 1-step 예측했다. 매월 관측값은 상태 갱신에만 추가했으며 order와 parameter는 재적합하지 않았다.

## 4. Ridge FS1 performance

- RMSE: {ridge['RMSE']:.6f}
- MAE: {ridge['MAE']:.6f}
- R²: {ridge['R2']:.6f}
- Bias(actual-prediction): {ridge['bias']:.6f}
- Persistence 대비 RMSE 개선: {ridge['improvement_pct_vs_persistence']:.3f}%

## 5. Generalization

{generalization.to_markdown(index=False, floatfmt='.6f')}

기간이 앞으로 이동하면서 나타난 성능 차이는 시간적 분포 변화 가능성을 보여주지만 원인을 단정하지 않는다.

## 6. Conformal coverage

| 구간 | q | empirical coverage | coverage error | 평균 폭 | interval score | 구간 밖 |
|---|---:|---:|---:|---:|---:|---:|
| 90% | {c90['q']:.6f} | {c90['empirical_coverage']:.6f} | {c90['coverage_error']:.6f} | {c90['average_interval_width']:.6f} | {c90['mean_interval_score']:.6f} | {int(c90['outside_count'])} |
| 95% | {c95['q']:.6f} | {c95['empirical_coverage']:.6f} | {c95['coverage_error']:.6f} | {c95['average_interval_width']:.6f} | {c95['mean_interval_score']:.6f} | {int(c95['outside_count'])} |

Coverage는 음수 하한을 자르지 않은 raw interval로 계산했다. 지역별 coverage는 n=12의 기술적 참고값이며 pooled conformal 보장으로 해석하지 않는다.

## 7. Exceedance candidates

- 90% high: {high90}
- 90% low: {low90}
- 95% high: {high95}
- 95% low: {low95}
- 연속적인 같은 방향 90% exceedance 행: {consecutive}
- 가장 큰 후보: {largest_text}

이 결과는 예상범위를 벗어난 높은/낮은 의약품 사용패턴 후보이다. 과다처방, 부적정 처방 또는 위험지역을 뜻하지 않는다.

Level 3은 사전에 고정한 규칙에 따라 95% 구간 밖이면서 같은 방향 90% exceedance가 2개월 이상 연속되거나 exceedance_score_95가 1 이상인 경우다.

## 8. 지역별 및 월별 오차

- 지역별 최고 RMSE: {regional.loc[regional['RMSE'].idxmax(), 'region']} ({regional['RMSE'].max():.6f})
- 지역별 최저 RMSE: {regional.loc[regional['RMSE'].idxmin(), 'region']} ({regional['RMSE'].min():.6f})
- 월별 최고 RMSE: {monthly.loc[monthly['RMSE'].idxmax(), 'target_month']} ({monthly['RMSE'].max():.6f})
- 월별 최저 RMSE: {monthly.loc[monthly['RMSE'].idxmin(), 'target_month']} ({monthly['RMSE'].min():.6f})

지역별 값은 각 12개 관측치에 근거하므로 강하게 일반화하지 않는다.

## 9. RSESI confirmatory result

- Development improvement: {rsesi['Development_improvement_pct'].iloc[0]:.3f}%
- 2025 improvement: {rsesi['Test_improvement_pct'].iloc[0]:.3f}%
- 방향: {rsesi['confirmatory_direction'].iloc[0]}
- 최종 위치: {rsesi_position}

## 10. AMUG confirmatory result

- Development improvement: {amug['Development_improvement_pct'].iloc[0]:.3f}%
- 2025 improvement: {amug['Test_improvement_pct'].iloc[0]:.3f}%
- 방향: {amug['confirmatory_direction'].iloc[0]}
- 최종 위치: {amug_position}

두 confirmatory 비교는 Development에서 선택된 ElasticNet parameter를 feature set별로 고정한 뒤 한 번만 수행했다. 2025 결과로 최종 모델을 변경하지 않았다.

## 11. 연구 차별성 재평가

판정: **{research_rating}**

전국 17개 시도의 시간순 OOT 평가, fold-level 신규지수 재적합, 고정 conformal calibration, 지역·월별 exceedance 기술 분석을 하나의 재현 가능한 절차로 연결했다. 신규지수의 효과는 실제 confirmatory 결과에 따라 제한적으로 해석한다.

## 12. 주요 한계

- 지역별 성능과 coverage는 지역당 12개월뿐이다.
- HIRA 의료이용은 주민 유병률 또는 처방 적정성을 직접 나타내지 않는다.
- Exceedance와 환경·인구·의료이용 변수의 동시 관찰은 인과관계를 의미하지 않는다.
- 2025는 단일 OOT 기간이므로 다른 연도에서도 동일한 결과가 유지된다고 단정하지 않는다.

## 13. 2026 미래검증 계획

2026 전체 데이터 확보 후 현재 모델과 전처리, q90/q95를 수정하지 않고 추가 OOT validation을 먼저 수행한다. 평가 완료 후에만 2018~2026 자료로 production model을 재학습한다.
"""
    (DOCS_DIR / "final_test_2025_results.md").write_text(report, encoding="utf-8")

    hash_paths = {
        "modeling_base": PROJECT_ROOT / "data" / "processed" / "national_j45_modeling_base_v2_novel_features.csv",
        "selected_model": PROJECT_ROOT / "outputs" / "modeling" / "selected_model.json",
        "conformal_calibration": PROJECT_ROOT / "outputs" / "modeling" / "conformal_calibration.json",
        "feature_sets": PROJECT_ROOT / "outputs" / "modeling" / "feature_sets.json",
        "final_predictions": OUTPUT_DIR / "final_test_2025_predictions.csv",
        "run_final_test_script": PROJECT_ROOT / "src" / "models" / "run_final_test_2025.py",
        "evaluate_conformal_script": PROJECT_ROOT / "src" / "models" / "evaluate_conformal_2025.py",
        "anomaly_analysis_script": PROJECT_ROOT / "src" / "analysis" / "analyze_anomaly_candidates.py",
    }
    hashes = {name: sha256(path) for name, path in hash_paths.items()}
    freeze = f"""# 2026 미래검증용 모델 동결 기록

## Frozen model

- Model: Ridge
- Feature set: FS1
- Parameters: alpha=1.0
- Features: {', '.join(feature_sets['FS1'])}
- Development: target_month 2018-02~2023-12
- Calibration: target_month 2024-01~2024-12
- Final Test: target_month 2025-01~2025-12

## Preprocessing

- Development train-only numeric median imputation with missing indicators
- Development train-only standard scaling
- Region/month one-hot encoding with unknown-category handling
- Model and preprocessing pipeline fit on Development only
- 2024 Calibration excluded from model refitting

## Frozen conformal values

- q90: {c90['q']:.15f}
- q95: {c95['q']:.15f}
- Calibration n: 204
- 2025 결과를 이용한 quantile 변경 없음

## 2025 Final Test

- RMSE: {ridge['RMSE']:.15f}
- MAE: {ridge['MAE']:.15f}
- R²: {ridge['R2']:.15f}
- Bias: {ridge['bias']:.15f}
- 90% empirical coverage: {c90['empirical_coverage']:.15f}
- 95% empirical coverage: {c95['empirical_coverage']:.15f}

## SHA256

{chr(10).join(f'- {name}: `{value}`' for name, value in hashes.items())}

## 2026 validation protocol

2026년 전체 데이터 확보 후 기존 모델을 수정하지 않은 상태에서 추가 Out-of-Time Validation을 수행한다.

1. Frozen model로 2026 validation 수행
2. point forecast, conformal coverage, 지역·월별 오차 평가
3. 평가 완료 후 2018~2026 자료로 production model 재학습

2026 데이터를 확인한 뒤 검증 전에 모델, feature, preprocessing 또는 conformal quantile을 변경하지 않는다.
"""
    (DOCS_DIR / "model_freeze_for_future_2026_validation.md").write_text(freeze, encoding="utf-8")

    summary = {
        "ridge_test": ridge.to_dict(),
        "sarima_test": sarima.to_dict(),
        "conformal_90": c90.to_dict(),
        "conformal_95": c95.to_dict(),
        "anomaly_counts": {
            "high_90": high90, "low_90": low90, "high_95": high95, "low_95": low95,
            "consecutive_rows_90": consecutive, "largest_candidate": largest_text,
        },
        "novel_feature_position": {"RSESI": rsesi_position, "AMUG": amug_position},
        "research_distinctiveness": research_rating,
        "hashes": hashes,
    }
    (OUTPUT_DIR / "final_test_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    predictions_path = OUTPUT_DIR / "final_test_2025_predictions.csv"
    predictions = pd.read_csv(predictions_path, encoding="utf-8-sig", dtype={"region_id": str})
    required = {
        "covered_90", "covered_95", "high_exceedance_90", "low_exceedance_90",
        "high_exceedance_95", "low_exceedance_95", "exceedance_score_90", "exceedance_score_95",
    }
    if not required.issubset(predictions.columns):
        raise RuntimeError("Run evaluate_conformal_2025.py before anomaly analysis")
    predictions = add_run_lengths(predictions)
    predictions = assign_levels(predictions)
    with_context = add_context(predictions)
    candidates = with_context.loc[~with_context["covered_90"]].copy()
    candidates = candidates.sort_values(
        ["anomaly_level", "exceedance_score_90", "region_id", "target_month"],
        ascending=[False, False, True, True],
    )
    candidates.to_csv(OUTPUT_DIR / "anomaly_candidates_2025.csv", index=False, encoding="utf-8-sig")
    predictions.to_csv(predictions_path, index=False, encoding="utf-8-sig")
    plot_results(predictions)
    summary = write_reports(predictions, candidates)
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
