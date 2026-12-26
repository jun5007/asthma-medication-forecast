from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from evaluate_ablation import evaluate_ablation
from fit_final_and_calibrate import fit_final_and_calibrate
from modeling_utils import OUTPUT_DIR, PROJECT_ROOT, ensure_output_dirs
from run_baselines import run_baselines
from run_ml_cv import run_ml_cv
from run_sarima import run_sarima


def _markdown_table(frame: pd.DataFrame, columns: list[str], digits: int = 4) -> str:
    view = frame[columns].copy()
    for column in view.select_dtypes(include="number").columns:
        view[column] = view[column].round(digits)
    return view.to_markdown(index=False)


def finalize_combined_results() -> None:
    ml_results_path = OUTPUT_DIR / "ml_model_cv_results.csv"
    ml_summary_path = OUTPUT_DIR / "ml_model_cv_summary.csv"
    if not ml_results_path.exists():
        pd.read_csv(OUTPUT_DIR / "model_cv_results.csv", encoding="utf-8-sig").to_csv(ml_results_path, index=False, encoding="utf-8-sig")
    if not ml_summary_path.exists():
        pd.read_csv(OUTPUT_DIR / "model_cv_summary.csv", encoding="utf-8-sig").to_csv(ml_summary_path, index=False, encoding="utf-8-sig")
    ml_results = pd.read_csv(ml_results_path, encoding="utf-8-sig")
    ml_summary = pd.read_csv(ml_summary_path, encoding="utf-8-sig")

    baseline = pd.read_csv(OUTPUT_DIR / "baseline_cv_results.csv", encoding="utf-8-sig")
    baseline_folds = baseline.loc[baseline["fold"].str.startswith("Fold")].copy()
    baseline_folds["feature_set"] = "Baseline"
    baseline_folds["params_json"] = "{}"

    sarima_results = pd.read_csv(OUTPUT_DIR / "sarima_cv_results.csv", encoding="utf-8-sig")
    sarima_folds = sarima_results.loc[sarima_results["status"].eq("SUCCESS")].copy()
    train_map = {"Fold1": ("2018-01", "2020-12", 612), "Fold2": ("2018-01", "2021-12", 816), "Fold3": ("2018-01", "2022-12", 1020)}
    sarima_folds["train_start"] = sarima_folds["fold"].map(lambda x: train_map[x][0])
    sarima_folds["train_end"] = sarima_folds["fold"].map(lambda x: train_map[x][1])
    sarima_folds["n_train"] = sarima_folds["fold"].map(lambda x: train_map[x][2])
    sarima_folds["feature_set"] = "Univariate"
    sarima_folds["params_json"] = "predefined SARIMA candidate"

    columns = ["model", "feature_set", "fold", "train_start", "train_end", "validation_year", "n_train", "n_validation", "RMSE", "MAE", "R2", "n", "params_json"]
    combined_results = pd.concat([
        baseline_folds.reindex(columns=columns), sarima_folds.reindex(columns=columns), ml_results.reindex(columns=columns)
    ], ignore_index=True)
    combined_results.to_csv(OUTPUT_DIR / "model_cv_results.csv", index=False, encoding="utf-8-sig")

    baseline_summary_rows = []
    for model, group in baseline_folds.groupby("model"):
        baseline_summary_rows.append({"model": model, "feature_set": "Baseline", "mean_RMSE": group["RMSE"].mean(), "std_RMSE": group["RMSE"].std(ddof=0), "mean_MAE": group["MAE"].mean(), "mean_R2": group["R2"].mean(), "pooled_RMSE": baseline.loc[(baseline["model"] == model) & (baseline["fold"] == "pooled"), "RMSE"].iloc[0], "pooled_MAE": baseline.loc[(baseline["model"] == model) & (baseline["fold"] == "pooled"), "MAE"].iloc[0], "params_json": "{}"})
    baseline_summary = pd.DataFrame(baseline_summary_rows)
    sarima_summary = pd.read_csv(OUTPUT_DIR / "sarima_candidate_summary.csv", encoding="utf-8-sig")
    sarima_summary["feature_set"] = "Univariate"
    sarima_summary["params_json"] = sarima_summary.apply(lambda r: json.dumps({"order": json.loads(r["order"]), "seasonal_order": json.loads(r["seasonal_order"])}), axis=1)
    sarima_summary = sarima_summary.reindex(columns=baseline_summary.columns)
    combined_summary = pd.concat([baseline_summary, sarima_summary, ml_summary.reindex(columns=baseline_summary.columns)], ignore_index=True)
    persistence = float(baseline_summary.loc[baseline_summary["model"].eq("Persistence"), "mean_RMSE"].iloc[0])
    seasonal = float(baseline_summary.loc[baseline_summary["model"].eq("SeasonalNaive"), "mean_RMSE"].iloc[0])
    combined_summary["RMSE_improvement_vs_persistence"] = persistence - combined_summary["mean_RMSE"]
    combined_summary["RMSE_improvement_pct_vs_persistence"] = (persistence - combined_summary["mean_RMSE"]) / persistence * 100
    combined_summary["RMSE_improvement_vs_seasonal_naive"] = seasonal - combined_summary["mean_RMSE"]
    combined_summary["RMSE_improvement_pct_vs_seasonal_naive"] = (seasonal - combined_summary["mean_RMSE"]) / seasonal * 100
    combined_summary.sort_values(["mean_RMSE", "std_RMSE"]).to_csv(OUTPUT_DIR / "model_cv_summary.csv", index=False, encoding="utf-8-sig")


def write_report() -> None:
    finalize_combined_results()
    baseline = pd.read_csv(OUTPUT_DIR / "baseline_cv_results.csv", encoding="utf-8-sig")
    baseline_mean = baseline.loc[baseline["fold"].eq("mean")]
    sarima = pd.read_csv(OUTPUT_DIR / "sarima_candidate_summary.csv", encoding="utf-8-sig")
    ml = pd.read_csv(OUTPUT_DIR / "ml_model_cv_summary.csv", encoding="utf-8-sig")
    progression = pd.read_csv(OUTPUT_DIR / "feature_set_progression.csv", encoding="utf-8-sig")
    ablation = pd.read_csv(OUTPUT_DIR / "novel_feature_ablation.csv", encoding="utf-8-sig")
    judgements = json.loads((OUTPUT_DIR / "novel_feature_judgement.json").read_text(encoding="utf-8"))
    selected = json.loads((OUTPUT_DIR / "selected_model.json").read_text(encoding="utf-8"))
    calibration = pd.read_csv(OUTPUT_DIR / "calibration_2024_predictions.csv", encoding="utf-8-sig")
    test_audit = pd.read_csv(OUTPUT_DIR / "test_protection_audit.csv", encoding="utf-8-sig")

    persistence = float(baseline_mean.loc[baseline_mean["model"].eq("Persistence"), "RMSE"].iloc[0])
    best_sarima = sarima.iloc[0]
    sarima_improvement = (persistence - float(best_sarima["mean_RMSE"])) / persistence * 100

    transitions = []
    order = ["FS0", "FS1", "FS2-RAW", "FS2-RSESI", "FS3", "FS4-AMUG"]
    for before, after in zip(order[:-1], order[1:]):
        before_row = progression.loc[progression["feature_set"].eq(before)].iloc[0]
        after_row = progression.loc[progression["feature_set"].eq(after)].iloc[0]
        transitions.append({
            "from": before, "to": after, "before_best_model": before_row["model"],
            "after_best_model": after_row["model"], "before_RMSE": before_row["mean_RMSE"],
            "after_RMSE": after_row["mean_RMSE"],
            "improvement_pct": (before_row["mean_RMSE"] - after_row["mean_RMSE"]) / before_row["mean_RMSE"] * 100,
        })
    transition_frame = pd.DataFrame(transitions)
    transition_frame.to_csv(OUTPUT_DIR / "feature_set_transition_summary.csv", index=False, encoding="utf-8-sig")

    strongest = ml.head(10)
    calibration_abs = calibration["absolute_residual"]
    report = f"""# 모델링 1단계 결과

## 1. 목적

완료된 t월 자료로 다음 달 지역별 `R03AK_usage_per_1000`을 예측한다. Development에서만 모델과 하이퍼파라미터를 선택하고 2024는 conformal calibration에만 사용했다. 2025 Test 성능은 계산하지 않았다.

## 2. 데이터 split

- Development: target_month 2018-02~2023-12, 1,207행
- Calibration: target_month 2024-01~2024-12, 204행
- Test: target_month 2025-01~2025-12, 204행. 존재와 행 수만 확인
- no_target: 17행

## 3. fold-level leakage prevention

Fold1~3마다 region/month/trend Ridge와 residual median/MAD를 해당 fold의 train에서 새로 적합했다. 검증 연도의 통계는 RSESI·AMUG 생성, 결측 대치, scaling에 사용하지 않았다. 의료자원은 lag1q만 사용했다.

## 4. Baselines

{_markdown_table(baseline_mean, ['model','RMSE','MAE','R2'])}

Persistence는 t월 실제값을 t+1 예측으로 사용한다. Seasonal Naive는 target month의 전년도 동월이며 feature row 기준 shift(11)로 검증했다. Moving Average는 현재 t월까지 최근 3개월 trailing mean이다.

## 5. SARIMA

사전 정의한 3개 configuration을 지역별 독립 시계열로 비교했다. validation은 매월 1-step 예측 후 관측값을 상태에 추가하되 재적합하지 않는 순차 방식이다.

- Best: `{best_sarima['model']}`
- Mean RMSE: {best_sarima['mean_RMSE']:.6f}
- Persistence 대비 개선율: {sarima_improvement:.3f}%
- 실패: {int(best_sarima['failures'])}

## 6. Linear models

Ridge는 alpha 5개, ElasticNet은 alpha/l1_ratio 4개 후보만 Development CV에서 비교했다. 각 fold train에서 median imputation, missing indicator, scaling과 one-hot encoding을 적합했다.

## 7. Boosted trees

CatBoost는 region/month categorical을 native 처리하고 결측을 native 처리했다. XGBoost와 LightGBM은 region/month one-hot encoding을 fold train에서 적합하고 numeric NaN은 native 처리했다. 각 모델은 2개 사전 정의 후보만 비교했다.

## 8. Feature Set 비교

{_markdown_table(progression, ['feature_set','model','mean_RMSE','std_RMSE','mean_MAE','mean_R2'])}

단계별 best RMSE 변화:

{_markdown_table(transition_frame, ['from','to','before_RMSE','after_RMSE','improvement_pct'])}

## 9. RSESI ablation

{_markdown_table(ablation.loc[ablation['comparison'].eq('RSESI')], ['model','baseline_RMSE','novel_RMSE','delta_RMSE','improvement_pct','folds_improved','total_folds'])}

판정: **{judgements['RSESI']['judgement']}**. 개선 모델 {judgements['RSESI']['models_improved']}/{judgements['RSESI']['models_total']}, 모든 fold 개선 모델 {judgements['RSESI']['models_all_folds_improved']}개, 모델 간 중앙 개선율 {judgements['RSESI']['median_improvement_pct']:.3f}%.

## 10. AMUG ablation

{_markdown_table(ablation.loc[ablation['comparison'].eq('AMUG')], ['model','baseline_RMSE','novel_RMSE','delta_RMSE','improvement_pct','folds_improved','total_folds'])}

판정: **{judgements['AMUG']['judgement']}**. 개선 모델 {judgements['AMUG']['models_improved']}/{judgements['AMUG']['models_total']}, 모든 fold 개선 모델 {judgements['AMUG']['models_all_folds_improved']}개, 모델 간 중앙 개선율 {judgements['AMUG']['median_improvement_pct']:.3f}%.

## 11. Best Development model

- Model: `{selected['selected_model']}`
- Feature set: `{selected['feature_set']}`
- CV mean RMSE: {selected['cv_mean_RMSE']:.6f}
- CV mean MAE: {selected['cv_mean_MAE']:.6f}
- CV mean R²: {selected['cv_mean_R2']:.6f}
- Persistence 대비 개선: {selected['improvement_pct_vs_persistence']:.3f}%
- 선정 규칙: {selected['selection_rule']}

Development RMSE 최저 후보와 0.5% 이내라면 더 단순한 모델을 우선했다. 2024/2025 결과는 선정에 사용하지 않았다.

상위 Development ML 결과:

{_markdown_table(strongest, ['model','feature_set','mean_RMSE','std_RMSE','mean_MAE','mean_R2','RMSE_improvement_pct_vs_persistence'])}

## 12. 2024 Calibration

- n: {len(calibration)}
- 참고 RMSE: {selected['calibration_metrics_reference_only']['RMSE']:.6f}
- 참고 MAE: {selected['calibration_metrics_reference_only']['MAE']:.6f}
- absolute residual 평균/중앙값: {calibration_abs.mean():.6f} / {calibration_abs.median():.6f}

이 성능은 모델 재선택에 사용하지 않았다.

## 13. Conformal 준비

- 90% finite-sample quantile: {selected['conformal']['q90']:.6f} (rank {selected['conformal']['rank90']}/{selected['conformal']['n']})
- 95% sensitivity quantile: {selected['conformal']['q95']:.6f} (rank {selected['conformal']['rank95']}/{selected['conformal']['n']})

## 14. 질문별 결과

1. Persistence는 RMSE {persistence:.6f}로 강한 benchmark였다.
2. Seasonal Naive 결과는 baseline 표에 제시했다.
3. Best SARIMA의 persistence 대비 개선율은 {sarima_improvement:.3f}%였다.
4. Disease 추가효용은 FS0→FS1 변화율 {transition_frame.iloc[0]['improvement_pct']:.3f}%였다.
5. Raw environment 추가효용은 FS1→FS2-RAW 변화율 {transition_frame.iloc[1]['improvement_pct']:.3f}%였다.
6. RSESI 추가효용 판정은 {judgements['RSESI']['judgement']}이다.
7. 의료·인구자원 추가효용은 FS2-RSESI→FS3 변화율 {transition_frame.iloc[3]['improvement_pct']:.3f}%였다.
8. AMUG 추가효용 판정은 {judgements['AMUG']['judgement']}이다.
9. 안정성은 mean RMSE와 fold 표준편차를 함께 사용해 판단했다.

## 15. 연구 차별성 현재 평가

RSESI/AMUG의 실제 ablation 결과를 과장하지 않는다. 신규 변수의 가치 평가는 여러 모델과 fold의 방향·크기·일관성을 함께 사용했다.

## 16. 한계

지역-월 1,632행의 집계 관찰자료이며 J45와 의약품은 개인 수준 연결자료가 아니다. SARIMA는 제한된 후보만 비교했다. Calibration은 pooled 204건이며 지역별 conformal에는 작다. 2025는 아직 평가하지 않았다.

## 17. Test 보호

{test_audit.to_markdown(index=False)}

## 18. 다음 단계

선정된 모델과 2024 quantile을 고정한 뒤 2025 Final Test에서 point forecast와 90%/95% interval을 한 번만 평가한다. 이후 예상범위를 벗어난 지역-월 패턴을 기술적으로 탐지한다.
"""
    (PROJECT_ROOT / "docs" / "modeling_stage1_results.md").write_text(report, encoding="utf-8")


def main() -> int:
    ensure_output_dirs()
    run_baselines()
    run_sarima()
    run_ml_cv()
    evaluate_ablation()
    fit_final_and_calibrate()
    write_report()
    print("MODELING_STAGE1_COMPLETE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

