from __future__ import annotations

import json

import numpy as np
import pandas as pd

from modeling_utils import (
    FOLDS, OUTPUT_DIR, build_fold_frame, ensure_output_dirs, fit_model, get_feature_sets,
    load_modeling_data, model_parameter_grid, params_json, regression_metrics, validate_feature_sets,
)


MODEL_NAMES = ["Ridge", "ElasticNet", "CatBoost", "XGBoost", "LightGBM"]


def run_ml_cv() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ensure_output_dirs()
    base = load_modeling_data()
    feature_sets = get_feature_sets()
    validate_feature_sets(base, feature_sets)
    (OUTPUT_DIR / "feature_sets.json").write_text(json.dumps(feature_sets, ensure_ascii=False, indent=2), encoding="utf-8")

    fold_data: dict[str, tuple[pd.DataFrame, pd.Series, pd.Series]] = {}
    fit_audit = []
    for fold in FOLDS:
        frame, train, valid, fit_info = build_fold_frame(base, fold)
        fold_data[str(fold["fold"])] = (frame, train, valid)
        fit_info = fit_info.copy()
        fit_info["fold"] = fold["fold"]
        fit_info["train_target_end"] = fold["train_end"]
        fit_audit.append(fit_info)
    pd.concat(fit_audit, ignore_index=True).to_csv(OUTPUT_DIR / "fold_novel_feature_fit_audit.csv", index=False, encoding="utf-8-sig")

    result_rows: list[dict[str, object]] = []
    prediction_rows: list[pd.DataFrame] = []
    tuning_rows: list[dict[str, object]] = []

    for model_name in MODEL_NAMES:
        for feature_set, features in feature_sets.items():
            candidates = []
            for params in model_parameter_grid(model_name):
                fold_scores = []
                failed = None
                for fold in FOLDS:
                    frame, train, valid = fold_data[str(fold["fold"])]
                    try:
                        _, prediction = fit_model(model_name, params, features, frame.loc[train], frame.loc[valid])
                        metrics = regression_metrics(frame.loc[valid, "target_R03AK_t1"], prediction)
                        fold_scores.append(metrics["RMSE"])
                    except Exception as exc:
                        failed = f"{type(exc).__name__}: {exc}"
                        break
                mean_rmse = float(np.mean(fold_scores)) if len(fold_scores) == len(FOLDS) else np.inf
                candidate = {"params": params, "mean_RMSE": mean_rmse, "error": failed}
                candidates.append(candidate)
                tuning_rows.append({"model": model_name, "feature_set": feature_set, "params_json": params_json(params), "mean_RMSE": mean_rmse if np.isfinite(mean_rmse) else np.nan, "status": "SUCCESS" if failed is None else "FAILED", "error": failed or ""})
            successful = [c for c in candidates if np.isfinite(c["mean_RMSE"])]
            if not successful:
                raise RuntimeError(f"All tuning candidates failed for {model_name}/{feature_set}")
            best = min(successful, key=lambda x: x["mean_RMSE"])
            print(f"TUNED {model_name}/{feature_set}: RMSE={best['mean_RMSE']:.6f}", flush=True)

            for fold in FOLDS:
                frame, train, valid = fold_data[str(fold["fold"])]
                _, prediction = fit_model(model_name, best["params"], features, frame.loc[train], frame.loc[valid])
                metrics = regression_metrics(frame.loc[valid, "target_R03AK_t1"], prediction)
                result_rows.append({
                    "model": model_name, "feature_set": feature_set, "fold": fold["fold"],
                    "train_start": frame.loc[train, "target_month"].min(),
                    "train_end": frame.loc[train, "target_month"].max(),
                    "validation_year": int(fold["validation_year"]), "n_train": int(train.sum()),
                    "n_validation": int(valid.sum()), **metrics, "params_json": params_json(best["params"]),
                })
                pred = frame.loc[valid, ["region_id", "region", "feature_month", "target_month", "target_R03AK_t1"]].copy()
                pred = pred.rename(columns={"target_R03AK_t1": "actual"})
                pred["prediction"] = prediction
                pred["model"] = model_name
                pred["feature_set"] = feature_set
                pred["fold"] = fold["fold"]
                prediction_rows.append(pred)

    results = pd.DataFrame(result_rows)
    predictions = pd.concat(prediction_rows, ignore_index=True)
    summaries = []
    for (model_name, feature_set), group in results.groupby(["model", "feature_set"], sort=False):
        pooled = predictions.loc[predictions["model"].eq(model_name) & predictions["feature_set"].eq(feature_set)]
        pooled_metrics = regression_metrics(pooled["actual"], pooled["prediction"].to_numpy())
        summaries.append({
            "model": model_name, "feature_set": feature_set,
            "mean_RMSE": float(group["RMSE"].mean()), "std_RMSE": float(group["RMSE"].std(ddof=0)),
            "mean_MAE": float(group["MAE"].mean()), "mean_R2": float(group["R2"].mean()),
            "pooled_RMSE": pooled_metrics["RMSE"], "pooled_MAE": pooled_metrics["MAE"],
            "params_json": group["params_json"].iloc[0],
        })
    summary = pd.DataFrame(summaries)

    baseline = pd.read_csv(OUTPUT_DIR / "baseline_cv_results.csv", encoding="utf-8-sig")
    persistence = float(baseline.loc[(baseline["model"] == "Persistence") & (baseline["fold"] == "mean"), "RMSE"].iloc[0])
    seasonal = float(baseline.loc[(baseline["model"] == "SeasonalNaive") & (baseline["fold"] == "mean"), "RMSE"].iloc[0])
    summary["RMSE_improvement_vs_persistence"] = persistence - summary["mean_RMSE"]
    summary["RMSE_improvement_pct_vs_persistence"] = (persistence - summary["mean_RMSE"]) / persistence * 100
    summary["RMSE_improvement_vs_seasonal_naive"] = seasonal - summary["mean_RMSE"]
    summary["RMSE_improvement_pct_vs_seasonal_naive"] = (seasonal - summary["mean_RMSE"]) / seasonal * 100
    summary = summary.sort_values(["mean_RMSE", "std_RMSE"]).reset_index(drop=True)

    results.to_csv(OUTPUT_DIR / "model_cv_results.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(OUTPUT_DIR / "model_cv_summary.csv", index=False, encoding="utf-8-sig")
    results.to_csv(OUTPUT_DIR / "ml_model_cv_results.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(OUTPUT_DIR / "ml_model_cv_summary.csv", index=False, encoding="utf-8-sig")
    predictions.to_csv(OUTPUT_DIR / "ml_cv_predictions.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(tuning_rows).to_csv(OUTPUT_DIR / "model_tuning_audit.csv", index=False, encoding="utf-8-sig")
    return results, summary, predictions


def main() -> int:
    _, summary, _ = run_ml_cv()
    print(summary.head(15).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

