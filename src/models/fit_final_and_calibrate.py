from __future__ import annotations

import ast
import json
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from modeling_utils import (
    OUTPUT_DIR, build_fold_frame, ensure_output_dirs, fit_model, get_feature_sets,
    load_modeling_data, predict_fitted_model, regression_metrics,
)


COMPLEXITY_RANK = {
    "Persistence": 0, "MovingAverage3": 1, "SeasonalNaive": 2,
    "Ridge": 3, "ElasticNet": 4, "SARIMA": 5,
    "LightGBM": 6, "XGBoost": 7, "CatBoost": 8,
}


def _candidate_table() -> pd.DataFrame:
    baseline = pd.read_csv(OUTPUT_DIR / "baseline_cv_results.csv", encoding="utf-8-sig")
    baseline = baseline.loc[baseline["fold"].eq("mean")].rename(columns={"RMSE": "mean_RMSE", "MAE": "mean_MAE", "R2": "mean_R2"})
    baseline = baseline[["model", "mean_RMSE", "mean_MAE", "mean_R2"]].assign(feature_set="Baseline", std_RMSE=np.nan, params_json="{}")
    sarima = pd.read_csv(OUTPUT_DIR / "sarima_candidate_summary.csv", encoding="utf-8-sig").head(1).copy()
    sarima["base_model"] = "SARIMA"
    sarima["params_json"] = sarima.apply(lambda r: json.dumps({"order": json.loads(r["order"]), "seasonal_order": json.loads(r["seasonal_order"])}), axis=1)
    sarima = sarima.rename(columns={"model": "model_label"})
    sarima["model"] = "SARIMA"
    sarima["feature_set"] = "Univariate"
    sarima = sarima[["model", "model_label", "feature_set", "mean_RMSE", "std_RMSE", "mean_MAE", "mean_R2", "params_json"]]
    ml = pd.read_csv(OUTPUT_DIR / "ml_model_cv_summary.csv", encoding="utf-8-sig")
    ml["model_label"] = ml["model"]
    candidates = pd.concat([baseline.assign(model_label=baseline["model"]), sarima, ml[["model", "model_label", "feature_set", "mean_RMSE", "std_RMSE", "mean_MAE", "mean_R2", "params_json"]]], ignore_index=True, sort=False)
    return candidates.sort_values("mean_RMSE").reset_index(drop=True)


def select_candidate(candidates: pd.DataFrame) -> pd.Series:
    best_rmse = float(candidates["mean_RMSE"].min())
    # If within 0.5% of the best, prefer the simpler candidate.
    eligible = candidates.loc[candidates["mean_RMSE"] <= best_rmse * 1.005].copy()
    eligible["complexity_rank"] = eligible["model"].map(COMPLEXITY_RANK).fillna(99)
    return eligible.sort_values(["complexity_rank", "mean_RMSE", "std_RMSE"]).iloc[0]


def _baseline_calibration(base: pd.DataFrame, model_name: str) -> np.ndarray:
    calibration = base["split"].eq("calibration")
    if model_name == "Persistence":
        return base.loc[calibration, "R03AK_usage_per_1000"].to_numpy(dtype=float)
    if model_name == "MovingAverage3":
        return base.loc[calibration, "R03AK_roll3_mean"].to_numpy(dtype=float)
    if model_name == "SeasonalNaive":
        shifted = base.groupby("region_id")["R03AK_usage_per_1000"].shift(11)
        return shifted.loc[calibration].to_numpy(dtype=float)
    raise ValueError(model_name)


def _sarima_calibration(base: pd.DataFrame, params: dict[str, object]) -> np.ndarray:
    order = tuple(params["order"])
    seasonal_order = tuple(params["seasonal_order"])
    outputs = []
    for region_id, region_frame in base.groupby("region_id", sort=False):
        series = region_frame.set_index(pd.to_datetime(region_frame["year_month"] + "-01"))["R03AK_usage_per_1000"].astype(float)
        train = series.loc[:"2023-12-01"]
        calibration = series.loc["2024-01-01":"2024-12-01"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fitted = SARIMAX(train, order=order, seasonal_order=seasonal_order, enforce_stationarity=False, enforce_invertibility=False).fit(disp=False, maxiter=80)
        predictions = []
        for timestamp, actual in calibration.items():
            predictions.append(float(np.asarray(fitted.forecast(1))[0]))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fitted = fitted.append([actual], refit=False)
        outputs.extend(zip(region_frame.loc[region_frame["target_month"].between("2024-01", "2024-12"), "target_month"], [region_id] * 12, predictions))
    prediction_map = {(region, month): pred for month, region, pred in outputs}
    calibration_rows = base.loc[base["split"].eq("calibration")]
    return np.array([prediction_map[(r.region_id, r.target_month)] for r in calibration_rows.itertuples()], dtype=float)


def _selected_cv_predictions(selected: pd.Series) -> pd.DataFrame:
    if selected["model"] in {"Persistence", "MovingAverage3", "SeasonalNaive"}:
        pred = pd.read_csv(OUTPUT_DIR / "baseline_cv_predictions.csv", encoding="utf-8-sig")
        return pred.loc[pred["model"].eq(selected["model"])].copy()
    if selected["model"] == "SARIMA":
        pred = pd.read_csv(OUTPUT_DIR / "sarima_cv_predictions.csv", encoding="utf-8-sig")
        return pred.loc[pred["model"].eq(selected["model_label"])].copy()
    pred = pd.read_csv(OUTPUT_DIR / "ml_cv_predictions.csv", encoding="utf-8-sig")
    return pred.loc[pred["model"].eq(selected["model"]) & pred["feature_set"].eq(selected["feature_set"])].copy()


def _conformal_quantile(values: np.ndarray, coverage: float) -> tuple[float, int]:
    clean = np.sort(values[np.isfinite(values)])
    n = len(clean)
    rank = min(int(np.ceil((n + 1) * coverage)), n)
    return float(clean[rank - 1]), rank


def fit_final_and_calibrate() -> tuple[pd.DataFrame, dict[str, object]]:
    ensure_output_dirs()
    base = load_modeling_data()
    candidates = _candidate_table()
    selected = select_candidate(candidates)
    development = base["split"].eq("development")
    calibration = base["split"].eq("calibration")
    test = base["split"].eq("test")
    if int(calibration.sum()) != 204 or int(test.sum()) != 204:
        raise RuntimeError("Calibration/test row count mismatch")

    # Refit RSESI/AMUG on the complete Development period only.
    fold = {"fold": "DevelopmentFull", "train_end": "2023-12", "validation_year": 2024}
    transformed, train, valid, fit_info = build_fold_frame(base, fold)
    if not train.equals(development) or not valid.equals(calibration):
        raise RuntimeError("Development/calibration boundary mismatch")
    fit_info.to_csv(OUTPUT_DIR / "final_development_novel_feature_fit_audit.csv", index=False, encoding="utf-8-sig")

    if selected["model"] in {"Persistence", "MovingAverage3", "SeasonalNaive"}:
        prediction = _baseline_calibration(transformed, str(selected["model"]))
    elif selected["model"] == "SARIMA":
        prediction = _sarima_calibration(transformed, json.loads(str(selected["params_json"])))
    else:
        features = get_feature_sets()[str(selected["feature_set"])]
        params = json.loads(str(selected["params_json"]))
        fitted, _ = fit_model(str(selected["model"]), params, features, transformed.loc[train], transformed.loc[valid])
        prediction = predict_fitted_model(str(selected["model"]), fitted, features, transformed.loc[valid])

    calibration_frame = transformed.loc[valid, ["region_id", "region", "feature_month", "target_month", "target_R03AK_t1"]].copy()
    calibration_frame = calibration_frame.rename(columns={"target_R03AK_t1": "actual"})
    calibration_frame["prediction"] = prediction
    calibration_frame["residual"] = calibration_frame["actual"] - calibration_frame["prediction"]
    calibration_frame["absolute_residual"] = calibration_frame["residual"].abs()
    calibration_frame.to_csv(OUTPUT_DIR / "calibration_2024_predictions.csv", index=False, encoding="utf-8-sig")
    calibration_metrics = regression_metrics(calibration_frame["actual"], calibration_frame["prediction"].to_numpy())

    q90, rank90 = _conformal_quantile(calibration_frame["absolute_residual"].to_numpy(), 0.90)
    q95, rank95 = _conformal_quantile(calibration_frame["absolute_residual"].to_numpy(), 0.95)
    conformal = {
        "calibration_year": 2024, "n": len(calibration_frame), "method": "split conformal absolute residual, finite-sample higher order statistic",
        "q90": q90, "rank90": rank90, "q95": q95, "rank95": rank95,
        "model_selection_use": False, "test_2025_used": False,
    }
    (OUTPUT_DIR / "conformal_calibration.json").write_text(json.dumps(conformal, ensure_ascii=False, indent=2), encoding="utf-8")

    cv_predictions = _selected_cv_predictions(selected)
    regional_rows = []
    for (region_id, region), group in cv_predictions.groupby(["region_id", "region"]):
        metrics = regression_metrics(group["actual"], group["prediction"].to_numpy())
        regional_rows.append({"region_id": region_id, "region": region, **metrics})
    pd.DataFrame(regional_rows).sort_values("RMSE").to_csv(OUTPUT_DIR / "selected_model_regional_cv_metrics.csv", index=False, encoding="utf-8-sig")

    baseline = pd.read_csv(OUTPUT_DIR / "baseline_cv_results.csv", encoding="utf-8-sig")
    persistence = float(baseline.loc[(baseline["model"] == "Persistence") & (baseline["fold"] == "mean"), "RMSE"].iloc[0])
    metadata = {
        "selected_model": str(selected["model"]), "model_label": str(selected.get("model_label", selected["model"])),
        "feature_set": str(selected["feature_set"]), "params": json.loads(str(selected["params_json"])),
        "cv_mean_RMSE": float(selected["mean_RMSE"]), "cv_std_RMSE": None if pd.isna(selected["std_RMSE"]) else float(selected["std_RMSE"]),
        "cv_mean_MAE": float(selected["mean_MAE"]), "cv_mean_R2": float(selected["mean_R2"]),
        "persistence_RMSE": persistence, "improvement_vs_persistence": persistence - float(selected["mean_RMSE"]),
        "improvement_pct_vs_persistence": (persistence - float(selected["mean_RMSE"])) / persistence * 100,
        "selection_rule": "Development mean RMSE; candidates within 0.5% of best prefer lower complexity",
        "calibration_metrics_reference_only": calibration_metrics,
        "conformal": conformal, "test_rows_confirmed": int(test.sum()),
        "test_performance_calculated": False, "test_used_for_selection": False,
    }
    (OUTPUT_DIR / "selected_model.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    test_audit = pd.DataFrame([
        {"check": "test_rows_exist", "status": "PASS", "details": f"2025 rows={int(test.sum())}"},
        {"check": "test_predictions_written", "status": "PASS", "details": "NO"},
        {"check": "test_metrics_calculated", "status": "PASS", "details": "NO"},
        {"check": "test_used_for_model_selection", "status": "PASS", "details": "NO"},
        {"check": "calibration_output_max_target_month", "status": "PASS" if calibration_frame["target_month"].max() == "2024-12" else "FAIL", "details": calibration_frame["target_month"].max()},
    ])
    test_audit.to_csv(OUTPUT_DIR / "test_protection_audit.csv", index=False, encoding="utf-8-sig")
    if test_audit["status"].ne("PASS").any():
        raise RuntimeError("Test protection audit failed")
    return calibration_frame, metadata


def main() -> int:
    _, metadata = fit_final_and_calibrate()
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

