from __future__ import annotations

import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from modeling_utils import (
    PROJECT_ROOT,
    build_fold_frame,
    fit_model,
    get_feature_sets,
    load_modeling_data,
    regression_metrics,
)


MODELING_OUTPUT = PROJECT_ROOT / "outputs" / "modeling"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "final_test"
SELECTED_MODEL_PATH = MODELING_OUTPUT / "selected_model.json"
CONFORMAL_PATH = MODELING_OUTPUT / "conformal_calibration.json"
FEATURE_SETS_PATH = MODELING_OUTPUT / "feature_sets.json"
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "national_j45_modeling_base_v2_novel_features.csv"

EXPECTED_MODEL = "Ridge"
EXPECTED_FEATURE_SET = "FS1"
EXPECTED_ALPHA = 1.0
EXPECTED_Q90 = 0.31805326479627016
EXPECTED_Q95 = 0.3647956080408017
SARIMA_ORDER = (1, 1, 1)
SARIMA_SEASONAL_ORDER = (1, 1, 0, 12)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_frozen_configuration() -> tuple[dict[str, object], dict[str, object], dict[str, str]]:
    selected = json.loads(SELECTED_MODEL_PATH.read_text(encoding="utf-8"))
    conformal = json.loads(CONFORMAL_PATH.read_text(encoding="utf-8"))
    if selected["selected_model"] != EXPECTED_MODEL:
        raise RuntimeError(f"Frozen model changed: {selected['selected_model']}")
    if selected["feature_set"] != EXPECTED_FEATURE_SET:
        raise RuntimeError(f"Frozen feature set changed: {selected['feature_set']}")
    if float(selected["params"]["alpha"]) != EXPECTED_ALPHA:
        raise RuntimeError(f"Frozen alpha changed: {selected['params']}")
    if not np.isclose(float(conformal["q90"]), EXPECTED_Q90, rtol=0, atol=1e-15):
        raise RuntimeError("Frozen q90 changed")
    if not np.isclose(float(conformal["q95"]), EXPECTED_Q95, rtol=0, atol=1e-15):
        raise RuntimeError("Frozen q95 changed")
    hashes = {
        "selected_model.json": sha256(SELECTED_MODEL_PATH),
        "conformal_calibration.json": sha256(CONFORMAL_PATH),
        "feature_sets.json": sha256(FEATURE_SETS_PATH),
        "modeling_base": sha256(DATA_PATH),
    }
    return selected, conformal, hashes


def validate_test_rows(frame: pd.DataFrame, test_mask: pd.Series) -> dict[str, int]:
    test = frame.loc[test_mask]
    checks = {
        "test_rows": int(len(test)),
        "regions": int(test["region_id"].nunique()),
        "months": int(test["target_month"].nunique()),
        "duplicates": int(test.duplicated(["region_id", "target_month"]).sum()),
        "target_missing": int(test["target_R03AK_t1"].isna().sum()),
    }
    expected = {"test_rows": 204, "regions": 17, "months": 12, "duplicates": 0, "target_missing": 0}
    if checks != expected:
        raise RuntimeError(f"Final test validation failed: {checks}")
    if test["target_month"].min() != "2025-01" or test["target_month"].max() != "2025-12":
        raise RuntimeError("Unexpected final test month range")
    return checks


def baseline_predictions(frame: pd.DataFrame, test_mask: pd.Series) -> dict[str, np.ndarray]:
    seasonal = frame.groupby("region_id", sort=False)["R03AK_usage_per_1000"].shift(11)
    predictions = {
        "Persistence": frame.loc[test_mask, "R03AK_current"].to_numpy(dtype=float),
        "SeasonalNaive": seasonal.loc[test_mask].to_numpy(dtype=float),
        "MovingAverage3": frame.loc[test_mask, "R03AK_roll3_mean"].to_numpy(dtype=float),
    }
    if any(not np.isfinite(values).all() for values in predictions.values()):
        raise RuntimeError("A frozen baseline has missing test predictions")
    return predictions


def sarima_predictions(frame: pd.DataFrame) -> np.ndarray:
    prediction_map: dict[tuple[str, str], float] = {}
    for region_id, region_frame in frame.groupby("region_id", sort=False):
        region_frame = region_frame.sort_values("year_month")
        series = region_frame.set_index(pd.to_datetime(region_frame["year_month"] + "-01"))["R03AK_usage_per_1000"].astype(float)
        development = series.loc[:"2023-12-01"]
        evaluation_path = series.loc["2024-01-01":"2025-12-01"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fitted = SARIMAX(
                development,
                order=SARIMA_ORDER,
                seasonal_order=SARIMA_SEASONAL_ORDER,
                enforce_stationarity=False,
                enforce_invertibility=False,
            ).fit(disp=False, maxiter=80)
        for timestamp, actual in evaluation_path.items():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                prediction = float(np.asarray(fitted.forecast(1))[0])
                fitted = fitted.append([actual], refit=False)
            month = timestamp.strftime("%Y-%m")
            if month.startswith("2025-"):
                prediction_map[(str(region_id), month)] = prediction
    test = frame.loc[frame["split"].eq("test")]
    output = np.array([prediction_map[(str(row.region_id), row.target_month)] for row in test.itertuples()], dtype=float)
    if len(output) != 204 or not np.isfinite(output).all():
        raise RuntimeError("Fixed SARIMA did not produce 204 finite predictions")
    return output


def fixed_confirmatory_tests(
    transformed: pd.DataFrame,
    development_mask: pd.Series,
    test_mask: pd.Series,
) -> pd.DataFrame:
    summary = pd.read_csv(MODELING_OUTPUT / "ml_model_cv_summary.csv", encoding="utf-8-sig")
    feature_sets = get_feature_sets()
    requested = {
        "RSESI": ("FS2-RAW", "FS2-RSESI"),
        "AMUG": ("FS3", "FS4-AMUG"),
    }
    rows: list[dict[str, object]] = []
    for comparison, pair in requested.items():
        pair_rows: list[dict[str, object]] = []
        for feature_set in pair:
            dev_row = summary.loc[
                summary["model"].eq("ElasticNet") & summary["feature_set"].eq(feature_set)
            ].iloc[0]
            params = json.loads(str(dev_row["params_json"]))
            _, prediction = fit_model(
                "ElasticNet",
                params,
                feature_sets[feature_set],
                transformed.loc[development_mask],
                transformed.loc[test_mask],
            )
            metrics = regression_metrics(transformed.loc[test_mask, "target_R03AK_t1"], prediction)
            pair_rows.append({
                "comparison": comparison,
                "model": "ElasticNet",
                "feature_set": feature_set,
                "params_json": json.dumps(params, ensure_ascii=False, sort_keys=True),
                "Development_CV_RMSE": float(dev_row["mean_RMSE"]),
                "Test_RMSE": metrics["RMSE"],
                "Test_MAE": metrics["MAE"],
                "Test_R2": metrics["R2"],
            })
        base, novel = pair_rows
        development_improvement = (base["Development_CV_RMSE"] - novel["Development_CV_RMSE"]) / base["Development_CV_RMSE"] * 100
        test_improvement = (base["Test_RMSE"] - novel["Test_RMSE"]) / base["Test_RMSE"] * 100
        if abs(test_improvement) < 0.25:
            direction = "거의 차이 없음"
        elif np.sign(test_improvement) == np.sign(development_improvement):
            direction = "Development 신호와 같은 방향"
        else:
            direction = "Development 신호와 반대 방향"
        for row in pair_rows:
            row["Development_improvement_pct"] = development_improvement
            row["Test_improvement_pct"] = test_improvement
            row["confirmatory_direction"] = direction
            rows.append(row)
    return pd.DataFrame(rows)


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    selected, conformal, before_hashes = validate_frozen_configuration()
    base = load_modeling_data()

    # Fit all learned transformations on Development only. The returned frame contains
    # transformed 2024/2025 rows, but neither period contributes to fitting.
    fold = {"fold": "DevelopmentFrozen", "train_end": "2023-12", "validation_year": 2024}
    transformed, development_mask, calibration_mask, _ = build_fold_frame(base, fold)
    test_mask = transformed["split"].eq("test")
    if transformed.loc[development_mask, "target_month"].max() != "2023-12":
        raise RuntimeError("Frozen training boundary is not 2023-12")
    if calibration_mask.sum() != 204 or (development_mask & calibration_mask).any() or (development_mask & test_mask).any():
        raise RuntimeError("Development/calibration/test boundary failure")
    test_checks = validate_test_rows(transformed, test_mask)

    features = get_feature_sets()[EXPECTED_FEATURE_SET]
    _, ridge_prediction = fit_model(
        EXPECTED_MODEL,
        {"alpha": EXPECTED_ALPHA},
        features,
        transformed.loc[development_mask],
        transformed.loc[test_mask],
    )

    test = transformed.loc[test_mask, ["region_id", "region", "feature_month", "target_month", "target_R03AK_t1"]].copy()
    test = test.rename(columns={"target_R03AK_t1": "actual"})
    test["prediction"] = ridge_prediction
    test["residual"] = test["actual"] - test["prediction"]
    test["absolute_residual"] = test["residual"].abs()
    test.to_csv(OUTPUT_DIR / "final_test_2025_predictions.csv", index=False, encoding="utf-8-sig")

    all_predictions = baseline_predictions(transformed, test_mask)
    all_predictions["SARIMA fixed"] = sarima_predictions(transformed)
    all_predictions["Ridge FS1 selected"] = ridge_prediction
    actual = test["actual"].to_numpy(dtype=float)
    persistence_rmse = regression_metrics(actual, all_predictions["Persistence"])["RMSE"]
    comparison_rows = []
    for model, prediction in all_predictions.items():
        metrics = regression_metrics(actual, prediction)
        comparison_rows.append({
            "model": model,
            "RMSE": metrics["RMSE"],
            "MAE": metrics["MAE"],
            "R2": metrics["R2"],
            "bias": float(np.mean(actual - prediction)),
            "RMSE_vs_persistence": metrics["RMSE"] - persistence_rmse,
            "improvement_pct_vs_persistence": (persistence_rmse - metrics["RMSE"]) / persistence_rmse * 100,
        })
    comparison = pd.DataFrame(comparison_rows).sort_values("RMSE").reset_index(drop=True)
    comparison.to_csv(OUTPUT_DIR / "final_test_model_comparison.csv", index=False, encoding="utf-8-sig")

    regional_rows = []
    for (region_id, region), group in test.groupby(["region_id", "region"], sort=True):
        metrics = regression_metrics(group["actual"], group["prediction"].to_numpy())
        regional_rows.append({
            "region_id": region_id,
            "region": region,
            "RMSE": metrics["RMSE"],
            "MAE": metrics["MAE"],
            "bias": float(group["residual"].mean()),
            "n": metrics["n"],
        })
    pd.DataFrame(regional_rows).sort_values("RMSE").to_csv(
        OUTPUT_DIR / "final_test_regional_metrics.csv", index=False, encoding="utf-8-sig"
    )

    monthly_rows = []
    for month, group in test.groupby("target_month", sort=True):
        metrics = regression_metrics(group["actual"], group["prediction"].to_numpy())
        monthly_rows.append({
            "target_month": month,
            "RMSE": metrics["RMSE"],
            "MAE": metrics["MAE"],
            "bias": float(group["residual"].mean()),
            "n": metrics["n"],
        })
    pd.DataFrame(monthly_rows).to_csv(OUTPUT_DIR / "final_test_monthly_metrics.csv", index=False, encoding="utf-8-sig")

    ridge_metrics = regression_metrics(actual, ridge_prediction)
    generalization = pd.DataFrame([
        {"phase": "Development CV", "period": "2021-2023 expanding validation", "n": 612, "RMSE": selected["cv_mean_RMSE"], "selection_use": True},
        {"phase": "2024 Calibration", "period": "2024-01~2024-12", "n": 204, "RMSE": selected["calibration_metrics_reference_only"]["RMSE"], "selection_use": False},
        {"phase": "2025 Final Test", "period": "2025-01~2025-12", "n": 204, "RMSE": ridge_metrics["RMSE"], "selection_use": False},
    ])
    generalization.to_csv(OUTPUT_DIR / "generalization_summary.csv", index=False, encoding="utf-8-sig")

    confirmatory = fixed_confirmatory_tests(transformed, development_mask, test_mask)
    confirmatory.to_csv(OUTPUT_DIR / "novel_feature_confirmatory_test.csv", index=False, encoding="utf-8-sig")

    after_hashes = {
        "selected_model.json": sha256(SELECTED_MODEL_PATH),
        "conformal_calibration.json": sha256(CONFORMAL_PATH),
        "feature_sets.json": sha256(FEATURE_SETS_PATH),
        "modeling_base": sha256(DATA_PATH),
    }
    audit = pd.DataFrame([
        {"check": "frozen_model", "status": "PASS", "details": "Ridge FS1 alpha=1.0"},
        {"check": "frozen_q90", "status": "PASS", "details": f"{conformal['q90']:.15f}"},
        {"check": "frozen_q95", "status": "PASS", "details": f"{conformal['q95']:.15f}"},
        {"check": "development_train_end", "status": "PASS", "details": "2023-12"},
        {"check": "calibration_in_model_fit", "status": "PASS", "details": "NO"},
        {"check": "test_rows", "status": "PASS", "details": str(test_checks["test_rows"])},
        {"check": "test_regions", "status": "PASS", "details": str(test_checks["regions"])},
        {"check": "test_months", "status": "PASS", "details": str(test_checks["months"])},
        {"check": "test_duplicates", "status": "PASS", "details": str(test_checks["duplicates"])},
        {"check": "test_target_missing", "status": "PASS", "details": str(test_checks["target_missing"])},
        {"check": "frozen_file_hashes_unchanged", "status": "PASS" if before_hashes == after_hashes else "FAIL", "details": json.dumps(after_hashes, sort_keys=True)},
        {"check": "test_based_tuning", "status": "PASS", "details": "NO"},
    ])
    audit.to_csv(OUTPUT_DIR / "final_test_audit.csv", index=False, encoding="utf-8-sig")
    if audit["status"].ne("PASS").any():
        raise RuntimeError("Final test audit failed")

    metadata = {
        "frozen_model": {"model": EXPECTED_MODEL, "feature_set": EXPECTED_FEATURE_SET, "alpha": EXPECTED_ALPHA},
        "frozen_conformal": {"q90": conformal["q90"], "q95": conformal["q95"]},
        "hashes": after_hashes,
        "test_checks": test_checks,
        "ridge_test_metrics": {**ridge_metrics, "bias": float(test["residual"].mean())},
        "sarima_protocol": "Development fit through 2023-12; sequential one-step forecasts; observed values appended without parameter refit",
        "test_tuning_performed": False,
    }
    (OUTPUT_DIR / "final_test_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
