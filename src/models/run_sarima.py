from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from modeling_utils import FOLDS, OUTPUT_DIR, ensure_output_dirs, load_modeling_data, regression_metrics


SARIMA_CANDIDATES = [
    {"order": (0, 1, 1), "seasonal_order": (0, 1, 1, 12)},
    {"order": (1, 1, 0), "seasonal_order": (0, 1, 1, 12)},
    {"order": (1, 1, 1), "seasonal_order": (1, 1, 0, 12)},
]


def _config_name(config: dict[str, tuple[int, ...]]) -> str:
    return f"SARIMA{config['order']}x{config['seasonal_order']}"


def _sequential_region_forecast(
    region_frame: pd.DataFrame,
    train_end: str,
    validation_year: int,
    config: dict[str, tuple[int, ...]],
) -> tuple[pd.DataFrame, str | None]:
    series = region_frame.set_index(pd.to_datetime(region_frame["year_month"] + "-01"))["R03AK_usage_per_1000"].astype(float)
    train = series.loc[:f"{train_end}-01"]
    validation = series.loc[f"{validation_year}-01-01":f"{validation_year}-12-01"]
    if len(validation) != 12:
        return pd.DataFrame(), f"validation_length={len(validation)}"
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fitted = SARIMAX(
                train, order=config["order"], seasonal_order=config["seasonal_order"],
                enforce_stationarity=False, enforce_invertibility=False,
            ).fit(disp=False, maxiter=80)
        predictions = []
        for timestamp, actual in validation.items():
            forecast = float(np.asarray(fitted.forecast(steps=1))[0])
            predictions.append(forecast)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fitted = fitted.append([actual], refit=False)
        output = pd.DataFrame({"target_month": validation.index.strftime("%Y-%m"), "actual": validation.values, "prediction": predictions})
        return output, None
    except Exception as exc:  # model-specific convergence/runtime failures are reported, not hidden
        return pd.DataFrame(), f"{type(exc).__name__}: {exc}"


def run_sarima() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ensure_output_dirs()
    frame = load_modeling_data()
    result_rows: list[dict[str, object]] = []
    prediction_rows: list[pd.DataFrame] = []
    failures: list[dict[str, object]] = []

    for config in SARIMA_CANDIDATES:
        config_name = _config_name(config)
        for fold in FOLDS:
            fold_predictions = []
            for (region_id, region), region_frame in frame.groupby(["region_id", "region"], sort=False):
                forecast, error = _sequential_region_forecast(region_frame, str(fold["train_end"]), int(fold["validation_year"]), config)
                if error:
                    failures.append({"model": config_name, "fold": fold["fold"], "region_id": region_id, "region": region, "error": error})
                    continue
                forecast["region_id"] = region_id
                forecast["region"] = region
                forecast["model"] = config_name
                forecast["fold"] = fold["fold"]
                fold_predictions.append(forecast)
            if len(fold_predictions) != 17:
                result_rows.append({"model": config_name, "fold": fold["fold"], "validation_year": fold["validation_year"], "n_validation": sum(len(x) for x in fold_predictions), "RMSE": np.nan, "MAE": np.nan, "R2": np.nan, "status": "FAILED"})
                continue
            fold_frame = pd.concat(fold_predictions, ignore_index=True)
            metrics = regression_metrics(fold_frame["actual"], fold_frame["prediction"].to_numpy())
            result_rows.append({"model": config_name, "fold": fold["fold"], "validation_year": int(fold["validation_year"]), "n_validation": len(fold_frame), **metrics, "status": "SUCCESS"})
            prediction_rows.append(fold_frame)

    results = pd.DataFrame(result_rows)
    predictions = pd.concat(prediction_rows, ignore_index=True) if prediction_rows else pd.DataFrame()
    failures_frame = pd.DataFrame(failures, columns=["model", "fold", "region_id", "region", "error"])
    summaries = []
    for model, group in results.groupby("model"):
        valid = group.loc[group["status"].eq("SUCCESS")]
        pooled = predictions.loc[predictions["model"].eq(model)] if not predictions.empty else pd.DataFrame()
        pooled_metrics = regression_metrics(pooled["actual"], pooled["prediction"].to_numpy()) if len(pooled) else {"RMSE": np.nan, "MAE": np.nan, "R2": np.nan, "n": 0}
        summaries.append({
            "model": model, "order": json.dumps(next(c["order"] for c in SARIMA_CANDIDATES if _config_name(c) == model)),
            "seasonal_order": json.dumps(next(c["seasonal_order"] for c in SARIMA_CANDIDATES if _config_name(c) == model)),
            "mean_RMSE": float(valid["RMSE"].mean()), "std_RMSE": float(valid["RMSE"].std(ddof=0)),
            "mean_MAE": float(valid["MAE"].mean()), "mean_R2": float(valid["R2"].mean()),
            "pooled_RMSE": pooled_metrics["RMSE"], "pooled_MAE": pooled_metrics["MAE"],
            "successful_folds": int(len(valid)), "failures": int((group["status"] != "SUCCESS").sum()),
        })
    summary = pd.DataFrame(summaries).sort_values("mean_RMSE")
    results.to_csv(OUTPUT_DIR / "sarima_cv_results.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(OUTPUT_DIR / "sarima_candidate_summary.csv", index=False, encoding="utf-8-sig")
    predictions.to_csv(OUTPUT_DIR / "sarima_cv_predictions.csv", index=False, encoding="utf-8-sig")
    failures_frame.to_csv(OUTPUT_DIR / "sarima_failures.csv", index=False, encoding="utf-8-sig")
    return results, summary, predictions


def main() -> int:
    _, summary, _ = run_sarima()
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

