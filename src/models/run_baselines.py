from __future__ import annotations

import pandas as pd

from modeling_utils import FOLDS, OUTPUT_DIR, ensure_output_dirs, fold_masks, load_modeling_data, regression_metrics


BASELINE_COLUMNS = {
    "Persistence": "R03AK_usage_per_1000",
    "SeasonalNaive": "baseline_seasonal_naive",
    "MovingAverage3": "R03AK_roll3_mean",
}


def run_baselines() -> tuple[pd.DataFrame, pd.DataFrame]:
    ensure_output_dirs()
    frame = load_modeling_data()
    frame["baseline_seasonal_naive"] = frame.groupby("region_id")["R03AK_usage_per_1000"].shift(11)
    # target month t+1's same month last year is feature month t-11.
    check = frame.groupby("region_id")["R03AK_usage_per_1000"].shift(11)
    if not frame["baseline_seasonal_naive"].equals(check):
        raise RuntimeError("Seasonal naive shift validation failed")

    rows: list[dict[str, object]] = []
    predictions: list[pd.DataFrame] = []
    for model_name, column in BASELINE_COLUMNS.items():
        fold_metrics = []
        model_predictions = []
        for fold in FOLDS:
            train, valid = fold_masks(frame, fold)
            valid_frame = frame.loc[valid].copy()
            prediction = valid_frame[column].to_numpy(dtype=float)
            metrics = regression_metrics(valid_frame["target_R03AK_t1"], prediction)
            if metrics["n"] != 204:
                raise RuntimeError(f"{model_name} {fold['fold']} incomplete predictions")
            row = {
                "model": model_name, "fold": fold["fold"],
                "train_start": frame.loc[train, "target_month"].min(),
                "train_end": frame.loc[train, "target_month"].max(),
                "validation_year": int(fold["validation_year"]),
                "n_train": int(train.sum()), "n_validation": int(valid.sum()), **metrics,
            }
            rows.append(row)
            fold_metrics.append(row)
            out = valid_frame[["region_id", "region", "feature_month", "target_month", "target_R03AK_t1"]].copy()
            out = out.rename(columns={"target_R03AK_t1": "actual"})
            out["prediction"] = prediction
            out["model"] = model_name
            out["fold"] = fold["fold"]
            model_predictions.append(out)
            predictions.append(out)

        fold_df = pd.DataFrame(fold_metrics)
        pooled = pd.concat(model_predictions, ignore_index=True)
        pooled_metrics = regression_metrics(pooled["actual"], pooled["prediction"].to_numpy())
        rows.append({
            "model": model_name, "fold": "mean", "train_start": "", "train_end": "",
            "validation_year": "", "n_train": int(fold_df["n_train"].mean()),
            "n_validation": int(fold_df["n_validation"].sum()),
            "RMSE": float(fold_df["RMSE"].mean()), "MAE": float(fold_df["MAE"].mean()),
            "R2": float(fold_df["R2"].mean()), "n": int(fold_df["n"].sum()),
        })
        rows.append({
            "model": model_name, "fold": "pooled", "train_start": "", "train_end": "",
            "validation_year": "", "n_train": int(fold_df["n_train"].mean()),
            "n_validation": len(pooled), **pooled_metrics,
        })

    results = pd.DataFrame(rows)
    prediction_frame = pd.concat(predictions, ignore_index=True)
    results.to_csv(OUTPUT_DIR / "baseline_cv_results.csv", index=False, encoding="utf-8-sig")
    prediction_frame.to_csv(OUTPUT_DIR / "baseline_cv_predictions.csv", index=False, encoding="utf-8-sig")
    return results, prediction_frame


def main() -> int:
    results, _ = run_baselines()
    print(results.loc[results["fold"].eq("mean"), ["model", "RMSE", "MAE", "R2"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

