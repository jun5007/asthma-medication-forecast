from __future__ import annotations

"""Leakage-safe construction of RSESI and AMUG research features."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge


ENVIRONMENT_COLUMNS = ["pm10", "pm25", "o3", "no2", "avg_temp", "avg_humidity"]
POLLUTION_COLUMNS = ["pm10", "pm25", "o3", "no2"]
WEATHER_COLUMNS = ["avg_temp", "avg_humidity"]


@dataclass(frozen=True)
class ResidualFitInfo:
    variable: str
    train_rows: int
    median: float
    mad: float
    scale_method: str


def _design_matrix(frame: pd.DataFrame) -> pd.DataFrame:
    design = pd.DataFrame(index=frame.index)
    design["time_index"] = frame["time_index"].astype(float)
    region = pd.get_dummies(frame["region_id"], prefix="region", drop_first=True, dtype=float)
    month = pd.get_dummies(frame["month"].astype(str), prefix="month", drop_first=True, dtype=float)
    return pd.concat([design, region, month], axis=1)


def residualize_train_only(
    frame: pd.DataFrame, variable: str, train_mask: pd.Series, *, alpha: float = 1.0
) -> tuple[pd.Series, pd.Series, ResidualFitInfo]:
    """Fit region/month/trend on development rows only, then transform all rows."""
    design = _design_matrix(frame)
    valid_train = train_mask & frame[variable].notna()
    if valid_train.sum() < 20:
        raise RuntimeError(f"Insufficient development observations for {variable}")
    model = Ridge(alpha=alpha, fit_intercept=True)
    model.fit(design.loc[valid_train], frame.loc[valid_train, variable].astype(float))
    fitted = pd.Series(model.predict(design), index=frame.index, dtype=float)
    residual = frame[variable].astype(float) - fitted
    residual.loc[frame[variable].isna()] = np.nan
    train_residual = residual.loc[valid_train]
    median = float(train_residual.median())
    mad = float((train_residual - median).abs().median())
    if np.isfinite(mad) and mad > 0:
        robust_z = 0.6745 * (residual - median) / mad
        method = "median/MAD"
    else:
        std = float(train_residual.std(ddof=0))
        if not np.isfinite(std) or std <= 0:
            raise RuntimeError(f"Both MAD and standard deviation are zero for {variable}")
        robust_z = (residual - float(train_residual.mean())) / std
        method = "mean/std fallback"
    return residual, robust_z, ResidualFitInfo(variable, int(valid_train.sum()), median, mad, method)


def build_novel_features(
    frame: pd.DataFrame, train_mask: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame]:
    result = frame.copy()
    fit_rows: list[dict[str, object]] = []
    for variable in ENVIRONMENT_COLUMNS:
        residual, robust_z, info = residualize_train_only(result, variable, train_mask)
        result[f"environment_residual_{variable}"] = residual
        result[f"environment_robust_z_{variable}"] = robust_z
        component = robust_z.clip(lower=0) if variable in POLLUTION_COLUMNS else robust_z.abs()
        result[f"environment_shock_{variable}"] = component
        fit_rows.append(info.__dict__)

    pollution = [f"environment_shock_{c}" for c in POLLUTION_COLUMNS]
    weather = [f"environment_shock_{c}" for c in WEATHER_COLUMNS]
    all_components = pollution + weather
    result["RSESI_pollution"] = result[pollution].mean(axis=1, skipna=False)
    result["RSESI_weather"] = result[weather].mean(axis=1, skipna=False)
    result["RSESI_component_count"] = result[all_components].notna().sum(axis=1).astype(int)
    result["RSESI_total"] = result[all_components].mean(axis=1, skipna=False)

    for variable, prefix in (("R03AK_usage_per_1000", "R03AK"), ("j45_patients_per_1000", "J45")):
        residual, robust_z, info = residualize_train_only(result, variable, train_mask)
        result[f"{prefix}_seasonal_residual"] = residual
        result[f"{prefix}_seasonal_deviation_z"] = robust_z
        fit_rows.append(info.__dict__)
    result["AMUG"] = result["R03AK_seasonal_deviation_z"] - result["J45_seasonal_deviation_z"]

    grouped = result.groupby("region_id", sort=False)
    result["RSESI_pollution_lag1"] = grouped["RSESI_pollution"].shift(1)
    result["RSESI_pollution_lag2"] = grouped["RSESI_pollution"].shift(2)
    result["RSESI_total_lag1"] = grouped["RSESI_total"].shift(1)
    result["AMUG_lag1"] = grouped["AMUG"].shift(1)
    result["AMUG_lag2"] = grouped["AMUG"].shift(2)
    result["AMUG_roll3_mean"] = grouped["AMUG"].transform(lambda s: s.rolling(3, min_periods=3).mean())
    return result, pd.DataFrame(fit_rows)

