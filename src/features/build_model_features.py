from __future__ import annotations

"""Time-safe target, lag, rolling and medical-resource features."""

import numpy as np
import pandas as pd


ENVIRONMENT_COLUMNS = ["avg_temp", "avg_humidity", "pm10", "pm25", "o3", "no2"]


def validate_monthly_panel(frame: pd.DataFrame) -> None:
    """Row shifts only represent calendar lags on an ordered, gap-free panel."""
    if frame.empty or frame[["region_id", "year_month"]].isna().any().any():
        raise ValueError("Monthly panel is empty or has missing regional/month keys")
    periods = pd.PeriodIndex(frame["year_month"], freq="M")
    if periods.isna().any():
        raise ValueError("Invalid calendar month")
    keys = pd.DataFrame({"region_id": frame["region_id"].to_numpy(), "period": periods.asi8})
    if keys.duplicated().any():
        raise ValueError("Duplicate region/month key")
    differences = keys.groupby("region_id", sort=False)["period"].diff().dropna()
    if not differences.eq(1).all():
        raise ValueError("Each region must have ordered, consecutive months")


def add_target_and_calendar(frame: pd.DataFrame) -> pd.DataFrame:
    validate_monthly_panel(frame)
    result = frame.copy()
    result["feature_month"] = pd.PeriodIndex(result["year_month"], freq="M").astype(str)
    result["target_month"] = (pd.PeriodIndex(result["feature_month"], freq="M") + 1).astype(str)
    periods = pd.PeriodIndex(result["feature_month"], freq="M")
    result["time_index"] = (periods.year - 2018) * 12 + (periods.month - 1)
    result["target_R03AK_t1"] = result.groupby("region_id", sort=False)["R03AK_usage_per_1000"].shift(-1)
    result["split"] = np.select(
        [result["target_R03AK_t1"].isna(), result["target_month"].le("2023-12"),
         result["target_month"].between("2024-01", "2024-12"), result["target_month"].between("2025-01", "2025-12")],
        ["no_target", "development", "calibration", "test"], default="boundary_error")
    return result


def add_history_features(frame: pd.DataFrame) -> pd.DataFrame:
    validate_monthly_panel(frame)
    result = frame.copy()
    grouped = result.groupby("region_id", sort=False)
    result["R03AK_current"] = result["R03AK_usage_per_1000"]
    for lag in (1, 2, 3, 12):
        result[f"R03AK_lag{lag}"] = grouped["R03AK_usage_per_1000"].shift(lag)
    for window in (3, 6, 12):
        result[f"R03AK_roll{window}_mean"] = grouped["R03AK_usage_per_1000"].transform(lambda s, w=window: s.rolling(w, min_periods=w).mean())
    result["J45_current"] = result["j45_patients_per_1000"]
    for lag in (1, 2, 3, 12):
        result[f"J45_lag{lag}"] = grouped["j45_patients_per_1000"].shift(lag)
    for variable in ENVIRONMENT_COLUMNS:
        for lag in (1, 2, 3):
            name = f"{variable}_lag{lag}"
            expected = grouped[variable].shift(lag)
            if name in result and not result[name].equals(expected):
                result[f"{name}_source_check"] = np.isclose(result[name], expected, equal_nan=True)
            result[name] = expected
    return result


def add_lagged_medical_resources(frame: pd.DataFrame) -> pd.DataFrame:
    validate_monthly_panel(frame)
    result = frame.copy()
    grouped = result.groupby("region_id", sort=False)
    sources = {
        "medical_provider_count": "medical_providers_per_10000",
        "clinic_count": "clinics_per_10000",
        "pharmacy_count": "pharmacies_per_10000",
        "general_hospital_count": "general_hospitals_per_100000",
    }
    for count_col, rate_col in sources.items():
        result[f"{count_col}_lag1q"] = grouped[count_col].shift(3)
        result[f"{rate_col}_lag1q"] = grouped[rate_col].shift(3)
    return result


def build_feature_sets() -> pd.DataFrame:
    additions = {
        "FS0": ["R03AK_current", "R03AK_lag1", "R03AK_lag2", "R03AK_lag3", "R03AK_lag12", "R03AK_roll3_mean", "R03AK_roll6_mean", "R03AK_roll12_mean", "month", "time_index", "region_id"],
        "FS1": ["J45_current", "J45_lag1", "J45_lag2", "J45_lag3", "J45_lag12"],
        "FS2-RAW": [*ENVIRONMENT_COLUMNS, *[f"{c}_lag{lag}" for c in ENVIRONMENT_COLUMNS for lag in (1, 2, 3)]],
        "FS2-RSESI": ["RSESI_pollution", "RSESI_weather", "RSESI_total", "RSESI_pollution_lag1", "RSESI_pollution_lag2", "RSESI_total_lag1"],
        "FS3": ["population_total", "population_65plus", "elderly_ratio", "medical_provider_count_lag1q", "clinic_count_lag1q", "pharmacy_count_lag1q", "general_hospital_count_lag1q", "medical_providers_per_10000_lag1q", "clinics_per_10000_lag1q", "pharmacies_per_10000_lag1q", "general_hospitals_per_100000_lag1q"],
        "FS4-AMUG": ["AMUG", "AMUG_lag1", "AMUG_lag2", "AMUG_roll3_mean"],
    }
    rows: list[dict[str, str]] = []
    cumulative: list[str] = []
    for feature_set, new_features in additions.items():
        cumulative.extend(new_features)
        rows.extend({"feature_set": feature_set, "feature": feature} for feature in cumulative)
    return pd.DataFrame(rows)

