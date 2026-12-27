from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from features.build_model_features import add_history_features, add_lagged_medical_resources  # noqa: E402
from features.build_novel_features import build_novel_features  # noqa: E402


DATA_PATH = PROJECT_ROOT / "data" / "processed" / "national_j45_modeling_base_v2_novel_features.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "modeling"
FIGURE_DIR = OUTPUT_DIR / "figures"
RANDOM_SEED = 42

FOLDS = [
    {"fold": "Fold1", "train_end": "2020-12", "validation_year": 2021},
    {"fold": "Fold2", "train_end": "2021-12", "validation_year": 2022},
    {"fold": "Fold3", "train_end": "2022-12", "validation_year": 2023},
]


def load_modeling_data() -> pd.DataFrame:
    frame = pd.read_csv(DATA_PATH, encoding="utf-8-sig", dtype={"region_id": str, "year_month": str})
    required = {"target_R03AK_t1", "feature_month", "target_month", "split", "region_id", "region"}
    missing = required - set(frame.columns)
    if missing:
        raise RuntimeError(f"Missing required modeling columns: {sorted(missing)}")
    if len(frame) != 1632 or frame.duplicated(["region_id", "year_month"]).any():
        raise RuntimeError("Modeling base row/key validation failed")
    counts = frame["split"].value_counts().to_dict()
    expected = {"development": 1207, "calibration": 204, "test": 204, "no_target": 17}
    if counts != expected:
        raise RuntimeError(f"Unexpected split counts: {counts}")
    return frame.sort_values(["region_id", "year_month"]).reset_index(drop=True)


def get_feature_sets() -> dict[str, list[str]]:
    fs0 = [
        "R03AK_current", "R03AK_lag1", "R03AK_lag2", "R03AK_lag3", "R03AK_lag12",
        "R03AK_roll3_mean", "R03AK_roll6_mean", "R03AK_roll12_mean",
        "month", "time_index", "region_id",
    ]
    fs1 = fs0 + ["J45_current", "J45_lag1", "J45_lag2", "J45_lag3", "J45_lag12"]
    environment = ["avg_temp", "avg_humidity", "pm10", "pm25", "o3", "no2"]
    fs2_raw = fs1 + environment + [f"{c}_lag{lag}" for c in environment for lag in (1, 2, 3)]
    fs2_rsesi = fs2_raw + [
        "RSESI_pollution", "RSESI_weather", "RSESI_total",
        "RSESI_pollution_lag1", "RSESI_pollution_lag2", "RSESI_total_lag1",
    ]
    fs3 = fs2_rsesi + [
        "population_total", "population_65plus", "elderly_ratio",
        "medical_provider_count_lag1q", "clinic_count_lag1q", "pharmacy_count_lag1q",
        "general_hospital_count_lag1q", "medical_providers_per_10000_lag1q",
        "clinics_per_10000_lag1q", "pharmacies_per_10000_lag1q",
        "general_hospitals_per_100000_lag1q",
    ]
    fs4 = fs3 + ["AMUG", "AMUG_lag1", "AMUG_lag2", "AMUG_roll3_mean"]
    return {"FS0": fs0, "FS1": fs1, "FS2-RAW": fs2_raw, "FS2-RSESI": fs2_rsesi, "FS3": fs3, "FS4-AMUG": fs4}


def validate_feature_sets(frame: pd.DataFrame, feature_sets: dict[str, list[str]]) -> None:
    for name, features in feature_sets.items():
        missing = [c for c in features if c not in frame.columns]
        if missing:
            raise RuntimeError(f"{name} missing columns: {missing}")


def fold_masks(frame: pd.DataFrame, fold: dict[str, object]) -> tuple[pd.Series, pd.Series]:
    train = frame["target_R03AK_t1"].notna() & frame["target_month"].le(str(fold["train_end"]))
    year = int(fold["validation_year"])
    valid = frame["target_R03AK_t1"].notna() & frame["target_month"].between(f"{year}-01", f"{year}-12")
    if not train.any():
        raise RuntimeError(f"{fold['fold']} contains no training rows")
    if int(valid.sum()) != 204:
        raise RuntimeError(f"{fold['fold']} validation rows={int(valid.sum())}, expected 204")
    if frame.loc[train, "target_month"].max() >= frame.loc[valid, "target_month"].min():
        raise RuntimeError(f"{fold['fold']} temporal boundary overlap")
    return train, valid


def build_fold_frame(base: pd.DataFrame, fold: dict[str, object]) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.DataFrame]:
    initial_train, _ = fold_masks(base, fold)
    transformed, fit_info = build_novel_features(base, initial_train)
    transformed = add_history_features(transformed)
    transformed = add_lagged_medical_resources(transformed)
    train, valid = fold_masks(transformed, fold)
    return transformed, train, valid, fit_info


def regression_metrics(actual: pd.Series | np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    y = np.asarray(actual, dtype=float)
    p = np.asarray(prediction, dtype=float)
    if y.ndim != 1 or y.shape != p.shape:
        raise ValueError("Actual/prediction must be aligned one-dimensional arrays")
    good = np.isfinite(y) & np.isfinite(p)
    if good.sum() == 0:
        return {"RMSE": np.nan, "MAE": np.nan, "R2": np.nan, "n": 0}
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y[good], p[good]))),
        "MAE": float(mean_absolute_error(y[good], p[good])),
        "R2": float(r2_score(y[good], p[good])),
        "n": int(good.sum()),
    }


def model_parameter_grid(model_name: str) -> list[dict[str, object]]:
    grids = {
        "Ridge": [{"alpha": a} for a in (0.01, 0.1, 1.0, 10.0, 100.0)],
        "ElasticNet": [
            {"alpha": 0.001, "l1_ratio": 0.1}, {"alpha": 0.01, "l1_ratio": 0.5},
            {"alpha": 0.1, "l1_ratio": 0.5}, {"alpha": 0.01, "l1_ratio": 0.9},
        ],
        "CatBoost": [
            {"depth": 4, "learning_rate": 0.05, "iterations": 120, "l2_leaf_reg": 3.0},
            {"depth": 6, "learning_rate": 0.03, "iterations": 180, "l2_leaf_reg": 5.0},
        ],
        "XGBoost": [
            {"max_depth": 3, "learning_rate": 0.05, "n_estimators": 120, "subsample": 0.9, "colsample_bytree": 0.9},
            {"max_depth": 5, "learning_rate": 0.03, "n_estimators": 180, "subsample": 0.9, "colsample_bytree": 0.9},
        ],
        "LightGBM": [
            {"num_leaves": 15, "learning_rate": 0.05, "n_estimators": 120, "max_depth": -1},
            {"num_leaves": 31, "learning_rate": 0.03, "n_estimators": 180, "max_depth": -1},
        ],
    }
    return grids[model_name]


def _preprocessor(features: list[str], *, linear: bool) -> tuple[ColumnTransformer, list[str], list[str]]:
    categorical = [c for c in ("region_id", "month") if c in features]
    numeric = [c for c in features if c not in categorical]
    if linear:
        num_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
        ])
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ])
    else:
        num_pipe = "passthrough"
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
    pre = ColumnTransformer([("numeric", num_pipe, numeric), ("categorical", cat_pipe, categorical)])
    return pre, numeric, categorical


def fit_model(
    model_name: str,
    params: dict[str, object],
    features: list[str],
    train_frame: pd.DataFrame,
    valid_frame: pd.DataFrame,
) -> tuple[object, np.ndarray]:
    x_train = train_frame[features].copy()
    y_train = train_frame["target_R03AK_t1"].astype(float)
    x_valid = valid_frame[features].copy()

    if model_name == "CatBoost":
        from catboost import CatBoostRegressor

        categorical = [c for c in ("region_id", "month") if c in features]
        for column in categorical:
            x_train[column] = x_train[column].astype(str)
            x_valid[column] = x_valid[column].astype(str)
        model = CatBoostRegressor(
            **params, loss_function="RMSE", random_seed=RANDOM_SEED,
            verbose=False, allow_writing_files=False, thread_count=2,
        )
        model.fit(x_train, y_train, cat_features=categorical)
        return model, np.asarray(model.predict(x_valid), dtype=float)

    linear = model_name in {"Ridge", "ElasticNet"}
    pre, _, _ = _preprocessor(features, linear=linear)
    if model_name == "Ridge":
        estimator = Ridge(**params)
    elif model_name == "ElasticNet":
        estimator = ElasticNet(**params, max_iter=20000, random_state=RANDOM_SEED)
    elif model_name == "XGBoost":
        from xgboost import XGBRegressor

        estimator = XGBRegressor(**params, objective="reg:squarederror", random_state=RANDOM_SEED, n_jobs=2, reg_lambda=1.0)
    elif model_name == "LightGBM":
        from lightgbm import LGBMRegressor

        estimator = LGBMRegressor(**params, objective="regression", random_state=RANDOM_SEED, n_jobs=2, verbosity=-1)
    else:
        raise ValueError(model_name)
    model = Pipeline([("preprocessor", pre), ("model", estimator)])
    model.fit(x_train, y_train)
    return model, np.asarray(model.predict(x_valid), dtype=float)


def predict_fitted_model(model_name: str, model: object, features: list[str], frame: pd.DataFrame) -> np.ndarray:
    x = frame[features].copy()
    if model_name == "CatBoost":
        for column in [c for c in ("region_id", "month") if c in features]:
            x[column] = x[column].astype(str)
    return np.asarray(model.predict(x), dtype=float)


def params_json(params: dict[str, object]) -> str:
    return json.dumps(params, sort_keys=True, ensure_ascii=False)


def ensure_output_dirs() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

