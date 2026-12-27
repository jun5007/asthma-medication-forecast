"""Clean-environment dependency and tiny synthetic model smoke test (not a benchmark)."""
from pathlib import Path
import importlib
import sys

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from models.modeling_utils import fit_model


def main():
    for name in ("pandas", "numpy", "sklearn", "statsmodels", "catboost", "xgboost",
                 "lightgbm", "matplotlib", "seaborn", "scipy", "joblib", "dotenv",
                 "requests", "openpyxl", "lxml"):
        importlib.import_module(name)
    rng = np.random.default_rng(42)
    n = 72
    x = np.arange(n, dtype=float)
    frame = pd.DataFrame({"region_id": ["A", "B"] * (n//2), "month": np.arange(n)%12+1,
                          "R03AK_current": x/10+2, "target_R03AK_t1": x/10+2.1+rng.normal(0, .1, n)})
    features = ["region_id", "month", "R03AK_current"]
    configs = {"Ridge": {"alpha": 1.0}, "ElasticNet": {"alpha": .01, "l1_ratio": .5},
               "CatBoost": {"iterations": 5, "depth": 2}, "XGBoost": {"n_estimators": 5, "max_depth": 2},
               "LightGBM": {"n_estimators": 5, "num_leaves": 7}}
    for name, params in configs.items():
        _, predictions = fit_model(name, params, features, frame.iloc[:60], frame.iloc[60:])
        if len(predictions) != 12 or not np.isfinite(predictions).all():
            raise RuntimeError(f"{name}: invalid synthetic predictions")
        print(f"{name}: synthetic fit/predict passed")
    result = SARIMAX(frame["target_R03AK_t1"].iloc[:60], order=(1, 0, 0), trend="c").fit(disp=False)
    forecast = result.forecast(12)
    if len(forecast) != 12 or not np.isfinite(forecast).all():
        raise RuntimeError("SARIMAX: invalid synthetic predictions")
    print("SARIMAX: synthetic fit/predict passed")


if __name__ == "__main__":
    main()
