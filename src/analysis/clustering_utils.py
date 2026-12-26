from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "clustering"
RANDOM_STATE = 42

STRUCTURAL_FEATURES = [
    "mean_R03AK_per_1000", "cv_R03AK_per_1000", "R03AK_trend_slope",
    "R03AK_seasonal_amplitude", "mean_J45_per_1000", "mean_elderly_ratio",
    "mean_clinics_per_10000", "mean_pm25",
]
MONITORING_FEATURES = ["RMSE", "bias", "exceedance_rate_90", "signed_exceedance_balance",
                       "max_absolute_residual", "persistent_exceedance_months"]

def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig")

def save_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True); df.to_csv(path, index=False, encoding="utf-8-sig")

def standardize(df: pd.DataFrame, features: list[str]):
    scaler = StandardScaler(); x = scaler.fit_transform(df[features]); return x, scaler

def ward_labels(x: np.ndarray, k: int) -> np.ndarray:
    return AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(x) + 1

def kmeans_labels(x: np.ndarray, k: int) -> np.ndarray:
    return KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=100).fit_predict(x) + 1

def evaluate_k(x: np.ndarray) -> pd.DataFrame:
    rows = []
    for k in [2, 3, 4]:
        labels = ward_labels(x, k); counts = pd.Series(labels).value_counts()
        rows.append({"k": k, "silhouette": silhouette_score(x, labels),
                     "calinski_harabasz": calinski_harabasz_score(x, labels),
                     "davies_bouldin": davies_bouldin_score(x, labels),
                     "min_cluster_size": int(counts.min()), "max_cluster_size": int(counts.max()),
                     "has_singleton": bool((counts == 1).any())})
    return pd.DataFrame(rows)

def select_k(metrics: pd.DataFrame) -> int:
    eligible = metrics.loc[~metrics.has_singleton].copy()
    if eligible.empty: eligible = metrics.copy()
    return int(eligible.sort_values(["silhouette", "calinski_harabasz"], ascending=False).iloc[0].k)

def add_z_columns(df: pd.DataFrame, features: list[str], x: np.ndarray) -> pd.DataFrame:
    out = df.copy()
    for i, f in enumerate(features): out[f"z_{f}"] = x[:, i]
    return out

def profile_table(clustered: pd.DataFrame, cluster_col: str, features: list[str], supplementary: list[str]) -> pd.DataFrame:
    zcols = [f"z_{f}" for f in features]
    agg = clustered.groupby(cluster_col)[features + zcols + supplementary].mean().reset_index()
    sizes = clustered.groupby(cluster_col).size().rename("cluster_size").reset_index()
    return sizes.merge(agg, on=cluster_col)

def save_json(data, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")

