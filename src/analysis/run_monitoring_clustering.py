from __future__ import annotations
import json
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from clustering_utils import (MONITORING_FEATURES, OUT, add_z_columns, evaluate_k, kmeans_labels,
                              profile_table, read_csv, save_csv, save_json, select_k, standardize, ward_labels)

DESCRIPTORS = {
    "RMSE": ("오차 크기 높음", "오차 크기 낮음"), "bias": ("높은 방향 편향", "낮은 방향 편향"),
    "exceedance_rate_90": ("이탈 빈도 높음", "이탈 빈도 낮음"),
    "signed_exceedance_balance": ("높은 방향 이탈", "낮은 방향 이탈"),
    "max_absolute_residual": ("최대오차 큼", "최대오차 작음"),
    "persistent_exceedance_months": ("지속 이탈 관찰", "지속 이탈 없음"),
}

def remap_by_rmse(labels, df):
    means = pd.DataFrame({"label": labels, "v": df.RMSE}).groupby("label").v.mean().sort_values()
    mapping = {old: i + 1 for i, old in enumerate(means.index)}; return np.array([mapping[x] for x in labels])

def make_labels(profiles):
    persistent_id = int(profiles.sort_values("persistent_exceedance_months", ascending=False).iloc[0].monitoring_cluster)
    remaining = profiles[profiles.monitoring_cluster != persistent_id]
    large_error_id = int(remaining.sort_values(["RMSE", "exceedance_rate_90"], ascending=False).iloc[0].monitoring_cluster)
    labels = {persistent_id: "지속 저방향 이탈형", large_error_id: "큰 오차·높은 이탈빈도형"}
    for cid in profiles.monitoring_cluster.astype(int):
        labels.setdefault(cid, "대체로 안정형")
    return labels

def main():
    df = read_csv(OUT / "monitoring_region_features_2025.csv"); x, _ = standardize(df, MONITORING_FEATURES)
    metrics = evaluate_k(x); chosen_k = select_k(metrics); metrics["selected"] = metrics.k.eq(chosen_k); save_csv(metrics, OUT / "monitoring_k_evaluation.csv")
    h = remap_by_rmse(ward_labels(x, chosen_k), df); km = kmeans_labels(x, chosen_k); km_ari = adjusted_rand_score(h, km)
    out = add_z_columns(df, MONITORING_FEATURES, x); out["monitoring_cluster"] = h
    profiles = profile_table(out, "monitoring_cluster", MONITORING_FEATURES, ["mean_RSESI_2025", "mean_AMUG_2025"])
    label_map = make_labels(profiles); out["monitoring_label"] = out.monitoring_cluster.map(label_map); profiles["cluster_label"] = profiles.monitoring_cluster.map(label_map)
    pca = PCA(n_components=2).fit(x); coords = pca.transform(x); out["PCA1"] = coords[:, 0]; out["PCA2"] = coords[:, 1]; out["kmeans_cluster"] = km
    save_csv(out.sort_values(["monitoring_cluster", "region_id"]), OUT / "monitoring_clusters_2025.csv"); save_csv(profiles, OUT / "monitoring_cluster_profiles_2025.csv")
    save_json({"selected_k": chosen_k, "kmeans_ari": km_ari, "pca1_explained_variance": pca.explained_variance_ratio_[0], "pca2_explained_variance": pca.explained_variance_ratio_[1]}, OUT / "monitoring_clustering_metadata.json")

    structural = read_csv(OUT / "structural_clusters.csv")[["region_id", "region", "structural_cluster", "structural_label"]]
    compare = structural.merge(out[["region_id", "monitoring_cluster", "monitoring_label", "RMSE", "bias", "exceedance_rate_90"]], on="region_id", validate="one_to_one")
    compare = compare.rename(columns={"RMSE": "2025_RMSE", "bias": "2025_bias", "exceedance_rate_90": "2025_exceedance_rate"})
    save_csv(compare, OUT / "structural_vs_monitoring.csv")
    cross = pd.crosstab(compare.structural_cluster, compare.monitoring_cluster).reset_index(); save_csv(cross, OUT / "cluster_cross_table.csv")
    sm_ari = adjusted_rand_score(compare.structural_cluster, compare.monitoring_cluster)
    meta = json.loads((OUT / "monitoring_clustering_metadata.json").read_text(encoding="utf-8")); meta["structural_monitoring_ari"] = sm_ari; save_json(meta, OUT / "monitoring_clustering_metadata.json")
    dashboard = []
    merged = compare.merge(read_csv(OUT / "structural_region_features.csv")[["region_id", "mean_R03AK_per_1000", "R03AK_trend_slope", "mean_J45_per_1000", "mean_elderly_ratio"]], on="region_id")
    for _, r in merged.iterrows():
        dashboard.append({"region_id": r.region_id, "region": r.region, "structural_cluster": int(r.structural_cluster), "structural_label": r.structural_label, "monitoring_cluster": int(r.monitoring_cluster), "monitoring_label": r.monitoring_label, "key_features": {"mean_R03AK_per_1000": r.mean_R03AK_per_1000, "R03AK_trend_slope": r.R03AK_trend_slope, "mean_J45_per_1000": r.mean_J45_per_1000, "mean_elderly_ratio": r.mean_elderly_ratio, "RMSE_2025": r["2025_RMSE"], "bias_2025": r["2025_bias"], "exceedance_rate_2025": r["2025_exceedance_rate"]}})
    save_json({"metadata": {"scope": "exploratory post-hoc regional typology", "regions": 17}, "regions": dashboard}, OUT / "dashboard_region_clusters.json")
    print("MONITORING k", chosen_k, "KMeans ARI", round(km_ari, 4), "Structural-Monitoring ARI", round(sm_ari, 4)); print(metrics.to_string(index=False)); print(out.groupby(["monitoring_cluster", "monitoring_label"]).region.apply(list).to_string())

if __name__ == "__main__": main()

