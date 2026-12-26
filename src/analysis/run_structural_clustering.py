from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from clustering_utils import (OUT, STRUCTURAL_FEATURES, add_z_columns, evaluate_k, kmeans_labels,
                              profile_table, read_csv, save_csv, select_k, standardize, ward_labels)

DESCRIPTORS = {
    "mean_R03AK_per_1000": ("높은 사용수준", "낮은 사용수준"),
    "cv_R03AK_per_1000": ("변동성 높음", "변동성 낮음"),
    "R03AK_trend_slope": ("증가세 큼", "증가세 작음"),
    "R03AK_seasonal_amplitude": ("계절진폭 큼", "계절진폭 작음"),
    "mean_J45_per_1000": ("J45 의료이용 높음", "J45 의료이용 낮음"),
    "mean_elderly_ratio": ("고령화율 높음", "고령화율 낮음"),
    "mean_clinics_per_10000": ("의원밀도 높음", "의원밀도 낮음"),
    "mean_pm25": ("PM2.5 높음", "PM2.5 낮음"),
}

def remap_by_feature(labels, df, feature):
    means = pd.DataFrame({"label": labels, "v": df[feature]}).groupby("label").v.mean().sort_values()
    mapping = {old: i + 1 for i, old in enumerate(means.index)}
    return np.array([mapping[x] for x in labels])

def cluster_labels(profiles):
    labels = {}
    for _, row in profiles.iterrows():
        scores = sorted(((abs(row[f"z_{f}"]), f, row[f"z_{f}"]) for f in STRUCTURAL_FEATURES), reverse=True)
        _, feature, z = scores[0]; phrase = DESCRIPTORS[feature][0 if z >= 0 else 1]
        labels[int(row.structural_cluster)] = phrase + "형"
    return labels

def main():
    df = read_csv(OUT / "structural_region_features.csv"); x, _ = standardize(df, STRUCTURAL_FEATURES)
    metrics = evaluate_k(x); chosen_k = select_k(metrics); metrics["selected"] = metrics.k.eq(chosen_k)
    save_csv(metrics, OUT / "structural_k_evaluation.csv")
    h = remap_by_feature(ward_labels(x, chosen_k), df, "mean_R03AK_per_1000")
    km = kmeans_labels(x, chosen_k); km_ari = adjusted_rand_score(h, km)
    out = add_z_columns(df, STRUCTURAL_FEATURES, x); out["structural_cluster"] = h
    supplementary = ["mean_RSESI", "mean_AMUG"]
    profiles = profile_table(out, "structural_cluster", STRUCTURAL_FEATURES, supplementary)
    label_map = cluster_labels(profiles); out["structural_label"] = out.structural_cluster.map(label_map)
    profiles["cluster_label"] = profiles.structural_cluster.map(label_map)
    pca = PCA(n_components=2).fit(x); coords = pca.transform(x); out["PCA1"] = coords[:, 0]; out["PCA2"] = coords[:, 1]
    out["kmeans_cluster"] = km
    save_csv(out.sort_values(["structural_cluster", "region_id"]), OUT / "structural_clusters.csv")
    save_csv(profiles, OUT / "structural_cluster_profiles.csv")
    pd.DataFrame([{"selected_k": chosen_k, "kmeans_ari": km_ari,
                   "pca1_explained_variance": pca.explained_variance_ratio_[0],
                   "pca2_explained_variance": pca.explained_variance_ratio_[1]}]).to_json(OUT / "structural_clustering_metadata.json", orient="records", force_ascii=False, indent=2)
    print("STRUCTURAL k", chosen_k, "KMeans ARI", round(km_ari, 4), "PCA", pca.explained_variance_ratio_[:2])
    print(metrics.to_string(index=False)); print(out.groupby(["structural_cluster", "structural_label"]).region.apply(list).to_string())

if __name__ == "__main__": main()

