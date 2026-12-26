from __future__ import annotations
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from clustering_utils import OUT, STRUCTURAL_FEATURES, read_csv, save_csv, standardize, ward_labels

def main():
    clustered = read_csv(OUT / "structural_clusters.csv"); original = clustered.structural_cluster.to_numpy(); k = clustered.structural_cluster.nunique(); rows = []
    for omitted in STRUCTURAL_FEATURES:
        features = [f for f in STRUCTURAL_FEATURES if f != omitted]; x, _ = standardize(clustered, features); labels = ward_labels(x, k)
        rows.append({"omitted_feature": omitted, "remaining_features": len(features), "ARI_vs_full": adjusted_rand_score(original, labels)})
    out = pd.DataFrame(rows).sort_values("ARI_vs_full"); save_csv(out, OUT / "structural_feature_stability.csv"); print(out.to_string(index=False))

if __name__ == "__main__": main()
