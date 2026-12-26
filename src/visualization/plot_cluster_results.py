from __future__ import annotations
import shutil
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pandas.plotting import scatter_matrix
from scipy.cluster.hierarchy import dendrogram, linkage
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from clustering_utils import MONITORING_FEATURES, OUT, ROOT, STRUCTURAL_FEATURES, read_csv, standardize

FIG = OUT / "figures"; SFIG = FIG / "structural"; MFIG = FIG / "monitoring"; PUB = OUT / "publication_figures"
COLORS = ["#4C78A8", "#F58518", "#54A24B", "#E45756"]

def style():
    plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "figure.dpi": 130, "savefig.dpi": 180, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": .22})
    for p in [SFIG, MFIG, PUB]: p.mkdir(parents=True, exist_ok=True)

def save(fig, path): fig.savefig(path, bbox_inches="tight", facecolor="white"); plt.close(fig)

def dendro(df, features, cluster_col, title, path):
    x, _ = standardize(df, features); z = linkage(x, method="ward", metric="euclidean")
    fig, ax = plt.subplots(figsize=(11, 6.8)); dendrogram(z, labels=df.region.tolist(), leaf_rotation=45, leaf_font_size=9, color_threshold=None, ax=ax)
    ax.set_ylabel("Ward 거리"); ax.set_xlabel("시도"); ax.set_title(title, loc="left", fontsize=15, fontweight="bold"); save(fig, path)

def profile_heatmap(profiles, features, cluster_col, label_col, title, path):
    zcols = [f"z_{f}" for f in features]; mat = profiles.set_index(cluster_col)[zcols]
    lim = max(abs(mat.to_numpy()).max(), .5); fig, ax = plt.subplots(figsize=(12, 4.8)); im = ax.imshow(mat.to_numpy(), cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(len(features)), features, rotation=35, ha="right"); ylabels = [f"C{int(i)} · {profiles.loc[profiles[cluster_col]==i,label_col].iloc[0]}" for i in mat.index]; ax.set_yticks(range(len(mat)), ylabels)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]): ax.text(j, i, f"{mat.iloc[i,j]:.2f}", ha="center", va="center", fontsize=8, color="white" if abs(mat.iloc[i,j]) > lim*.55 else "black")
    cb=fig.colorbar(im, ax=ax, shrink=.8); cb.set_label("전체 17개 시도 대비 표준화 평균(z)"); ax.set_title(title, loc="left", fontsize=15, fontweight="bold"); ax.grid(False); fig.tight_layout(); save(fig,path)

def members(df, cluster_col, label_col, title, path):
    groups = list(df.groupby([cluster_col,label_col], sort=True)); fig, axes = plt.subplots(len(groups), 1, figsize=(11, 2.1*len(groups)+1.2), squeeze=False)
    for ax, ((cid,label), g) in zip(axes[:,0], groups):
        ax.barh(range(len(g)), [1]*len(g), color=COLORS[(int(cid)-1)%len(COLORS)], alpha=.82); ax.set_yticks(range(len(g)), g.region); ax.set_xlim(0,1); ax.set_xticks([]); ax.set_title(f"Cluster {cid}: {label} (n={len(g)})", loc="left", fontsize=10, fontweight="bold"); ax.grid(False)
    fig.suptitle(title, x=.08, ha="left", fontsize=15, fontweight="bold"); fig.tight_layout(rect=[0,0,1,.95]); save(fig,path)

def pca_plot(df, cluster_col, label_col, title, path):
    fig, ax = plt.subplots(figsize=(9,7))
    for (cid,label), g in df.groupby([cluster_col,label_col], sort=True): ax.scatter(g.PCA1,g.PCA2,s=85,color=COLORS[(int(cid)-1)%len(COLORS)],label=f"C{cid} {label}")
    for _, r in df.iterrows(): ax.annotate(r.region,(r.PCA1,r.PCA2),xytext=(4,4),textcoords="offset points",fontsize=8)
    ax.axhline(0,color="#777",lw=.7); ax.axvline(0,color="#777",lw=.7); ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.set_title(title,loc="left",fontsize=15,fontweight="bold"); ax.legend(fontsize=8); save(fig,path)

def main():
    style(); s=read_csv(OUT/"structural_clusters.csv"); sp=read_csv(OUT/"structural_cluster_profiles.csv"); m=read_csv(OUT/"monitoring_clusters_2025.csv"); mp=read_csv(OUT/"monitoring_cluster_profiles_2025.csv")
    dendro(s,STRUCTURAL_FEATURES,"structural_cluster","2018~2025 장기 구조적 시도 유사성: Ward dendrogram",SFIG/"structural_dendrogram.png")
    profile_heatmap(sp,STRUCTURAL_FEATURES,"structural_cluster","cluster_label","Structural cluster profile",SFIG/"structural_cluster_profile_heatmap.png")
    members(s,"structural_cluster","structural_label","Structural cluster 지역 구성",SFIG/"structural_cluster_members.png")
    counts=s.groupby(["structural_cluster","structural_label"]).size().reset_index(name="n"); fig,ax=plt.subplots(figsize=(8,4.8)); ax.bar([f"C{x}" for x in counts.structural_cluster],counts.n,color=COLORS[:len(counts)]); [ax.text(i,v+.08,str(v),ha="center") for i,v in enumerate(counts.n)]; ax.set_ylabel("지역 수"); ax.set_title("Structural cluster 크기",loc="left",fontweight="bold"); save(fig,SFIG/"structural_cluster_sizes.png")
    core=["mean_R03AK_per_1000","cv_R03AK_per_1000","R03AK_trend_slope","mean_J45_per_1000"]; axes=scatter_matrix(s[core],figsize=(11,11),diagonal="hist",color=[COLORS[int(c)-1] for c in s.structural_cluster],alpha=.8); fig=axes[0,0].figure; fig.suptitle("Structural 핵심 변수 scatter matrix",y=.995,fontweight="bold"); save(fig,SFIG/"structural_feature_scatter_matrix.png")
    pca_plot(s,"structural_cluster","structural_label","Structural clusters: PCA 2D 시각화",SFIG/"structural_pca_2d.png")
    dendro(m,MONITORING_FEATURES,"monitoring_cluster","2025 예측·이탈 패턴: Ward dendrogram",MFIG/"monitoring_dendrogram.png")
    profile_heatmap(mp,MONITORING_FEATURES,"monitoring_cluster","cluster_label","Monitoring cluster profile",MFIG/"monitoring_cluster_profile_heatmap.png")
    members(m,"monitoring_cluster","monitoring_label","Monitoring cluster 지역 구성",MFIG/"monitoring_cluster_members.png")
    pca_plot(m,"monitoring_cluster","monitoring_label","Monitoring clusters: PCA 2D 시각화",MFIG/"monitoring_pca_2d.png")
    cross=read_csv(OUT/"cluster_cross_table.csv").set_index("structural_cluster"); fig,ax=plt.subplots(figsize=(7,5.5)); im=ax.imshow(cross.to_numpy(),cmap="Blues"); ax.set_xticks(range(len(cross.columns)),[f"M{x}" for x in cross.columns]); ax.set_yticks(range(len(cross.index)),[f"S{int(x)}" for x in cross.index]);
    for i in range(cross.shape[0]):
        for j in range(cross.shape[1]): ax.text(j,i,int(cross.iloc[i,j]),ha="center",va="center",fontsize=12)
    ax.set_xlabel("Monitoring cluster"); ax.set_ylabel("Structural cluster"); ax.set_title("Structural × Monitoring cluster 비교",loc="left",fontweight="bold"); ax.grid(False); fig.colorbar(im,ax=ax,label="지역 수"); save(fig,OUT/"structural_vs_monitoring_heatmap.png")
    for src,name in [(SFIG/"structural_dendrogram.png","figure_1_structural_dendrogram.png"),(SFIG/"structural_cluster_profile_heatmap.png","figure_2_structural_profile_heatmap.png"),(MFIG/"monitoring_cluster_profile_heatmap.png","figure_3_monitoring_profile_heatmap.png"),(OUT/"structural_vs_monitoring_heatmap.png","figure_4_structural_vs_monitoring.png")]: shutil.copy2(src,PUB/name)

if __name__=="__main__": main()
