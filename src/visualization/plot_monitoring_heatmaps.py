from __future__ import annotations
import shutil
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap, TwoSlopeNorm
from visualization_utils import MAPS_DIR, ROOT, STATUS_COLOR, STATUS_VALUE, ensure_dirs, month_labels, read_csv, save_figure, setup_style

def heatmap(df, value, title, cbar_label, path, cmap, norm=None, annotate=False, cbar_ticks=None, cbar_ticklabels=None):
    order = read_csv(ROOT / "config" / "region_master_sido.csv").region_name.tolist()
    p = df.pivot(index="region", columns="target_month", values=value).reindex(order)
    fig, ax = plt.subplots(figsize=(13, 8.2)); im = ax.imshow(p.to_numpy(), aspect="auto", cmap=cmap, norm=norm)
    ax.set_xticks(range(len(p.columns)), month_labels(p.columns)); ax.set_yticks(range(len(p.index)), p.index)
    ax.set_xlabel("2025년 월"); ax.set_ylabel("시도"); ax.set_title(title, loc="left", fontsize=15, fontweight="bold", pad=14); ax.grid(False)
    cb = fig.colorbar(im, ax=ax, shrink=.82, pad=.02); cb.set_label(cbar_label)
    if cbar_ticks is not None: cb.set_ticks(cbar_ticks)
    if cbar_ticklabels is not None: cb.set_ticklabels(cbar_ticklabels)
    if annotate:
        vmax = np.nanmax(abs(p.to_numpy()))
        for i in range(p.shape[0]):
            for j in range(p.shape[1]):
                ax.text(j, i, f"{p.iloc[i, j]:.2f}", ha="center", va="center", fontsize=6, color="white" if abs(p.iloc[i, j]) > vmax * .55 else "black")
    fig.tight_layout(); save_figure(fig, path)

def main():
    setup_style(); ensure_dirs(); df = read_csv(MAPS_DIR / "region_month_monitoring_2025.csv"); df["status_value"] = df.status_code.map(STATUS_VALUE)
    status_cmap = ListedColormap([STATUS_COLOR[x] for x in ["LOW_95", "LOW_90", "NORMAL", "HIGH_90", "HIGH_95"]]); status_norm = BoundaryNorm([-2.5, -1.5, -.5, .5, 1.5, 2.5], status_cmap.N)
    heatmap(df, "status_value", "2025년 지역·월별 R03AK 예상범위 이탈 상태", "상태 분류", MAPS_DIR / "region_month_status_heatmap.png", status_cmap, status_norm, False,
            [-2, -1, 0, 1, 2], ["LOW_95", "LOW_90", "NORMAL", "HIGH_90", "HIGH_95"])
    lim = max(abs(df.residual.min()), abs(df.residual.max()))
    heatmap(df, "residual", "2025년 지역·월별 R03AK 잔차", "실제값 - 예측값", MAPS_DIR / "residual_heatmap_2025.png", "RdBu_r", TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim), True)
    heatmap(df, "absolute_residual", "2025년 지역·월별 R03AK 절대오차", "|실제값 - 예측값|", MAPS_DIR / "absolute_error_heatmap_2025.png", "YlOrRd", None, True)
    shutil.copy2(MAPS_DIR / "region_month_status_heatmap.png", MAPS_DIR / "publication_figures" / "figure_1_region_month_status_heatmap.png")

if __name__ == "__main__": main()
