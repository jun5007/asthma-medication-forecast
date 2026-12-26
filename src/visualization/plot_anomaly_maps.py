from __future__ import annotations
import matplotlib.pyplot as plt
from visualization_utils import MAPS_DIR, STATUS_COLOR, ensure_dirs, geography_files, read_csv, save_figure, setup_style

def horizontal_metric(summary, col, title, xlabel, path, color="#3B6EA8"):
    d = summary.sort_values(col); fig, ax = plt.subplots(figsize=(9, 7)); ax.barh(d.region, d[col], color=color, alpha=.88)
    ax.set_xlabel(xlabel); ax.set_ylabel(""); ax.set_title(title, loc="left", fontsize=14, fontweight="bold")
    for i, v in enumerate(d[col]): ax.text(v, i, f" {v:.3f}" if isinstance(v, float) else f" {v}", va="center", fontsize=8)
    save_figure(fig, path)

def main():
    setup_style(); ensure_dirs(); df = read_csv(MAPS_DIR / "region_month_monitoring_2025.csv"); rs = read_csv(MAPS_DIR / "region_summary_2025.csv")
    if geography_files(): raise RuntimeError("Boundary data detected; inspect its attribute schema before adding an explicit map join")
    horizontal_metric(rs, "RMSE", "2025년 지역별 모델 RMSE", "RMSE (모델 오차 크기)", MAPS_DIR / "regional_rmse_2025.png")
    horizontal_metric(rs, "total_exceedance_months", "2025년 지역별 90% 예상범위 밖 개월 수", "개월 수", MAPS_DIR / "exceedance_count_90_2025.png", "#8C6BB1")
    tmp = rs.copy(); tmp["outside95"] = tmp.high95_months + tmp.low95_months
    horizontal_metric(tmp, "outside95", "2025년 지역별 95% 예상범위 밖 개월 수", "개월 수", MAPS_DIR / "exceedance_count_95_2025.png", "#D95F0E")
    horizontal_metric(rs, "persistent_exceedance_months", "2025년 지역별 지속적 예상범위 이탈 개월 수", "개월 수", MAPS_DIR / "persistent_exceedance_2025.png", "#238B45")
    for month, name, title in [("2025-02", "figure_2_feb_status_fallback.png", "2025-02 지역별 R03AK 예상범위 이탈 현황"), ("2025-10", "figure_3_oct_residual_fallback.png", "2025-10 전국 지역별 R03AK 잔차")]:
        d = df[df.target_month == month].sort_values("residual"); fig, ax = plt.subplots(figsize=(9, 7)); ax.barh(d.region, d.residual, color=d.status_code.map(STATUS_COLOR)); ax.axvline(0, color="#333333", lw=1)
        ax.set_xlabel("잔차 (실제값 - 예측값)"); ax.set_title(title + "\n경계자료 미사용 대체 시각화", loc="left", fontweight="bold"); save_figure(fig, MAPS_DIR / "publication_figures" / name)
    print("geography_boundaries=0; choropleth maps skipped; fallback charts created")

if __name__ == "__main__": main()
