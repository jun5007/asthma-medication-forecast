from __future__ import annotations
import shutil
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from visualization_utils import MAPS_DIR, ROOT, ensure_dirs, read_csv, save_figure, setup_style

def region_case(region_id, title, highlights, output, publication_name=None):
    monitor = read_csv(MAPS_DIR / "region_month_monitoring_2025.csv"); d25 = monitor[monitor.region_id == region_id].copy(); d25["date"] = pd.to_datetime(d25.target_month)
    model = read_csv(ROOT / "data" / "processed" / "national_j45_modeling_base_v2_novel_features.csv")
    ctx = model[(model.region_id == region_id) & model.target_month.astype(str).between("2024-08", "2025-12")].copy(); ctx["date"] = pd.to_datetime(ctx.target_month)
    cal = read_csv(ROOT / "outputs" / "modeling" / "calibration_2024_predictions.csv")
    cal = cal[(cal.region_id == region_id) & cal.target_month.astype(str).between("2024-08", "2024-12")].copy(); cal["date"] = pd.to_datetime(cal.target_month)
    combined = pd.concat([cal[["date", "actual", "prediction"]], d25[["date", "actual", "prediction"]]], ignore_index=True).sort_values("date")
    fig, axes = plt.subplots(3, 1, figsize=(11, 10), gridspec_kw={"height_ratios": [1.1, 1.1, 1]})
    ax = axes[0]; ax.plot(combined.date, combined.actual, marker="o", label="실제 R03AK", color="#1F4E79"); ax.plot(combined.date, combined.prediction, marker="s", label="예측", color="#D97706")
    ax.set_ylabel("R03AK 사용량 지표"); ax.legend(ncol=2); ax.set_title("Panel A  실제값과 동결 Ridge 예측", loc="left", fontsize=10, fontweight="bold")
    ax = axes[1]; ax.fill_between(d25.date, d25.lower_95, d25.upper_95, color="#BFD7EA", alpha=.45, label="95% 기준"); ax.fill_between(d25.date, d25.lower_90, d25.upper_90, color="#6BAED6", alpha=.35, label="90% 기준")
    ax.plot(d25.date, d25.actual, marker="o", color="#1F4E79", label="실제"); ax.plot(d25.date, d25.prediction, linestyle="--", color="#D97706", label="예측")
    for m in highlights: ax.axvspan(pd.Timestamp(m) - pd.Timedelta(days=13), pd.Timestamp(m) + pd.Timedelta(days=13), color="#F59E0B", alpha=.18)
    ax.set_ylabel("R03AK 사용량 지표"); ax.legend(ncol=4, fontsize=8); ax.text(0, 1.02, "Panel B  2025 고정 conformal 모니터링 기준", transform=ax.transAxes, fontsize=10, fontweight="bold")
    ax = axes[2]; ax.plot(ctx.date, ctx.RSESI_total, marker="o", label="RSESI_total"); ax.plot(ctx.date, ctx.AMUG, marker="s", label="AMUG"); ax.plot(ctx.date, ctx.J45_current, marker="^", label="J45_current")
    ax.axhline(0, color="#555555", lw=.8); ax.set_ylabel("보조 지표값"); ax.legend(ncol=3, fontsize=8); ax.text(0, 1.02, "Panel C  환경·상병 맥락 지표 (인과 해석 아님)", transform=ax.transAxes, fontsize=10, fontweight="bold")
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2)); ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m")); plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.suptitle(title, x=.08, y=.995, ha="left", fontsize=15, fontweight="bold"); fig.tight_layout(rect=[0, 0, 1, .965]); save_figure(fig, output)
    if publication_name: shutil.copy2(output, MAPS_DIR / "publication_figures" / publication_name)

def national_october():
    d = read_csv(MAPS_DIR / "region_month_monitoring_2025.csv"); d = d[d.target_month == "2025-10"].sort_values("residual"); y = np.arange(len(d))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 7), gridspec_kw={"width_ratios": [1.35, 1]})
    ax1.hlines(y, d.actual, d.prediction, color="#A0A0A0", lw=2); ax1.scatter(d.actual, y, label="실제", color="#1F4E79", s=45); ax1.scatter(d.prediction, y, label="예측", color="#D97706", s=45)
    ax1.set_yticks(y, d.region); ax1.set_xlabel("R03AK 사용량 지표"); ax1.legend(); ax1.set_title("실제값과 예측값", loc="left", fontweight="bold")
    ax2.barh(y, d.residual, color=np.where(d.residual >= 0, "#B2182B", "#2166AC")); ax2.axvline(0, color="#333", lw=1); ax2.set_yticks(y, []); ax2.set_xlabel("잔차 (실제값 - 예측값)"); ax2.set_title("지역별 잔차", loc="left", fontweight="bold")
    fig.suptitle("2025-10 전국적으로 같은 방향으로 벗어난 모델 오차", x=.02, ha="left", fontsize=15, fontweight="bold"); fig.text(.02, .01, "17개 시도 중 16개가 90% 예상범위 밖. 원인을 단정하지 않는 사후 모니터링 결과.", fontsize=9); fig.tight_layout(rect=[0, .04, 1, .95])
    save_figure(fig, MAPS_DIR / "cases" / "national_2025_10_shift.png")

def region_charts():
    d = read_csv(MAPS_DIR / "region_month_monitoring_2025.csv")
    for rid, g in d.groupby("region_id", sort=False):
        g = g.sort_values("target_month").copy(); x = pd.to_datetime(g.target_month); fig, ax = plt.subplots(figsize=(9, 4.6))
        ax.fill_between(x, g.lower_90, g.upper_90, color="#9ECAE1", alpha=.35, label="90% 기준"); ax.plot(x, g.actual, marker="o", color="#1F4E79", label="실제"); ax.plot(x, g.prediction, marker="s", linestyle="--", color="#D97706", label="예측")
        ax.set_title(f"{g.region.iloc[0]} 2025년 R03AK 모니터링", loc="left", fontweight="bold"); ax.set_ylabel("R03AK 사용량 지표"); ax.set_xlabel("2025년 월"); ax.legend(ncol=3, fontsize=8)
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1)); ax.xaxis.set_major_formatter(mdates.DateFormatter("%m월")); save_figure(fig, MAPS_DIR / "regions" / f"{rid}_2025.png")

def main():
    setup_style(); ensure_dirs()
    region_case("KR-30", "예상범위를 초과한 높은 R03AK 사용패턴 사례: 대전 2025-02", ["2025-02"], MAPS_DIR / "cases" / "daejeon_2025_02.png", "figure_4_daejeon_high_case.png")
    region_case("KR-36", "지속적인 낮은 방향의 예상범위 이탈 사례: 세종 2025-09~11", ["2025-09", "2025-10", "2025-11"], MAPS_DIR / "cases" / "sejong_2025_low_sequence.png", "figure_5_sejong_persistent_low_case.png")
    region_case("KR-47", "지속적인 낮은 방향의 예상범위 이탈 사례: 경북 2025-10~11", ["2025-10", "2025-11"], MAPS_DIR / "cases" / "gyeongbuk_2025_low_sequence.png")
    national_october(); region_charts()

if __name__ == "__main__": main()
