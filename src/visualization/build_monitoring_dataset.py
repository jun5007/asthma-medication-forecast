from __future__ import annotations
import numpy as np
import pandas as pd
from visualization_utils import MAPS_DIR, ROOT, STATUS_LABEL, add_persistence, classify_status, ensure_dirs, geography_files, read_csv, save_csv

def main() -> None:
    ensure_dirs()
    pred = read_csv(ROOT / "outputs" / "final_test" / "final_test_2025_predictions.csv")
    master = read_csv(ROOT / "config" / "region_master_sido.csv")
    if len(pred) != 204 or pred[["region_id", "target_month"]].duplicated().any(): raise ValueError("Frozen predictions must contain 204 unique region-month rows")
    if pred.region_id.nunique() != 17 or pred.target_month.nunique() != 12: raise ValueError("Expected 17 regions and 12 months")
    pred["region"] = pred.region_id.map(master.set_index("region_id").region_name)
    if pred.region.isna().any(): raise ValueError("Region mapping failed")
    features = ["R03AK_current", "J45_current", "RSESI_total", "RSESI_pollution", "RSESI_weather", "AMUG"]
    model = read_csv(ROOT / "data" / "processed" / "national_j45_modeling_base_v2_novel_features.csv")
    model = model.loc[model.target_month.astype(str).str.startswith("2025"), ["region_id", "target_month"] + features].drop_duplicates(["region_id", "target_month"])
    if len(model) != 204: raise ValueError(f"Expected 204 feature rows, found {len(model)}")
    out = pred.merge(model, on=["region_id", "target_month"], how="left", validate="one_to_one")
    if out[features].isna().any().any(): raise ValueError("Monitoring context merge produced missing values")
    out = out.rename(columns={"lower_90_raw": "lower_90", "upper_90_raw": "upper_90", "lower_95_raw": "lower_95", "upper_95_raw": "upper_95"})
    out["status_code"] = out.apply(classify_status, axis=1); out["status_label"] = out.status_code.map(STATUS_LABEL)
    if not ((out.status_code == "NORMAL").to_numpy() == out.covered_90.astype(bool).to_numpy()).all(): raise ValueError("Derived 90% status conflicts with frozen covered_90")
    if not ((~out.status_code.isin(["HIGH_95", "LOW_95"])).to_numpy() == out.covered_95.astype(bool).to_numpy()).all(): raise ValueError("Derived 95% status conflicts with frozen covered_95")
    out = add_persistence(out)
    keep = ["region_id", "region", "target_month", "actual", "prediction", "residual", "absolute_residual", "lower_90", "upper_90", "lower_95", "upper_95", "status_code", "status_label", "exceedance_score_90", "exceedance_score_95", "consecutive_direction", "persistent_flag", "consecutive_length"] + features
    out = out[keep].sort_values(["region_id", "target_month"]).reset_index(drop=True); save_csv(out, MAPS_DIR / "region_month_monitoring_2025.csv")
    rows = []
    for (rid, region), g in out.groupby(["region_id", "region"], sort=False):
        rows.append({"region_id": rid, "region": region, "mean_actual": g.actual.mean(), "mean_prediction": g.prediction.mean(), "RMSE": np.sqrt(np.mean(g.residual ** 2)), "MAE": g.absolute_residual.mean(), "bias": g.residual.mean(), "normal_months": (g.status_code == "NORMAL").sum(), "high90_months": (g.status_code == "HIGH_90").sum(), "high95_months": (g.status_code == "HIGH_95").sum(), "low90_months": (g.status_code == "LOW_90").sum(), "low95_months": (g.status_code == "LOW_95").sum(), "total_exceedance_months": (g.status_code != "NORMAL").sum(), "persistent_exceedance_months": g.persistent_flag.sum(), "max_positive_residual": g.residual.max(), "max_negative_residual": g.residual.min(), "mean_RSESI": g.RSESI_total.mean(), "mean_AMUG": g.AMUG.mean()})
    save_csv(pd.DataFrame(rows), MAPS_DIR / "region_summary_2025.csv")
    rows = []; text_rows = []
    for month, g in out.groupby("target_month", sort=True):
        high = g.status_code.str.startswith("HIGH"); low = g.status_code.str.startswith("LOW"); outside95 = g.status_code.isin(["HIGH_95", "LOW_95"])
        rows.append({"target_month": month, "national_actual_mean": g.actual.mean(), "national_prediction_mean": g.prediction.mean(), "RMSE": np.sqrt(np.mean(g.residual ** 2)), "MAE": g.absolute_residual.mean(), "bias": g.residual.mean(), "normal_regions": (g.status_code == "NORMAL").sum(), "high_regions": high.sum(), "low_regions": low.sum(), "outside90_regions": (g.status_code != "NORMAL").sum(), "outside95_regions": outside95.sum(), "mean_RSESI": g.RSESI_total.mean(), "mean_AMUG": g.AMUG.mean()})
        hi = g.loc[g.residual.idxmax()]; lo = g.loc[g.residual.idxmin()]
        text_rows.append({"target_month": month, "normal_count": (g.status_code == "NORMAL").sum(), "high_count": high.sum(), "low_count": low.sum(), "outside90_count": (g.status_code != "NORMAL").sum(), "outside95_count": outside95.sum(), "highest_positive_region": hi.region, "highest_positive_residual": hi.residual, "largest_negative_region": lo.region, "largest_negative_residual": lo.residual, "summary_text": f"{month[:4]}년 {int(month[5:7])}월에는 17개 시도 중 {int((g.status_code != 'NORMAL').sum())}개 지역이 90% 예상범위를 벗어났다. 가장 큰 양의 이탈은 {hi.region}, 가장 큰 음의 이탈은 {lo.region}에서 관찰됐다."})
    month_summary = pd.DataFrame(rows); save_csv(month_summary, MAPS_DIR / "month_summary_2025.csv"); save_csv(pd.DataFrame(text_rows), MAPS_DIR / "monthly_monitoring_summary.csv")
    if int(month_summary.loc[month_summary.target_month == "2025-10", "outside90_regions"].iloc[0]) != 16: raise ValueError("2025-10 outside90 count no longer equals frozen result 16")
    if not geography_files():
        doc = ROOT / "docs" / "geography_data_required.md"; doc.parent.mkdir(parents=True, exist_ok=True)
        doc.write_text("""# 전국 시도 경계자료 필요 조건\n\n현재 프로젝트 내부에는 지도 제작에 사용할 경계자료가 없습니다. 인터넷 다운로드나 API 호출 없이 분석을 진행했으며, 지도 대신 동일 정보를 heatmap과 지역별 그래프로 제공합니다.\n\n## 최소 조건\n\n- 대한민국 17개 시도 경계\n- `region_id` 또는 시도명으로 `config/region_master_sido.csv`와 매핑 가능\n- GeoJSON, SHP 또는 GPKG 형식\n- 강원도/강원특별자치도, 전라북도/전북특별자치도 명칭 차이를 구분할 수 있는 속성 포함\n\n경계자료를 `data/raw/geography/`에 추가하면 월별 상태·잔차·RMSE·이탈 개월 수 지도를 재생성할 수 있습니다.\n""", encoding="utf-8")
    print(f"monitoring_rows={len(out)} regions={out.region_id.nunique()} months={out.target_month.nunique()}"); print(out.status_code.value_counts().to_string())

if __name__ == "__main__": main()
