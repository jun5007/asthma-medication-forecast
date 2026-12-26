from __future__ import annotations
import numpy as np
import pandas as pd
from clustering_utils import OUT, ROOT, read_csv, save_csv

def slope_annual(values: pd.Series) -> float:
    y = values.astype(float).to_numpy(); x = np.arange(len(y)); return float(np.polyfit(x, y, 1)[0] * 12)

def main():
    panel = read_csv(ROOT / "data" / "processed" / "national_j45_panel_v5_medical_resources.csv")
    panel = panel[(panel.year_month >= "2018-01") & (panel.year_month <= "2025-12")].sort_values(["region_id", "year_month"]).copy()
    if len(panel) != 1632 or panel.region_id.nunique() != 17 or panel.year_month.nunique() != 96: raise ValueError("Expected 17 regions × 96 months")
    panel["calendar_month"] = pd.to_datetime(panel.year_month).dt.month
    novelty = read_csv(ROOT / "data" / "processed" / "national_j45_modeling_base_v2_novel_features.csv")
    rows = []
    for (rid, region), g in panel.groupby(["region_id", "region"], sort=False):
        r = g.R03AK_usage_per_1000.astype(float); j = g.j45_patients_per_1000.astype(float)
        seasonal = g.groupby("calendar_month").R03AK_usage_per_1000.mean()
        ng = novelty[novelty.region_id == rid]
        rows.append({
            "region_id": rid, "region": region, "months": len(g),
            "mean_R03AK_per_1000": r.mean(), "cv_R03AK_per_1000": r.std(ddof=1) / r.mean(),
            "R03AK_trend_slope": slope_annual(r), "R03AK_seasonal_amplitude": seasonal.max() - seasonal.min(),
            "mean_J45_per_1000": j.mean(), "cv_J45_per_1000": j.std(ddof=1) / j.mean(), "J45_trend_slope": slope_annual(j),
            "mean_elderly_ratio": g.elderly_ratio.mean(), "mean_clinics_per_10000": g.clinics_per_10000.mean(),
            "mean_pharmacies_per_10000": g.pharmacies_per_10000.mean(), "mean_medical_providers_per_10000": g.medical_providers_per_10000.mean(),
            "mean_pm25": g.pm25.mean(), "mean_pm10": g.pm10.mean(), "mean_o3": g.o3.mean(), "mean_no2": g.no2.mean(),
            "mean_avg_temp": g.avg_temp.mean(), "mean_avg_humidity": g.avg_humidity.mean(),
            "mean_RSESI": ng.RSESI_total.mean(), "mean_AMUG": ng.AMUG.mean(),
        })
    profile = pd.DataFrame(rows).sort_values("region_id").reset_index(drop=True)
    if profile.isna().any().any(): raise ValueError(f"Structural profile contains missing values: {profile.isna().sum()[profile.isna().sum()>0].to_dict()}")
    save_csv(profile, OUT / "structural_region_features.csv")

    rs = read_csv(ROOT / "outputs" / "maps" / "region_summary_2025.csv")
    rm = read_csv(ROOT / "outputs" / "maps" / "region_month_monitoring_2025.csv")
    mrows = []
    for (rid, region), g in rm.groupby(["region_id", "region"], sort=False):
        s = rs[rs.region_id == rid].iloc[0]
        high = g.status_code.str.startswith("HIGH").sum(); low = g.status_code.str.startswith("LOW").sum()
        mrows.append({"region_id": rid, "region": region, "RMSE": s.RMSE, "bias": s.bias,
                      "exceedance_rate_90": (high + low) / 12, "signed_exceedance_balance": (high - low) / 12,
                      "max_absolute_residual": g.absolute_residual.max(),
                      "persistent_exceedance_months": int(g.persistent_flag.sum()),
                      "mean_RSESI_2025": g.RSESI_total.mean(), "mean_AMUG_2025": g.AMUG.mean()})
    monitoring = pd.DataFrame(mrows).sort_values("region_id").reset_index(drop=True)
    if monitoring.isna().any().any(): raise ValueError("Monitoring profile contains missing values")
    save_csv(monitoring, OUT / "monitoring_region_features_2025.csv")
    print("structural_rows", len(profile), "monitoring_rows", len(monitoring))

if __name__ == "__main__": main()
