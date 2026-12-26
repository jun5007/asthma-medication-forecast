from __future__ import annotations
import math
from visualization_utils import MAPS_DIR, read_csv, save_json

def clean(v):
    if hasattr(v, "item"): v = v.item()
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)): return None
    return v

def records(df, columns): return [{k: clean(row[k]) for k in columns} for _, row in df[columns].iterrows()]

def main():
    d = read_csv(MAPS_DIR / "region_month_monitoring_2025.csv"); rs = read_csv(MAPS_DIR / "region_summary_2025.csv")
    cols = ["region_id", "region", "actual", "prediction", "status_code", "status_label", "residual", "absolute_residual", "lower_90", "upper_90", "lower_95", "upper_95", "persistent_flag", "consecutive_length", "RSESI_total", "AMUG", "J45_current", "R03AK_current"]
    by_month = {m: records(g.sort_values("region_id"), cols) for m, g in d.groupby("target_month", sort=True)}
    save_json({"metadata": {"year": 2025, "regions": 17, "months": 12, "interval_scope": "고정된 2024 calibration 기준의 2025 사후 모니터링"}, "months": by_month}, MAPS_DIR / "dashboard_monitoring_2025.json")
    details = {}
    for rid, g in d.groupby("region_id", sort=False):
        summary = {k: clean(v) for k, v in rs[rs.region_id == rid].iloc[0].to_dict().items()}; exceed = g[g.status_code != "NORMAL"]
        details[rid] = {"region": g.region.iloc[0], "summary": summary, "monthly_series": records(g.sort_values("target_month"), ["target_month"] + cols[2:]), "exceedances": records(exceed.sort_values("target_month"), ["target_month", "status_code", "status_label", "residual", "persistent_flag", "consecutive_length"]), "model_metrics": {k: summary[k] for k in ["RMSE", "MAE", "bias"]}}
    save_json({"metadata": {"year": 2025, "model": "Frozen Ridge FS1 alpha=1.0"}, "regions": details}, MAPS_DIR / "dashboard_regions_2025.json")

if __name__ == "__main__": main()
