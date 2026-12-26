from __future__ import annotations
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
MAPS_DIR = ROOT / "outputs" / "maps"
STATUS_ORDER = ["LOW_95", "LOW_90", "NORMAL", "HIGH_90", "HIGH_95"]
STATUS_VALUE = {"LOW_95": -2, "LOW_90": -1, "NORMAL": 0, "HIGH_90": 1, "HIGH_95": 2}
STATUS_LABEL = {"NORMAL": "예상범위 내", "HIGH_90": "90% 예상범위 초과", "HIGH_95": "95% 예상범위 초과", "LOW_90": "90% 예상범위 미만", "LOW_95": "95% 예상범위 미만"}
STATUS_COLOR = {"LOW_95": "#2166AC", "LOW_90": "#92C5DE", "NORMAL": "#D9D9D9", "HIGH_90": "#F4A582", "HIGH_95": "#B2182B"}

def setup_style() -> None:
    plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "figure.dpi": 130, "savefig.dpi": 180, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.22})

def ensure_dirs() -> None:
    for p in [MAPS_DIR, MAPS_DIR / "monthly", MAPS_DIR / "residual", MAPS_DIR / "cases", MAPS_DIR / "regions", MAPS_DIR / "publication_figures"]:
        p.mkdir(parents=True, exist_ok=True)

def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig")

def save_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True); df.to_csv(path, index=False, encoding="utf-8-sig")

def save_json(data: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")

def save_figure(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True); fig.savefig(path, bbox_inches="tight", facecolor="white"); plt.close(fig)

def geography_files() -> list[Path]:
    base = ROOT / "data" / "raw" / "geography"; exts = {".geojson", ".json", ".shp", ".gpkg"}
    return sorted(p for p in base.rglob("*") if p.is_file() and p.suffix.lower() in exts) if base.exists() else []

def classify_status(row: pd.Series) -> str:
    actual = float(row["actual"])
    if actual > float(row["upper_95"]): return "HIGH_95"
    if actual > float(row["upper_90"]): return "HIGH_90"
    if actual < float(row["lower_95"]): return "LOW_95"
    if actual < float(row["lower_90"]): return "LOW_90"
    return "NORMAL"

def add_persistence(df: pd.DataFrame) -> pd.DataFrame:
    out = df.sort_values(["region_id", "target_month"]).copy()
    out["consecutive_direction"] = np.where(out.status_code.str.startswith("HIGH"), "high", np.where(out.status_code.str.startswith("LOW"), "low", "inside"))
    out["consecutive_length"] = 0; out["persistent_flag"] = False
    for _, idx in out.groupby("region_id", sort=False).groups.items():
        ids = list(idx); directions = out.loc[ids, "consecutive_direction"].tolist(); start = 0
        while start < len(ids):
            end = start + 1
            while end < len(ids) and directions[end] == directions[start]: end += 1
            length = end - start if directions[start] != "inside" else 0; run_ids = ids[start:end]
            out.loc[run_ids, "consecutive_length"] = length; out.loc[run_ids, "persistent_flag"] = bool(length >= 2); start = end
    out["consecutive_length"] = out.consecutive_length.astype(int); return out

def month_labels(values) -> list[str]:
    return [str(v)[5:7] + "월" for v in values]
