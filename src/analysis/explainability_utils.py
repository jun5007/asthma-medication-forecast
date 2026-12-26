from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "src" / "models"
if str(MODELS_DIR) not in sys.path:
    sys.path.insert(0, str(MODELS_DIR))

from modeling_utils import build_fold_frame, fit_model, get_feature_sets, load_modeling_data  # noqa: E402


OUTPUT_DIR = PROJECT_ROOT / "outputs" / "explainability"
FIGURE_DIR = OUTPUT_DIR / "figures"
FINAL_TEST_DIR = PROJECT_ROOT / "outputs" / "final_test"
MODELING_DIR = PROJECT_ROOT / "outputs" / "modeling"
FREEZE_DOC = PROJECT_ROOT / "docs" / "model_freeze_for_future_2026_validation.md"
MODEL_DATA = PROJECT_ROOT / "data" / "processed" / "national_j45_modeling_base_v2_novel_features.csv"

FROZEN_MODEL = "Ridge"
FROZEN_FEATURE_SET = "FS1"
FROZEN_PARAMS = {"alpha": 1.0}


def ensure_dirs() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def frozen_file_paths() -> dict[str, Path]:
    return {
        "modeling_base": MODEL_DATA,
        "selected_model": MODELING_DIR / "selected_model.json",
        "conformal_calibration": MODELING_DIR / "conformal_calibration.json",
        "feature_sets": MODELING_DIR / "feature_sets.json",
        "final_predictions": FINAL_TEST_DIR / "final_test_2025_predictions.csv",
    }


def validate_frozen_hashes() -> pd.DataFrame:
    text = FREEZE_DOC.read_text(encoding="utf-8")
    recorded = dict(re.findall(r"^- ([a-zA-Z0-9_]+): `([0-9a-f]{64})`$", text, flags=re.MULTILINE))
    rows = []
    for name, path in frozen_file_paths().items():
        current = sha256(path)
        expected = recorded.get(name, "")
        rows.append({
            "file_key": name,
            "path": str(path.relative_to(PROJECT_ROOT)),
            "recorded_sha256": expected,
            "current_sha256": current,
            "status": "PASS" if expected == current else "FAIL",
        })
    result = pd.DataFrame(rows)
    if result["status"].ne("PASS").any():
        raise RuntimeError(f"Frozen file hash mismatch:\n{result.to_string(index=False)}")
    return result


def load_frozen_pipeline() -> dict[str, object]:
    integrity = validate_frozen_hashes()
    selected = json.loads((MODELING_DIR / "selected_model.json").read_text(encoding="utf-8"))
    if selected["selected_model"] != FROZEN_MODEL or selected["feature_set"] != FROZEN_FEATURE_SET:
        raise RuntimeError("Frozen model metadata changed")
    if selected["params"] != FROZEN_PARAMS:
        raise RuntimeError("Frozen Ridge parameters changed")

    base = load_modeling_data()
    fold = {"fold": "DevelopmentFrozen", "train_end": "2023-12", "validation_year": 2024}
    transformed, development_mask, calibration_mask, _ = build_fold_frame(base, fold)
    test_mask = transformed["split"].eq("test")
    features = get_feature_sets()[FROZEN_FEATURE_SET]
    pipeline, test_prediction = fit_model(
        FROZEN_MODEL,
        FROZEN_PARAMS,
        features,
        transformed.loc[development_mask],
        transformed.loc[test_mask],
    )
    frozen_predictions = pd.read_csv(
        FINAL_TEST_DIR / "final_test_2025_predictions.csv", encoding="utf-8-sig", dtype={"region_id": str}
    )
    keys = transformed.loc[test_mask, ["region_id", "target_month"]].reset_index(drop=True)
    expected = keys.merge(
        frozen_predictions[["region_id", "target_month", "prediction"]],
        on=["region_id", "target_month"], how="left", validate="one_to_one",
    )["prediction"].to_numpy(dtype=float)
    max_difference = float(np.max(np.abs(test_prediction - expected)))
    if max_difference > 1e-10:
        raise RuntimeError(f"Reconstructed frozen pipeline differs from final predictions: {max_difference}")
    return {
        "integrity": integrity,
        "selected": selected,
        "base": base,
        "transformed": transformed,
        "development_mask": development_mask,
        "calibration_mask": calibration_mask,
        "test_mask": test_mask,
        "features": features,
        "pipeline": pipeline,
        "test_prediction": test_prediction,
        "prediction_max_abs_difference": max_difference,
    }


def original_feature_and_group(transformed_feature: str) -> tuple[str, str, str, str]:
    name = transformed_feature.split("__", 1)[-1]
    feature_type = "numeric_standardized"
    notes = "Development train-only median imputation and standard scaling"
    if name.startswith("missingindicator_"):
        original = name.removeprefix("missingindicator_")
        feature_type = "numeric_missing_indicator"
        notes = "Development train-only missing indicator; binary and not standardized like a continuous measure"
    elif name.startswith("month_"):
        original = "month"
        feature_type = "categorical_one_hot"
        notes = "Full one-hot encoding (drop=None); no omitted reference month"
    elif name.startswith("region_id_"):
        original = "region_id"
        feature_type = "categorical_one_hot"
        notes = "Full one-hot encoding (drop=None); no omitted reference region"
    else:
        original = name

    if original.startswith("R03AK_"):
        group = "R03AK_history"
    elif original.startswith("J45_"):
        group = "J45"
    elif original == "month":
        group = "Month"
    elif original == "region_id":
        group = "Region"
    elif original == "time_index":
        group = "Time_trend"
    else:
        group = "Other"
    return original, group, feature_type, notes


def set_korean_font(plt_module: object) -> str:
    from matplotlib import font_manager

    available = {font.name for font in font_manager.fontManager.ttflist}
    for candidate in ("Malgun Gothic", "NanumGothic", "Noto Sans CJK KR", "HYGothic-Medium"):
        if candidate in available:
            plt_module.rcParams["font.family"] = candidate
            plt_module.rcParams["axes.unicode_minus"] = False
            return candidate
    plt_module.rcParams["axes.unicode_minus"] = False
    return str(plt_module.rcParams.get("font.family", ["sans-serif"])[0])


def context_frame(transformed: pd.DataFrame) -> pd.DataFrame:
    frame = transformed.copy()
    frame["R03AK_current_change"] = frame["R03AK_current"] - frame["R03AK_lag1"]
    frame["J45_current_change"] = frame["J45_current"] - frame["J45_lag1"]
    return frame
