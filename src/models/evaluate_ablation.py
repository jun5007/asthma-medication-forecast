from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from modeling_utils import FIGURE_DIR, OUTPUT_DIR, ensure_output_dirs


plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False


def _judgement(ablation: pd.DataFrame, comparison: str) -> dict[str, object]:
    rows = ablation.loc[ablation["comparison"].eq(comparison)]
    improved_models = int((rows["improvement_pct"] > 0).sum())
    consistent_models = int((rows["folds_improved"] == rows["total_folds"]).sum())
    median_improvement = float(rows["improvement_pct"].median())
    if median_improvement >= 1.0 and improved_models >= 3 and consistent_models >= 2:
        label = "유효함"
    elif improved_models == 0 or (median_improvement <= -1.0 and consistent_models == 0):
        label = "효과 제한적"
    else:
        label = "혼합"
    return {
        "comparison": comparison, "judgement": label,
        "models_improved": improved_models, "models_total": int(len(rows)),
        "models_all_folds_improved": consistent_models,
        "median_improvement_pct": median_improvement,
        "rule": "유효함: median>=1%, 개선 모델>=3, 3개 fold 모두 개선 모델>=2; 제한적: 개선 모델 0 또는 median<=-1%이며 일관 개선 0; 그 외 혼합",
    }


def evaluate_ablation() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    ensure_output_dirs()
    results = pd.read_csv(OUTPUT_DIR / "ml_model_cv_results.csv", encoding="utf-8-sig")
    summary = pd.read_csv(OUTPUT_DIR / "ml_model_cv_summary.csv", encoding="utf-8-sig")
    comparisons = [
        ("RSESI", "FS2-RAW", "FS2-RSESI"),
        ("AMUG", "FS3", "FS4-AMUG"),
    ]
    rows = []
    for model_name in summary["model"].unique():
        for comparison, baseline_set, novel_set in comparisons:
            base = summary.loc[(summary["model"] == model_name) & (summary["feature_set"] == baseline_set)].iloc[0]
            novel = summary.loc[(summary["model"] == model_name) & (summary["feature_set"] == novel_set)].iloc[0]
            base_folds = results.loc[(results["model"] == model_name) & (results["feature_set"] == baseline_set), ["fold", "RMSE"]].rename(columns={"RMSE": "base"})
            novel_folds = results.loc[(results["model"] == model_name) & (results["feature_set"] == novel_set), ["fold", "RMSE"]].rename(columns={"RMSE": "novel"})
            merged = base_folds.merge(novel_folds, on="fold", validate="one_to_one")
            rows.append({
                "model": model_name, "comparison": comparison,
                "baseline_feature_set": baseline_set, "novel_feature_set": novel_set,
                "baseline_RMSE": float(base["mean_RMSE"]), "novel_RMSE": float(novel["mean_RMSE"]),
                "delta_RMSE": float(novel["mean_RMSE"] - base["mean_RMSE"]),
                "improvement_pct": float((base["mean_RMSE"] - novel["mean_RMSE"]) / base["mean_RMSE"] * 100),
                "folds_improved": int((merged["novel"] < merged["base"]).sum()), "total_folds": int(len(merged)),
            })
    ablation = pd.DataFrame(rows)
    judgements = {name: _judgement(ablation, name) for name in ("RSESI", "AMUG")}
    ablation.to_csv(OUTPUT_DIR / "novel_feature_ablation.csv", index=False, encoding="utf-8-sig")
    (OUTPUT_DIR / "novel_feature_judgement.json").write_text(json.dumps(judgements, ensure_ascii=False, indent=2), encoding="utf-8")

    progression = summary.loc[summary.groupby("feature_set")["mean_RMSE"].idxmin(), ["feature_set", "model", "mean_RMSE", "std_RMSE", "mean_MAE", "mean_R2"]]
    order = ["FS0", "FS1", "FS2-RAW", "FS2-RSESI", "FS3", "FS4-AMUG"]
    progression["feature_set"] = pd.Categorical(progression["feature_set"], categories=order, ordered=True)
    progression = progression.sort_values("feature_set")
    progression.to_csv(OUTPUT_DIR / "feature_set_progression.csv", index=False, encoding="utf-8-sig")

    baseline = pd.read_csv(OUTPUT_DIR / "baseline_cv_results.csv", encoding="utf-8-sig")
    baseline_mean = baseline.loc[baseline["fold"].eq("mean")].copy()
    sarima = pd.read_csv(OUTPUT_DIR / "sarima_candidate_summary.csv", encoding="utf-8-sig")

    top = summary.head(15).sort_values("mean_RMSE", ascending=True)
    plt.figure(figsize=(10, 6))
    labels = top["model"] + " / " + top["feature_set"]
    plt.barh(labels, top["mean_RMSE"], color="#2f6f9f")
    plt.xlabel("Mean CV RMSE")
    plt.title("Development CV model comparison")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "cv_model_comparison.png", dpi=160)
    plt.close()

    pivot = summary.pivot(index="feature_set", columns="model", values="mean_RMSE").reindex(order)
    plt.figure(figsize=(10, 5.5))
    for model_name in pivot.columns:
        plt.plot(order, pivot[model_name], marker="o", label=model_name)
    plt.ylabel("Mean CV RMSE")
    plt.xlabel("Feature set")
    plt.title("Feature set ablation")
    plt.xticks(rotation=25, ha="right")
    plt.legend(ncol=3, frameon=False)
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "feature_set_ablation.png", dpi=160)
    plt.close()

    compare = pd.concat([
        baseline_mean[["model", "RMSE"]].rename(columns={"RMSE": "mean_RMSE"}),
        sarima.head(1)[["model", "mean_RMSE"]],
    ], ignore_index=True).sort_values("mean_RMSE")
    plt.figure(figsize=(8, 4.5))
    plt.bar(compare["model"], compare["mean_RMSE"], color="#4c956c")
    plt.ylabel("Mean CV RMSE")
    plt.title("Baseline and SARIMA comparison")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "baseline_comparison.png", dpi=160)
    plt.close()

    best = summary.iloc[0]
    best_folds = results.loc[(results["model"] == best["model"]) & (results["feature_set"] == best["feature_set"])]
    plt.figure(figsize=(7, 4.5))
    plt.bar(best_folds["fold"], best_folds["RMSE"], color="#7a5195")
    plt.ylabel("RMSE")
    plt.title(f"Fold RMSE: {best['model']} / {best['feature_set']}")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "fold_rmse_comparison.png", dpi=160)
    plt.close()

    plot_data = ablation.copy()
    plot_data["label"] = plot_data["model"] + " / " + plot_data["comparison"]
    colors = np.where(plot_data["improvement_pct"] >= 0, "#2a9d8f", "#e76f51")
    plt.figure(figsize=(10, 5.5))
    plt.barh(plot_data["label"], plot_data["improvement_pct"], color=colors)
    plt.axvline(0, color="black", linewidth=0.8)
    plt.xlabel("RMSE improvement (%)")
    plt.title("Novel feature ablation")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "novel_feature_ablation.png", dpi=160)
    plt.close()
    return ablation, progression, judgements


def main() -> int:
    ablation, progression, judgements = evaluate_ablation()
    print(ablation.to_string(index=False))
    print(json.dumps(judgements, ensure_ascii=False, indent=2))
    print(progression.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

