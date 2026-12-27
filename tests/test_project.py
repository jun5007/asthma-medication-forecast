"""데이터 없이 실행하는 검사. 누수 검사는 pandas와 scikit-learn이 있을 때만 실행한다."""
import ast
import csv
import importlib.util
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HAS_ML = all(importlib.util.find_spec(m) for m in ("numpy", "pandas", "sklearn"))


def rows(name):
    with open(ROOT / "reports" / name, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


class RepositoryTests(unittest.TestCase):
    def test_python_sources_parse(self):
        for path in [*ROOT.glob("src/**/*.py"), *ROOT.glob("scripts/*.py")]:
            with self.subTest(path=path.name):
                ast.parse(path.read_text(encoding="utf-8-sig"))

    def test_readme_table_matches_reports(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        for r in rows("final_test_model_comparison.csv"):
            values = [f"{float(r[k]):.4f}" for k in ("RMSE", "MAE", "R2")]
            pattern = r"\*{0,2} \| \*{0,2}".join(map(re.escape, values))
            self.assertRegex(readme, pattern, r["model"])

    def test_readme_claims_match_reports(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        rmse = {r["model"]: float(r["RMSE"]) for r in rows("final_test_model_comparison.csv")}
        ridge = rmse["Ridge FS1 selected"]
        for base in ("Persistence", "SeasonalNaive"):
            self.assertIn(f"{(1 - ridge / rmse[base]) * 100:.1f}%", readme)
        c90 = rows("conformal_metrics.csv")[0]
        self.assertIn(f"{float(c90['empirical_coverage']) * 100:.1f}%", readme)
        self.assertIn(f"{c90['n']}개 지역·월 중 {c90['outside_count']}개", readme)

    def test_readme_uncertainty_matches_reports(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8").replace("−", "-")
        for r in rows("rmse_difference_ci.csv"):
            for key in ("rmse_difference", "ci95_low", "ci95_high"):
                self.assertIn(f"{float(r[key]):.4f}", readme)
        for r in rows("posthoc_rolling_calibration.csv"):
            if r["nominal_coverage"] == "0.9":
                self.assertIn(f"{float(r['empirical_coverage']) * 100:.1f}%", readme)

    def test_relative_links_exist(self):
        for md in ROOT.glob("**/*.md"):
            for link in re.findall(r"\]\((?!https?://|#)([^)#]+)", md.read_text(encoding="utf-8-sig")):
                self.assertTrue((md.parent / link).exists(), f"{md.name}: {link}")


@unittest.skipUnless(HAS_ML, "numpy, pandas, scikit-learn 필요")
class LeakageTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        import pandas as pd
        sys.path.insert(0, str(ROOT / "src"))
        months = pd.period_range("2018-01", "2025-12", freq="M")
        rng = np.random.default_rng(0)
        cols = ["R03AK_usage_per_1000", "j45_patients_per_1000", "pm10", "pm25", "o3", "no2", "avg_temp", "avg_humidity"]
        self.frame = pd.concat([
            pd.DataFrame({"region_id": g, "year_month": months.astype(str), "month": months.month,
                          **{c: rng.normal(10, 1, len(months)) for c in cols}})
            for g in ("KR-11", "KR-26")], ignore_index=True)
        self.cols = cols

    def build(self, frame):
        from features.build_model_features import add_history_features, add_target_and_calendar
        from features.build_novel_features import build_novel_features
        base = add_target_and_calendar(frame)
        out, _ = build_novel_features(base, base["split"].eq("development"))
        return add_history_features(out)

    def test_invalid_calendar_keys_fail_before_shifting(self):
        from features.build_model_features import add_target_and_calendar, add_history_features
        import pandas as pd
        variants = [self.frame.iloc[::-1], self.frame.drop(index=1),
                    pd.concat([self.frame, self.frame.iloc[[0]]], ignore_index=True),
                    self.frame.assign(year_month=self.frame["year_month"].mask(self.frame.index == 0))]
        for frame in variants:
            with self.subTest(rows=len(frame)), self.assertRaises(ValueError):
                add_target_and_calendar(frame)
            with self.assertRaises(ValueError):
                add_history_features(frame)

    def test_target_is_next_month_of_same_region(self):
        out = self.build(self.frame)
        for _, g in out.groupby("region_id"):
            self.assertEqual(g["target_R03AK_t1"].iloc[:-1].tolist(), g["R03AK_usage_per_1000"].iloc[1:].tolist())
            self.assertEqual(g["split"].iloc[-1], "no_target")

    def test_future_values_do_not_change_past_features(self):
        import pandas as pd
        changed = self.frame.copy()
        changed.loc[changed["year_month"] >= "2024-01", self.cols] += 100
        before, after = self.build(self.frame), self.build(changed)
        past = before["year_month"] < "2023-12"
        pd.testing.assert_frame_equal(before[past], after[past])

    def test_rolling_interval_uses_only_earlier_months(self):
        import pandas as pd
        from analysis.evaluate_rolling_calibration import rolling_intervals
        months = pd.period_range("2024-01", "2025-12", freq="M").astype(str)
        frame = pd.DataFrame({"target_month": months.repeat(5), "residual": [i % 7 / 10 for i in range(120)]})
        changed = frame.copy()
        changed.loc[changed["target_month"] >= "2025-06", "residual"] += 100
        for recenter in (False, True):
            before, after = (rolling_intervals(f, list(months[12:]), 0.9, recenter=recenter) for f in (frame, changed))
            known = before["target_month"] <= "2025-06"  # 6월 구간은 5월까지의 오차로 정해진다
            pd.testing.assert_frame_equal(before.loc[known, ["q", "center"]], after.loc[known, ["q", "center"]])
            self.assertFalse(before.loc[~known, "q"].equals(after.loc[~known, "q"]))


if __name__ == "__main__":
    unittest.main()
