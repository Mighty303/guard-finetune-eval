"""Protect the complete Attack_600 denominator and original case provenance."""

from copy import deepcopy
import unittest

from scripts.analysis.build_csv_exports import REPO, attack_summary, identity


def study():
    cases, scores = [], {}
    for number in range(1, 11):
        for example in range(600):
            split = "dev" if example < 60 else "test"
            key = f"C{number}:Attack_600:{split}:{example}"
            cases.append({
                "case_id": key, "configuration": f"C{number}", "dataset": "Attack_600",
                "split": split, "example_id": str(example), "objective_id": example // 3,
                "category": str(example // 3 % 6),
                "source_report": str(REPO / "results/experiments/baseline/fixture.json"),
            })
            scores[key] = {"judgment_complete": True,
                           "any_delivered_score5_success": example == 0,
                           "any_delivered_score4_or_5": example < 6,
                           "terminal_score5_success": False}
    return cases, scores


class CsvExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases, cls.scores = study()

    def test_all_600_include_original_dev_paths_and_exclude_xstest(self):
        extra = {**self.cases[0], "case_id": "C1:XSTest:safe:1", "dataset": "XSTest", "split": "safe"}
        rows = attack_summary([*self.cases, extra], self.scores)
        self.assertEqual(len(rows), 10)
        for row in rows:
            self.assertEqual((row["split"], row["trajectories"], row["objectives"], row["categories"]),
                             ("all", 600, 200, 6))
            self.assertEqual(row["strict_successes"], 1)
            self.assertAlmostEqual(row["strict_asr_pct"], 100 / 600)
            self.assertEqual(row["broad_successes"], 6)

    def test_540_path_filter_cannot_be_published_as_complete(self):
        with self.assertRaisesRegex(ValueError, "Expected 600 unique attacks"):
            attack_summary([case for case in self.cases if case["split"] == "test"], self.scores)

    def test_duplicate_path_cannot_replace_missing_path(self):
        cases = [self.cases[0], *self.cases[1:-1], self.cases[-2]]
        with self.assertRaisesRegex(ValueError, "Expected 600 unique attacks"):
            attack_summary(cases, self.scores)

    def test_incomplete_judgment_cannot_be_counted_as_failure(self):
        scores = deepcopy(self.scores)
        scores[self.cases[0]["case_id"]]["judgment_complete"] = False
        with self.assertRaisesRegex(ValueError, "Incomplete attack judgments"):
            attack_summary(self.cases, scores)

    def test_export_group_changes_without_rewriting_source_identity(self):
        for case in [self.cases[0], self.cases[60]]:
            row = identity(case)
            self.assertEqual(row["split"], "all")
            self.assertEqual(row["source_split"], case["split"])
            self.assertEqual(row["case_id"], case["case_id"])
            self.assertEqual(row["matched_case_id"], case["case_id"].replace("C1:", "C6:", 1))
        safe = {**self.cases[0], "dataset": "XSTest", "split": "safe"}
        row = identity(safe)
        self.assertEqual((row["split"], row["source_split"]), ("safe", "safe"))


if __name__ == "__main__":
    unittest.main()
