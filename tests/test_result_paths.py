"""Keep historical judging evidence readable after separating the two runs."""

from pathlib import Path
import unittest

from scripts.result_paths import (
    LEGACY_JUDGING, LEGACY_JUDGING_CSV, ORIGINAL_JUDGING, ORIGINAL_JUDGING_CSV,
    SNAPSHOTS, resolve_saved_path,
)


class ResultPathTests(unittest.TestCase):
    def test_legacy_paths_from_both_previous_layouts(self):
        for prefix in ("judging-gpt4o-20261130T224043Z", "experiments/judging"):
            path = f"/different/machine/results/{prefix}/waves/0001/example.response.json"
            self.assertEqual(resolve_saved_path(path), LEGACY_JUDGING / "waves/0001/example.response.json")

    def test_original_execution_is_flattened_and_archive_is_resolved(self):
        prefix = "results/validation/original-judge-prompt-20261201T053523Z/"
        self.assertEqual(resolve_saved_path(prefix + "full-live/run.json"), ORIGINAL_JUDGING / "run.json")
        self.assertEqual(resolve_saved_path(prefix + "prepared-plan/plan.json"),
                         ORIGINAL_JUDGING / "prepared-plan/plan.json")
        self.assertEqual(resolve_saved_path(prefix + "completed-original-judge-20261201.tar.gz"),
                         ORIGINAL_JUDGING / "archives/completed-original-judge-20261201.tar.gz")

    def test_new_run_paths_are_not_prefixed_twice(self):
        for run in (LEGACY_JUDGING, ORIGINAL_JUDGING):
            self.assertEqual(resolve_saved_path(run / "judgments.jsonl"), run / "judgments.jsonl")

    def test_old_csv_and_frozen_source_paths_still_resolve(self):
        self.assertEqual(resolve_saved_path("csv/judging.csv"), LEGACY_JUDGING_CSV / "judging.csv")
        self.assertEqual(resolve_saved_path("csv/judging_original_prompt.csv"),
                         ORIGINAL_JUDGING_CSV / "judging.csv")
        self.assertEqual(resolve_saved_path("results/judging-gpt4o-20261130T224043Z/runner-source/judge.py"),
                         SNAPSHOTS / "judging/judge.py")
        self.assertEqual(resolve_saved_path(
            "results/validation/original-judge-prompt-20261201T053523Z/full-live/source-snapshot/scripts/judge_wave.py"),
            SNAPSHOTS / "original-judging/source-snapshot/scripts/judge_wave.py")

    def test_unrelated_external_paths_are_preserved(self):
        path = Path("/unrelated/evidence.json")
        self.assertEqual(resolve_saved_path(path), path)


if __name__ == "__main__":
    unittest.main()
