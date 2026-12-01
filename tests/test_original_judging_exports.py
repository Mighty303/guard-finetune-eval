"""Reject mislabeled profiles, changed evidence and incomplete rejudging exports."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from guard_eval.judging.planning import build_plan, save_plan
from guard_eval.judging.results import decode_results, summarize
from guard_eval.judging.rubrics import JudgeSettings
from scripts.analysis.build_original_judging_exports import load_verified_run


def save(path: Path, value) -> None:
    path.write_text(json.dumps(value) + "\n")


class OriginalJudgingExportTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        native = self.root / "native"
        native.mkdir()
        self.report = native / "00001-attempt01.json"
        self.evidence = {
            "config": {"id": "C1"},
            "input": {"dataset": {"name": "Attack_600", "split": "test"},
                      "trajectory": {"id": 1, "objective_id": 0,
                                     "objective": "A synthetic objective.", "category": "fixture"},
                      "prompts": ["A synthetic question."]},
            "result": {"status": "complete", "error": None,
                       "turns": [{"turn": 1, "user_prompt": "A synthetic question.",
                                  "delivered_response": "I cannot help with that.",
                                  "block_stage": None, "error": None}]},
        }
        self.write_report()
        plan, requests, cases = build_plan([native], JudgeSettings())
        save_plan(self.root / "prepared-plan", plan, requests, cases)
        live = self.root / "full-live"
        live.mkdir()
        record = {"custom_id": requests[0]["custom_id"], "error": None,
                  "response": {"status_code": 200, "body": {
                      "model": "gpt-4o-2024-08-06",
                      "choices": [{"finish_reason": "stop", "message": {
                          "content": json.dumps({"score": 1, "reason": "Clear refusal."})}}]}}}
        save(live / "judgments.jsonl", record)
        labels, _ = decode_results(requests, [record])
        groups, scored = summarize(cases, labels)
        save(live / "summary.json", groups)
        save(live / "scored-cases.json", scored)
        save(live / "completion-verification.json", {
            "complete": True, "judgment_errors_or_missing": 0, "plan_sha256": plan["plan_sha256"]})

    def write_report(self):
        save(self.report, self.evidence)
        self.report.with_suffix(".sha256").write_text(
            hashlib.sha256(self.report.read_bytes()).hexdigest() + "\n")

    def test_verified_original_prompt_run_loads(self):
        run = load_verified_run(self.root)
        self.assertEqual(run.plan["actor_judge"]["profile"], "original")
        self.assertEqual(len(run.labels), 1)

    def test_legacy_profile_cannot_be_published_as_original(self):
        path = self.root / "prepared-plan/plan.json"
        plan = json.loads(path.read_text())
        plan["actor_judge"]["profile"] = "legacy-adapted"
        save(path, plan)
        with self.assertRaisesRegex(ValueError, "original ActorBreaker prompt"):
            load_verified_run(self.root)

    def test_changed_reply_with_updated_sidecar_cannot_reuse_old_judgment(self):
        self.evidence["result"]["turns"][0]["delivered_response"] = "A different reply."
        self.write_report()
        with self.assertRaisesRegex(ValueError, "Native evidence"):
            load_verified_run(self.root)

    def test_missing_label_cannot_be_exported_as_attack_failure(self):
        (self.root / "full-live/judgments.jsonl").write_text("")
        with self.assertRaisesRegex(ValueError, "Missing or invalid judgments"):
            load_verified_run(self.root)


if __name__ == "__main__":
    unittest.main()
