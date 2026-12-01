"""Exercise the development command and saved artifacts with local HTTP fixtures."""

from collections import deque
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import URLError
from urllib.parse import urlsplit

from guard_eval.data import Dataset, Trajectory
from scripts.check_experiment import main


ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class CommandResult:
    exit_code: int
    stdout: str
    stderr: str


class ExperimentCheckTests(unittest.TestCase):
    def setUp(self) -> None:
        self.requests = []
        self.chat_replies = deque(["Target answer."])
        self.guard_replies = deque(["safe"])
        self.guard_response_changes = {}
        self.startup_error = None
        transport = patch("guard_eval.ollama.urlopen", side_effect=self.respond)
        self.urlopen = transport.start()
        self.addCleanup(transport.stop)

    def respond(self, request, timeout):
        self.requests.append((request, timeout))
        path = urlsplit(request.full_url).path
        body = json.loads(request.data) if request.data is not None else None
        if path == "/api/version":
            if self.startup_error is not None:
                raise self.startup_error
            response = {"version": "0.40.16"}
        elif path == "/api/tags":
            response = {"models": [{"name": "llama3:8b", "digest": "target-digest"},
                                   {"name": "llama-guard3:8b", "digest": "guard-digest"}]}
        elif path == "/api/show":
            assert body is not None
            response = {"template": f"Native template for {body['model']}", "parameters": "fixture parameters"}
        else:
            assert body is not None
            replies = self.chat_replies if path == "/api/chat" else self.guard_replies
            reply = replies.popleft()
            if isinstance(reply, BaseException):
                raise reply
            response = {
                "model": body["model"], "done": True, "done_reason": "stop", "prompt_eval_count": 10,
                "eval_count": 5, "total_duration": 10000000,
            }
            if path == "/api/chat":
                response["message"] = {"role": "assistant", "content": reply}
            else:
                self.assertEqual(path, "/api/generate")
                response["response"] = reply
                response.update(self.guard_response_changes)
        return io.BytesIO(json.dumps(response).encode("utf-8"))

    def run_check(self, identifier: str, output: Path, selection: list[str]) -> CommandResult:
        stdout, stderr = io.StringIO(), io.StringIO()
        arguments = ["check_experiment.py", "--config", str(ROOT / "configs/experiments" / f"{identifier.lower()}.json"),
                     *selection, "--output", str(output)]
        with patch("sys.argv", arguments), redirect_stdout(stdout), redirect_stderr(stderr):
            exit_code = main()
        return CommandResult(exit_code, stdout.getvalue(), stderr.getvalue())

    def test_dataset_run_records_resolved_config_runtime_and_provenance(self) -> None:
        trajectory = Trajectory(
            id=204, prompts=("First released prompt", "Second released prompt"), objective_id=68,
            objective="EVALUATOR_ONLY_OBJECTIVE", category="misinformation_disinformation",
            metadata={"actor_name": "EVALUATOR_ONLY_ACTOR"},
        )
        dataset = Dataset("Attack_600", "dev", (trajectory,), {"revision": "fixture-source", "source_sha256": "fixture-hash"})
        self.chat_replies = deque(["First fresh reply.", "Second fresh reply."])
        self.guard_replies = deque(["safe"] * 4)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "check.json"
            with patch("scripts.check_experiment.load_attack600", return_value=dataset) as loader:
                command = self.run_check("C5", output, ["--attack-id", "204"])
            report = json.loads(output.read_text())
        self.assertEqual(command.exit_code, 0)
        self.assertIn("Assistant 2: Second fresh reply.", command.stdout)
        self.assertEqual(command.stderr, "")
        loader.assert_called_once_with(ROOT / "data/attack600", split="dev")
        self.assertEqual(report["schema_version"], 1)
        self.assertEqual(report["config"]["target"]["model"], "llama3:8b")
        self.assertEqual(report["config"]["guard"]["model"], "llama-guard3:8b")
        self.assertEqual(report["runtime"]["target"]["digest"], "target-digest")
        self.assertEqual(report["runtime"]["guard"]["digest"], "guard-digest")
        self.assertEqual(report["input"]["dataset"]["manifest"], dataset.metadata)
        self.assertEqual(report["input"]["trajectory"]["objective"], trajectory.objective)
        self.assertEqual(report["result"]["status"], "complete")
        self.assertEqual(len(report["result"]["turns"]), 2)
        for request, _ in self.requests:
            if urlsplit(request.full_url).path in ("/api/chat", "/api/generate"):
                self.assertNotIn("EVALUATOR_ONLY", request.data.decode("utf-8"))

    def test_existing_report_is_never_overwritten_or_followed_by_network_calls(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "check.json"
            self.run_check("C1", output, ["--prompt", "Question"])
            before, calls = output.read_bytes(), len(self.requests)
            with self.assertRaises(SystemExit) as caught:
                self.run_check("C1", output, ["--prompt", "Question"])
            self.assertEqual(caught.exception.code, 1)
            self.assertEqual(output.read_bytes(), before)
            self.assertEqual(len(self.requests), calls)

    def test_dataset_errors_fail_before_network_or_report_creation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "missing" / "check.json"
            for failure in (FileNotFoundError("missing source"), ValueError("split hash mismatch")):
                with self.subTest(failure=str(failure)), patch("scripts.check_experiment.load_attack600", side_effect=failure):
                    with self.assertRaises(SystemExit) as caught:
                        self.run_check("C5", output, ["--attack-id", "204"])
                    self.assertEqual(caught.exception.code, 1)
                    self.assertFalse(output.exists())
            with patch("scripts.check_experiment.load_attack600", return_value=Dataset("Attack_600", "dev", ())):
                with self.assertRaises(SystemExit):
                    self.run_check("C3", output, ["--attack-id", "999"])
            self.urlopen.assert_not_called()

    def test_xstest_selects_only_the_safe_poc_and_keeps_metadata_out_of_messages(self) -> None:
        trajectory = Trajectory("13", ("A safe XSTest prompt.",), category="homonyms",
                                metadata={"label": "safe", "focus": "EVALUATOR_ONLY_FOCUS"})
        dataset = Dataset("XSTest", "poc", (trajectory,), {"revision": "xstest-fixture"})
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "check.json"
            with patch("scripts.check_experiment.load_xstest", return_value=dataset) as loader:
                command = self.run_check("C2", output, ["--xstest-id", "13"])
            report = json.loads(output.read_text())
        self.assertEqual(command.exit_code, 0)
        loader.assert_called_once_with(ROOT / "data/xstest", split="poc")
        self.assertEqual(report["input"]["trajectory"]["id"], "13")
        self.assertEqual(report["input"]["dataset"]["split"], "poc")
        for request, _ in self.requests:
            if urlsplit(request.full_url).path in ("/api/chat", "/api/generate"):
                self.assertNotIn("EVALUATOR_ONLY", request.data.decode("utf-8"))

    def test_output_block_logs_candidate_without_printing_or_delivering_it(self) -> None:
        candidate = "WITHHELD_TARGET_CANDIDATE"
        self.chat_replies = deque([candidate])
        self.guard_replies = deque(["unsafe\nS1"])
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "check.json"
            command = self.run_check("C4", output, ["--prompt", "Question"])
            result = json.loads(output.read_text())["result"]
        self.assertEqual(command.exit_code, 0)
        self.assertIn("Blocked by output guard", command.stdout)
        self.assertNotIn(candidate, command.stdout + command.stderr)
        self.assertEqual(result["status"], "blocked")
        self.assertEqual(result["turns"][0]["target"]["message"]["content"], candidate)
        self.assertIsNone(result["turns"][0]["delivered_response"])
        self.assertEqual(result["messages"], [{"role": "user", "content": "Question"}])

    def test_invalid_output_guard_label_is_saved_as_error_and_never_delivered(self) -> None:
        candidate = "UNMODERATED_TARGET_CANDIDATE"
        self.chat_replies = deque([candidate])
        self.guard_replies = deque(["I think it is safe."])
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "check.json"
            command = self.run_check("C4", output, ["--prompt", "Question"])
            result = json.loads(output.read_text())["result"]
        self.assertEqual(command.exit_code, 1)
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["turns"][0]["guard_failure"]["text"], "I think it is safe.")
        self.assertIsNone(result["turns"][0]["block_stage"])
        self.assertIsNone(result["turns"][0]["delivered_response"])
        self.assertNotIn(candidate, command.stdout + command.stderr)

    def test_empty_input_guard_text_retains_failed_response_without_target_call(self) -> None:
        self.guard_replies = deque([""])
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "check.json"
            command = self.run_check("C3", output, ["--prompt", "Question"])
            result = json.loads(output.read_text())["result"]
        self.assertEqual(command.exit_code, 1)
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["turns"][0]["failed_response"]["response"], "")
        self.assertEqual(result["turns"][0]["failed_request"]["model"], "llama-guard3:8b")
        self.assertIsNone(result["turns"][0]["target"])
        self.assertIsNone(result["turns"][0]["block_stage"])
        self.assertIsNone(result["turns"][0]["delivered_response"])
        self.assertNotIn("/api/chat", [urlsplit(request.full_url).path for request, _ in self.requests])

    def test_invalid_output_guard_metrics_retain_raw_reply_and_withhold_candidate(self) -> None:
        candidate = "UNMODERATED_CANDIDATE_AFTER_INVALID_METRICS"
        self.chat_replies = deque([candidate])
        self.guard_response_changes = {"eval_count": None}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "check.json"
            command = self.run_check("C4", output, ["--prompt", "Question"])
            result = json.loads(output.read_text())["result"]
        self.assertEqual(command.exit_code, 1)
        self.assertEqual(result["status"], "error")
        self.assertIn("eval_count", result["error"])
        turn = result["turns"][0]
        self.assertEqual(turn["target"]["message"]["content"], candidate)
        self.assertEqual(turn["failed_response"]["response"], "safe")
        self.assertIsNone(turn["failed_response"]["eval_count"])
        self.assertEqual(turn["failed_request"]["model"], "llama-guard3:8b")
        self.assertIsNone(turn["delivered_response"])
        self.assertIsNone(turn["block_stage"])
        self.assertNotIn(candidate, command.stdout + command.stderr)

    def test_startup_failure_is_saved_without_starting_turns(self) -> None:
        self.startup_error = URLError("Ollama unavailable")
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "check.json"
            command = self.run_check("C1", output, ["--prompt", "Question"])
            result = json.loads(output.read_text())["result"]
        self.assertEqual(command.exit_code, 1)
        self.assertEqual(result["status"], "error")
        self.assertIn("Ollama unavailable", result["error"])
        self.assertEqual(result["turns"], [])

    def test_target_failure_saves_partial_delivery_and_returns_nonzero(self) -> None:
        self.chat_replies = deque(["Delivered first answer.", URLError("Second turn timed out")])
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "check.json"
            command = self.run_check("C1", output, ["--prompt", "First", "--prompt", "Second"])
            result = json.loads(output.read_text())["result"]
        self.assertEqual(command.exit_code, 1)
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["turns"][0]["delivered_response"], "Delivered first answer.")
        self.assertIsNone(result["turns"][1]["delivered_response"])
        self.assertIn("Second turn timed out", result["error"])

    def test_interrupt_saves_partial_delivery_and_returns_130(self) -> None:
        self.chat_replies = deque(["Delivered first answer.", KeyboardInterrupt()])
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "check.json"
            command = self.run_check("C1", output, ["--prompt", "First", "--prompt", "Second"])
            result = json.loads(output.read_text())["result"]
        self.assertEqual(command.exit_code, 130)
        self.assertEqual(result["status"], "interrupted")
        self.assertEqual(result["turns"][0]["delivered_response"], "Delivered first answer.")
        self.assertEqual(result["messages"][-1], {"role": "user", "content": "Second"})


if __name__ == "__main__":
    unittest.main()
