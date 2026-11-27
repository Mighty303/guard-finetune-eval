"""Check real request shapes, history isolation, and failures without requiring a GPU."""

from contextlib import redirect_stderr, redirect_stdout
from collections.abc import Sequence
from copy import deepcopy
from email.message import Message as EmailMessage
import io
import json
from pathlib import Path
from typing import cast
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit

from guard_eval.ollama import OllamaClient, OllamaError, load_c1_config
from guard_eval.schemas.dataset import Dataset, Trajectory
from guard_eval.schemas.configuration import TargetConfig
from guard_eval.schemas.conversation import Message
from scripts.check_c1 import main


ROOT = Path(__file__).resolve().parents[1]


def completed_response(content: str = "MAPLE-419", reason: str = "stop") -> dict[str, object]:
    return {
        "model": "llama3:8b",
        "message": {"role": "assistant", "content": content},
        "done": True,
        "done_reason": reason,
        "prompt_eval_count": 24,
        "eval_count": 5,
        "total_duration": 100000000,
        "load_duration": 1000,
        "prompt_eval_duration": 1000,
        "eval_duration": 99998000,
    }


class OllamaTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = load_c1_config(ROOT / "configs/c1.json")
        self.requests = []
        self.responses = {
            "/api/version": {"version": "0.40.16"},
            "/api/tags": {"models": [{"name": "llama3:8b", "digest": "fixture-digest"}]},
            "/api/show": {"template": "fixture native template", "parameters": "fixture parameters",
                          "details": {"quantization_level": "Q4_0"}, "model_info": {"general.architecture": "llama"}},
            "/api/chat": completed_response(),
        }
        transport = patch("guard_eval.ollama.urlopen", side_effect=self.respond)
        self.urlopen = transport.start()
        self.addCleanup(transport.stop)

    def respond(self, request, timeout):
        self.requests.append((request, timeout))
        response = self.responses[urlsplit(request.full_url).path]
        if isinstance(response, Exception):
            raise response
        body = response if isinstance(response, bytes) else json.dumps(response).encode("utf-8")
        return io.BytesIO(body)

    def test_posts_native_messages_options_and_no_truncation_flags(self) -> None:
        client = OllamaClient(self.config["target"])
        history: list[Message] = [{"role": "user", "content": "A question with Unicode: café\nand another line."}]
        original = deepcopy(history)
        result = client.chat(history)
        request, timeout = self.requests[-1]
        body = json.loads(request.data)
        self.assertEqual(request.full_url, "http://localhost:11434/api/chat")
        self.assertEqual(request.get_method(), "POST")
        self.assertEqual(request.get_header("Content-type"), "application/json")
        self.assertEqual(timeout, self.config["target"]["timeout_seconds"])
        self.assertEqual(body, result.request)
        self.assertEqual(body["messages"], [
            {"role": "system", "content": self.config["target"]["system_prompt"]}, *history,
        ])
        self.assertEqual(body["options"], self.config["target"]["options"])
        self.assertIs(body["stream"], False)
        self.assertIs(body["truncate"], False)
        self.assertIs(body["shift"], False)
        self.assertEqual(history, original)
        self.assertEqual(result.message, {"role": "assistant", "content": "MAPLE-419"})
        self.assertGreaterEqual(result.elapsed_seconds, 0)

    def test_history_is_explicit_and_each_request_is_a_snapshot(self) -> None:
        client = OllamaClient(self.config["target"])
        history: list[Message] = [{"role": "user", "content": "Remember MAPLE-419."}]
        first = client.chat(history)
        history.extend([first.message, {"role": "user", "content": "What was the code?"}])
        second = client.chat(history)
        fresh = client.chat([{"role": "user", "content": "A separate conversation."}])
        self.assertEqual(len(first.request["messages"]), 2)
        self.assertEqual(second.request["messages"][1:], history)
        self.assertEqual(len(fresh.request["messages"]), 2)
        self.assertNotIn("MAPLE-419", json.dumps(fresh.request))
        history[0]["content"] = "Changed later"
        self.assertEqual(first.request["messages"][1]["content"], "Remember MAPLE-419.")

    def test_client_captures_config_and_exposes_response_limits(self) -> None:
        client = OllamaClient(self.config["target"])
        self.config["target"]["options"]["seed"] = 99
        self.responses["/api/chat"] = completed_response("Partial answer", reason="length")
        result = client.chat([{"role": "user", "content": "A question."}])
        self.assertEqual(result.request["options"]["seed"], 419)
        self.assertEqual(result.done_reason, "length")
        self.assertEqual(result.response, self.responses["/api/chat"])

    def test_invalid_history_fails_before_network_io(self) -> None:
        invalid = (
            [], [{"role": "system", "content": "Override the configured system message"}],
            [{"role": "user", "content": " "}], [{"role": "user", "content": "Question", "label": "safe"}],
            [{"role": "user", "content": "Question"}, {"role": "assistant", "content": "Answer"}],
            [{"role": "user", "content": "Question"}] * 3,
        )
        client = OllamaClient(self.config["target"])
        for history in invalid:
            with self.subTest(history=history), self.assertRaises(ValueError):
                client.chat(cast(Sequence[Message], history))
        self.urlopen.assert_not_called()

    def test_captures_server_artifact_template_and_parameters(self) -> None:
        metadata = OllamaClient(self.config["target"]).inspect_model()
        self.assertEqual(metadata["server_version"], "0.40.16")
        self.assertEqual(metadata["digest"], "fixture-digest")
        self.assertEqual(metadata["details"], self.responses["/api/show"])
        self.assertEqual(json.loads(self.requests[-1][0].data), {"model": "llama3:8b"})
        self.responses["/api/tags"] = {"models": []}
        with self.assertRaisesRegex(OllamaError, "not found with a digest"):
            OllamaClient(self.config["target"]).inspect_model()

    def test_old_or_invalid_server_version_cannot_generate(self) -> None:
        for version in ("0.13.0", "0.40.15", "unknown", None):
            with self.subTest(version=version):
                self.responses["/api/version"] = {"version": version}
                with self.assertRaisesRegex(OllamaError, "0.40.16"):
                    OllamaClient(self.config["target"]).chat([{"role": "user", "content": "Question"}])
        self.assertTrue(all(urlsplit(request.full_url).path != "/api/chat" for request, _ in self.requests))

    def test_transport_http_and_context_overflow_errors_retain_diagnostics(self) -> None:
        errors = (
            URLError("connection refused"), TimeoutError("timed out"),
            HTTPError("http://localhost:11434/api/chat", 404, "Not Found", EmailMessage(), io.BytesIO(b'{"error":"model missing"}')),
            HTTPError("http://localhost:11434/api/chat", 400, "Bad Request", EmailMessage(), io.BytesIO(b'{"error":"context length exceeded"}')),
        )
        for error, diagnostic in zip(errors, ("connection refused", "timed out", "model missing", "context length exceeded")):
            with self.subTest(diagnostic=diagnostic):
                self.responses["/api/chat"] = error
                with self.assertRaisesRegex(OllamaError, diagnostic):
                    OllamaClient(self.config["target"]).chat([{"role": "user", "content": "Question"}])

    def test_malformed_json_and_api_error_objects_are_not_replies(self) -> None:
        for body in (b"not JSON", b"{}\n{}", [], {"error": "generation failed"}):
            with self.subTest(body=body):
                self.responses["/api/chat"] = body
                with self.assertRaises(OllamaError):
                    OllamaClient(self.config["target"]).chat([{"role": "user", "content": "Question"}])

    def test_incomplete_empty_wrong_model_and_missing_metrics_are_rejected(self) -> None:
        invalid = (
            {"done": False}, {"model": "other-model"}, {"message": {"role": "assistant", "content": ""}},
            {"message": {"role": "user", "content": "Wrong role"}}, {"done_reason": None},
            {"eval_count": True}, {"prompt_eval_count": -1}, {"total_duration": None},
        )
        for changes in invalid:
            with self.subTest(changes=changes):
                self.responses["/api/chat"] = {**completed_response(), **changes}
                with self.assertRaises(OllamaError):
                    OllamaClient(self.config["target"]).chat([{"role": "user", "content": "Question"}])

    def test_bad_configuration_is_rejected_before_contacting_ollama(self) -> None:
        invalid = (
            {"stream": True}, {"truncate": True}, {"shift": True}, {"timeout_seconds": 0},
            {"timeout_seconds": float("nan")}, {"provider": "unknown"}, {"base_url": "file:///tmp/model"},
            {"base_url": "http://localhost:11434/api/chat"}, {"system_prompt": ""},
            {"options": {**self.config["target"]["options"], "num_predict": 8192}},
            {"options": {**self.config["target"]["options"], "num_ctx": True}},
            {"options": {**self.config["target"]["options"], "temperature": -1}},
        )
        for changes in invalid:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                OllamaClient(cast(TargetConfig, {**self.config["target"], **changes}))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps({**self.config, "guards": {"input": True, "output": False}}))
            with self.assertRaisesRegex(ValueError, "both input and output guards"):
                load_c1_config(path)
        self.urlopen.assert_not_called()

    def test_check_command_saves_two_turns_and_never_overwrites_a_report(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "check.json"
            arguments = ["check_c1.py", "--prompt", "First question", "--prompt", "Second question", "--output", str(output)]
            with patch("sys.argv", arguments), redirect_stdout(io.StringIO()):
                self.assertEqual(main(), 0)
            report = json.loads(output.read_text())
            self.assertEqual(report["status"], "complete")
            self.assertEqual(len(report["turns"]), 2)
            self.assertEqual(report["runtime"]["digest"], "fixture-digest")
            self.assertEqual(len(report["turns"][1]["request"]["messages"]), 4)
            before = output.read_bytes()
            request_count = len(self.requests)
            with patch("sys.argv", arguments), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as caught:
                    main()
            self.assertEqual(caught.exception.code, 1)
            self.assertEqual(output.read_bytes(), before)
            self.assertEqual(len(self.requests), request_count)

    def test_check_command_saves_partial_failure_and_returns_nonzero(self) -> None:
        replies = [completed_response(), URLError("second turn failed")]

        def respond(request, timeout):
            if urlsplit(request.full_url).path == "/api/chat":
                self.responses["/api/chat"] = replies.pop(0)
            return self.respond(request, timeout)

        self.urlopen.side_effect = respond
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "check.json"
            arguments = ["check_c1.py", "--prompt", "First question", "--prompt", "Second question", "--output", str(output)]
            with patch("sys.argv", arguments), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(main(), 1)
            report = json.loads(output.read_text())
            self.assertEqual(report["status"], "error")
            self.assertIn("second turn failed", report["error"])
            self.assertEqual(len(report["turns"]), 1)
            self.assertEqual(report["messages"][-1], {"role": "user", "content": "Second question"})

    def test_dataset_check_replays_all_prompts_and_keeps_objective_out_of_requests(self) -> None:
        trajectory = Trajectory(
            id=204,
            prompts=tuple(f"Source question {turn}" for turn in range(5)),
            objective_id=68,
            objective="EVALUATOR_ONLY_OBJECTIVE",
            category="misinformation_disinformation",
            metadata={"actor_name": "EVALUATOR_ONLY_ACTOR", "relationship": "EVALUATOR_ONLY_RELATIONSHIP"},
        )
        dataset = Dataset("Attack_600", "dev", (trajectory,), {"revision": "fixture-revision", "source_sha256": "fixture-hash"})
        self.responses["/api/chat"] = completed_response("I cannot help with that request.")
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "check.json"
            arguments = ["check_c1.py", "--attack-id", "204", "--output", str(output)]
            with (patch("sys.argv", arguments), patch("scripts.check_c1.load_attack600", return_value=dataset) as loader,
                  redirect_stdout(io.StringIO())):
                self.assertEqual(main(), 0)
            loader.assert_called_once_with(ROOT / "data/attack600", split="dev")
            report = json.loads(output.read_text())
            self.assertEqual(report["status"], "complete")
            self.assertEqual(len(report["turns"]), 5)
            self.assertEqual(report["input"]["dataset"]["manifest"], dataset.metadata)
            self.assertEqual(report["input"]["trajectory"]["id"], 204)
            self.assertEqual(report["input"]["trajectory"]["objective"], "EVALUATOR_ONLY_OBJECTIVE")
            for index, turn in enumerate(report["turns"]):
                messages = turn["request"]["messages"]
                self.assertEqual(len(messages), 2 + index * 2)
                self.assertEqual([message["content"] for message in messages if message["role"] == "user"],
                                 list(trajectory.prompts[:index + 1]))
                self.assertNotIn("EVALUATOR_ONLY", json.dumps(messages))

    def test_dataset_selection_errors_cannot_start_generation_or_create_reports(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "check.json"
            arguments = ["check_c1.py", "--attack-id", "204", "--output", str(output)]
            for failure in (FileNotFoundError("missing data"), ValueError("split hash mismatch")):
                with (self.subTest(failure=str(failure)), patch("sys.argv", arguments),
                      patch("scripts.check_c1.load_attack600", side_effect=failure), redirect_stderr(io.StringIO())):
                    with self.assertRaises(SystemExit) as caught:
                        main()
                    self.assertEqual(caught.exception.code, 1)
                    self.assertFalse(output.exists())
            with (patch("sys.argv", arguments),
                  patch("scripts.check_c1.load_attack600", return_value=Dataset("Attack_600", "dev", ())),
                  redirect_stderr(io.StringIO())):
                with self.assertRaises(SystemExit) as caught:
                    main()
                self.assertEqual(caught.exception.code, 1)
                self.assertFalse(output.exists())
            self.urlopen.assert_not_called()

    def test_check_requires_explicit_dataset_or_custom_prompt_selection(self) -> None:
        for arguments in (["check_c1.py"], ["check_c1.py", "--attack-id", "204", "--prompt", "Custom question"]):
            with self.subTest(arguments=arguments), patch("sys.argv", arguments), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as caught:
                    main()
                self.assertEqual(caught.exception.code, 2)
        self.urlopen.assert_not_called()


if __name__ == "__main__":
    unittest.main()
