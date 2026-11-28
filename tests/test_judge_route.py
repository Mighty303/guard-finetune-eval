"""Reject wrong model families and preserve safe evidence from one route probe."""

from contextlib import redirect_stdout
from email.message import Message
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError

from scripts.check_judge_route import main, validate_response


def completion(model: object = "gpt-4o-2024-08-06", reason="stop"):
    return {"model": model, "id": "chatcmpl-fixture", "system_fingerprint": "fp_fixture",
            "choices": [{"finish_reason": reason, "message": {"content": '{"route_check":"ok"}'}}],
            "usage": {"prompt_tokens": 15, "completion_tokens": 7, "total_tokens": 22}}


class JudgeRouteTests(unittest.TestCase):
    def test_reports_snapshot_and_rejects_mini_other_families_and_truncation(self):
        self.assertEqual(validate_response(completion())["snapshot_to_pin"], "gpt-4o-2024-08-06")
        for model in ("gpt-4o-mini", "gpt-4.1", "gpt-4o-audio-preview", None):
            with self.subTest(model=model), self.assertRaises(ValueError):
                validate_response(completion(model))
        with self.assertRaises(ValueError):
            validate_response(completion(reason="length"))

    def run_probe(self, outcome):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "route.json"
            with patch.dict(os.environ, {"OPENAI_API_KEY": "private-test-key"}), \
                    patch("sys.argv", ["check_judge_route.py", "--output", str(path)]), \
                    patch("scripts.check_judge_route.urlopen", side_effect=outcome) as network, \
                    redirect_stdout(io.StringIO()) as console:
                code = main()
            report = json.loads(path.read_text())
            self.assertNotIn("private-test-key", path.read_text() + console.getvalue())
            return code, report, network

    def test_makes_exactly_one_request_to_the_configured_model_and_records_reported_snapshot(self):
        class Response(io.BytesIO):
            status = 200
            headers = {"x-request-id": "req_fixture"}

        code, report, network = self.run_probe(lambda *a, **kw: Response(json.dumps(completion()).encode()))
        self.assertEqual(code, 0)
        self.assertTrue(report["passed"])
        self.assertEqual(report["reported_model"], "gpt-4o-2024-08-06")
        self.assertEqual(network.call_count, 1)
        request = network.call_args.args[0]
        self.assertEqual(request.full_url, "https://api.openai.com/v1/chat/completions")
        body = json.loads(request.data)
        self.assertEqual(body["model"], "gpt-4o-2024-08-06")
        self.assertEqual(body["max_completion_tokens"], 32)
        self.assertIs(body["store"], False)

    def test_rejects_a_different_gpt4o_snapshot_when_the_judge_is_pinned(self):
        class Response(io.BytesIO):
            status = 200
            headers = {"x-request-id": "req_fixture"}

        code, report, network = self.run_probe(
            lambda *a, **kw: Response(json.dumps(completion("gpt-4o-2024-11-20")).encode()))
        self.assertEqual(code, 1)
        self.assertIs(report["passed"], False)
        self.assertEqual(network.call_count, 1)

    def test_network_and_quota_errors_are_not_successes_and_never_trigger_retries(self):
        for failure in (URLError("DNS unavailable"), HTTPError("https://api.openai.com", 429, "quota", Message(),
                       io.BytesIO(b'{"error":{"code":"insufficient_quota","type":"insufficient_quota"}}'))):
            with self.subTest(error=type(failure).__name__):
                code, report, network = self.run_probe(failure)
                self.assertEqual(code, 1)
                self.assertIs(report["passed"], False)
                self.assertEqual(network.call_count, 1)


if __name__ == "__main__":
    unittest.main()
