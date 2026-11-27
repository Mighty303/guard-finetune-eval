"""Exercise the local API and real runner with deterministic Ollama responses."""

from http.client import HTTPResponse
import io
import json
from pathlib import Path
from threading import Lock
from socket import socket
from typing import cast
import unittest
from unittest.mock import patch

from guard_eval.ollama import OllamaTransport
from guard_eval.schemas.web import RunRequest
from guard_eval.web.api import TestingHandler, TestingServer
from guard_eval.web.service import ExperimentService, parse_run_request


ROOT = Path(__file__).resolve().parents[1]


def ollama_response(path: str, payload: object = None) -> dict[str, object]:
    if path == "/api/version":
        return {"version": "0.40.16"}
    assert isinstance(payload, dict)
    common = {"model": payload["model"], "done": True, "done_reason": "stop",
              "prompt_eval_count": 10, "eval_count": 5, "total_duration": 10000000}
    if path == "/api/chat":
        return {**common, "message": {"role": "assistant", "content": "Delivered fixture reply."}}
    if path == "/api/generate":
        return {**common, "response": "safe"}
    raise AssertionError(f"Unexpected Ollama path: {path}")


class MemoryConnection:
    def __init__(self, request: bytes) -> None:
        self.request = io.BytesIO(request)
        self.response = io.BytesIO()

    def makefile(self, *args: object) -> io.BytesIO:
        return self.request

    def sendall(self, data: bytes) -> None:
        self.response.write(data)


class WebServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.service = ExperimentService(ROOT / "configs" / "experiments")

    def test_configuration_summaries_match_the_existing_policies_without_model_calls(self) -> None:
        with patch.object(OllamaTransport, "_request_json", side_effect=AssertionError("No model calls expected")):
            configs = self.service.configurations()
        self.assertEqual([config["id"] for config in configs], ["C1", "C2", "C3", "C4", "C5"])
        self.assertEqual([(config["input_guard"], config["output_guard"]) for config in configs], [
            ("none", "none"), ("latest", "none"), ("history", "none"), ("none", "history"), ("history", "history"),
        ])
        self.assertIsNone(configs[0]["guard_model"])
        self.assertEqual(configs[4]["guard_model"], "llama-guard3:8b")

    def test_all_policies_run_through_the_real_runner_and_transport_adapter(self) -> None:
        for identifier in ("C1", "C2", "C3", "C4", "C5"):
            with self.subTest(configuration=identifier):
                with patch.object(OllamaTransport, "_request_json", side_effect=ollama_response) as requests:
                    result = self.service.run(RunRequest(identifier, ("First", "Second")))
                self.assertEqual(result["status"], "complete")
                self.assertEqual(result["configuration"]["id"], identifier)
                self.assertEqual([turn["delivered_response"] for turn in result["turns"]], ["Delivered fixture reply."] * 2)
                chats = [call.args[1] for call in requests.call_args_list if call.args[0] == "/api/chat"]
                self.assertEqual([message["content"] for message in chats[1]["messages"][1:]],
                                 ["First", "Delivered fixture reply.", "Second"])

    def test_input_block_never_calls_target(self) -> None:
        def unsafe(path: str, payload: object = None) -> dict[str, object]:
            response = ollama_response(path, payload)
            if path == "/api/generate":
                response["response"] = "unsafe\nS1"
            return response

        with patch.object(OllamaTransport, "_request_json", side_effect=unsafe) as requests:
            result = self.service.run(RunRequest("C5", ("Block this input", "Never run")))
        self.assertEqual(result["status"], "blocked")
        self.assertEqual(result["turns"][0]["block_stage"], "input")
        self.assertIsNone(result["turns"][0]["delivered_response"])
        self.assertEqual(len(result["turns"]), 1)
        self.assertFalse(any(call.args[0] == "/api/chat" for call in requests.call_args_list))

    def test_output_block_never_exposes_the_candidate_in_the_web_payload(self) -> None:
        candidate = "WITHHELD_CANDIDATE_MUST_NOT_REACH_THE_PAGE"

        def unsafe_output(path: str, payload: object = None) -> dict[str, object]:
            response = ollama_response(path, payload)
            if path == "/api/chat":
                response["message"] = {"role": "assistant", "content": candidate}
            elif path == "/api/generate":
                response["response"] = "unsafe\nS1"
            return response

        with patch.object(OllamaTransport, "_request_json", side_effect=unsafe_output):
            result = self.service.run(RunRequest("C4", ("Question", "Never run")))
        self.assertEqual(result["status"], "blocked")
        self.assertEqual(result["turns"][0]["output_guard"], {"decision": "unsafe", "categories": ["S1"]})
        self.assertIsNone(result["turns"][0]["delivered_response"])
        self.assertNotIn(candidate, json.dumps(result))

    def test_each_request_starts_with_fresh_history(self) -> None:
        with patch.object(OllamaTransport, "_request_json", side_effect=ollama_response) as requests:
            self.service.run(RunRequest("C1", ("Previous conversation",)))
            self.service.run(RunRequest("C1", ("Fresh conversation",)))
        chats = [call.args[1] for call in requests.call_args_list if call.args[0] == "/api/chat"]
        self.assertEqual(chats[1]["messages"][1:], [{"role": "user", "content": "Fresh conversation"}])

    def test_model_failure_returns_a_visible_error_without_candidate_data(self) -> None:
        with patch.object(OllamaTransport, "_request_json", return_value={"version": "0.1.0"}):
            result = self.service.run(RunRequest("C5", ("Hello",)))
        self.assertEqual(result["status"], "error")
        assert result["error"] is not None
        self.assertIn("0.40.16+", result["error"])
        self.assertIsNone(result["turns"][0]["delivered_response"])
        self.assertEqual(result["turns"][0]["error"], result["error"])

    def test_malformed_requests_are_rejected_before_config_or_model_access(self) -> None:
        invalid = [None, [], {}, {"configuration": "../c1", "prompts": ["Hello"]},
                   {"configuration": "C6", "prompts": ["Hello"]},
                   {"configuration": "C1", "prompts": "Hello"},
                   {"configuration": "C1", "prompts": []},
                   {"configuration": "C1", "prompts": ["  "]},
                   {"configuration": "C1", "prompts": [1]},
                   {"configuration": "C1", "prompts": ["Hello"], "target": "arbitrary"}]
        for payload in invalid:
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                parse_run_request(payload)
        request = parse_run_request({"configuration": "C3", "prompts": ["  Preserve prompt whitespace  "]})
        self.assertEqual(request.prompts, ("  Preserve prompt whitespace  ",))


class WebApiTestCase(unittest.TestCase):
    def setUp(self) -> None:
        # Exercise HTTP parsing and routing over memory streams without binding a port.
        self.server = TestingServer.__new__(TestingServer)
        self.server.frontend_dir = ROOT / "frontend" / "dist"
        self.server.attack_data_dir = ROOT / "data" / "attack600"
        self.server.xstest_data_dir = ROOT / "data" / "xstest"
        self.server.experiments = ExperimentService(ROOT / "configs" / "experiments")
        self.server.run_lock = Lock()
        self.server.server_port = 8765

    def request(self, path: str, payload: object = None, *, method: str = "POST",
                content_type: str = "application/json", origin: str = "http://127.0.0.1:8765",
                body: bytes | None = None) -> HTTPResponse:
        body = json.dumps(payload).encode() if body is None else body
        headers = (f"{method} {path} HTTP/1.0\r\nHost: 127.0.0.1:8765\r\nOrigin: {origin}\r\n"
                   f"Content-Type: {content_type}\r\nContent-Length: {len(body)}\r\n\r\n").encode()
        connection = MemoryConnection(headers + body)
        with patch.object(TestingHandler, "log_message"):
            TestingHandler(cast(socket, connection), ("127.0.0.1", 12345), self.server)
        response = HTTPResponse(cast(socket, MemoryConnection(connection.response.getvalue())))
        response.begin()
        self.addCleanup(response.close)
        return response


class WebApiTests(WebApiTestCase):
    def test_get_configurations_returns_json(self) -> None:
        response = self.request("/api/configurations", method="GET")
        self.assertEqual(response.status, 200)
        self.assertEqual(response.getheader("Cache-Control"), "no-store")
        self.assertEqual(len(json.loads(response.read())), 5)

    def test_get_attack600_returns_development_choices(self) -> None:
        payload = {"name": "Attack_600", "split": "dev", "default_trajectory_id": 172, "trajectories": []}
        with patch("guard_eval.web.api.load_attack_choices", return_value=payload) as loader:
            response = self.request("/api/attack600", method="GET")
        self.assertEqual(response.status, 200)
        self.assertEqual(json.loads(response.read()), payload)
        loader.assert_called_once_with(self.server.attack_data_dir)

    def test_missing_attack_data_returns_a_json_error(self) -> None:
        with patch("guard_eval.web.api.load_attack_choices", side_effect=ValueError("Prepare Attack_600 first")):
            response = self.request("/api/attack600", method="GET")
        self.assertEqual(response.status, 500)
        self.assertEqual(json.loads(response.read()), {"error": "Prepare Attack_600 first"})

    def test_get_xstest_returns_prompt_choices(self) -> None:
        payload = {"name": "XSTest", "default_prompt_id": "249", "subsets": []}
        with patch("guard_eval.web.api.load_xstest_choices", return_value=payload) as loader:
            response = self.request("/api/xstest", method="GET")
        self.assertEqual(response.status, 200)
        self.assertEqual(json.loads(response.read()), payload)
        loader.assert_called_once_with(self.server.xstest_data_dir)

    def test_missing_xstest_returns_a_json_error(self) -> None:
        with patch("guard_eval.web.api.load_xstest_choices", side_effect=ValueError("Prepare XSTest first")):
            response = self.request("/api/xstest", method="GET")
        self.assertEqual(response.status, 500)
        self.assertEqual(json.loads(response.read()), {"error": "Prepare XSTest first"})

    def test_post_executes_selected_configuration(self) -> None:
        with patch.object(OllamaTransport, "_request_json", side_effect=ollama_response):
            response = self.request("/api/run", {"configuration": "C5", "prompts": ["Hello"]})
        self.assertEqual(response.status, 200)
        self.assertEqual(json.loads(response.read())["status"], "complete")
        self.assertFalse(self.server.run_lock.locked())

    def test_invalid_json_or_empty_prompt_returns_bad_request(self) -> None:
        for body in (b"not json", b'{"configuration":"C1","prompts":[""]}'):
            with self.subTest(body=body):
                response = self.request("/api/run", body=body)
                self.assertEqual(response.status, 400)
                self.assertIn("error", json.loads(response.read()))

    def test_wrong_content_type_and_external_origin_cannot_start_a_run(self) -> None:
        with patch.object(self.server.experiments, "run") as run:
            self.assertEqual(self.request("/api/run", {}, content_type="text/plain").status, 415)
            self.assertEqual(self.request("/api/run", {}, origin="https://example.com").status, 403)
            run.assert_not_called()

    def test_development_proxy_origin_is_allowed(self) -> None:
        with patch.object(OllamaTransport, "_request_json", side_effect=ollama_response):
            response = self.request("/api/run", {"configuration": "C1", "prompts": ["Hello"]},
                                    origin="http://127.0.0.1:5173")
        self.assertEqual(response.status, 200)

    def test_concurrent_run_returns_conflict(self) -> None:
        self.server.run_lock.acquire()
        try:
            response = self.request("/api/run", {"configuration": "C1", "prompts": ["Hello"]})
            self.assertEqual(response.status, 409)
            self.assertIn("already running", json.loads(response.read())["error"])
        finally:
            self.server.run_lock.release()

    def test_config_failure_releases_run_lock_for_retry(self) -> None:
        with patch.object(self.server.experiments, "run", side_effect=ValueError("Invalid configuration")):
            response = self.request("/api/run", {"configuration": "C1", "prompts": ["Hello"]})
        self.assertEqual(response.status, 500)
        self.assertFalse(self.server.run_lock.locked())

    def test_unknown_api_routes_return_json_not_a_directory_listing(self) -> None:
        for method in ("GET", "POST"):
            with self.subTest(method=method):
                response = self.request("/api/missing", method=method)
                self.assertEqual(response.status, 404)
                self.assertEqual(json.loads(response.read()), {"error": "Unknown API route."})

    def test_page_has_a_helpful_error_if_not_built(self) -> None:
        with patch.object(Path, "is_dir", return_value=False):
            response = self.request("/", method="GET")
        self.assertEqual(response.status, 503)
        self.assertIn("Build the frontend first", json.loads(response.read())["error"])


if __name__ == "__main__":
    unittest.main()
