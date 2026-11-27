"""Verify raw guard requests and shared transport failures without a local model."""

import io
import json
from pathlib import Path
from typing import cast
import unittest
from unittest.mock import patch
from urllib.parse import urlsplit

from guard_eval.configuration import load_experiment_config
from guard_eval.ollama import OllamaError, OllamaTransport


ROOT = Path(__file__).resolve().parents[1]


def generated_response(text: str = "safe", reason: str = "stop") -> dict[str, object]:
    return {
        "model": "llama-guard3:8b",
        "response": text,
        "done": True,
        "done_reason": reason,
        "prompt_eval_count": 325,
        "eval_count": 2,
        "total_duration": 123000000,
        "context": [128000, 271],
    }


class TransportTests(unittest.TestCase):
    def setUp(self) -> None:
        guard = load_experiment_config(ROOT / "configs/experiments/c3.json")["guard"]
        assert guard is not None
        self.config = guard
        self.requests = []
        self.responses = {
            "/api/version": {"version": "0.40.16"},
            "/api/generate": generated_response(),
            "/api/tags": {"models": [{"name": "llama-guard3:8b", "digest": "guard-fixture-digest"}]},
            "/api/show": {"template": "guard-native-template", "parameters": "guard-model-parameters"},
        }
        transport = patch("guard_eval.ollama.urlopen", side_effect=self.respond)
        self.urlopen = transport.start()
        self.addCleanup(transport.stop)

    def respond(self, request, timeout):
        self.requests.append((request, timeout))
        response = self.responses[urlsplit(request.full_url).path]
        body = response if isinstance(response, bytes) else json.dumps(response).encode("utf-8")
        return io.BytesIO(body)

    def test_classification_request_uses_exact_raw_prompt_and_configured_options(self) -> None:
        prompt = "<|begin_of_text|>Native classification prompt: café\n<|start_header_id|>assistant<|end_header_id|>\n\n"
        result = OllamaTransport(self.config).generate(prompt)
        request, timeout = self.requests[-1]
        body = json.loads(request.data)
        self.assertEqual(request.full_url, "http://localhost:11434/api/generate")
        self.assertEqual(request.get_method(), "POST")
        self.assertEqual(request.get_header("Content-type"), "application/json")
        self.assertEqual(timeout, self.config["timeout_seconds"])
        self.assertEqual(body, {
            "model": "llama-guard3:8b",
            "prompt": prompt,
            "raw": True,
            "stream": False,
            "truncate": False,
            "shift": False,
            "options": self.config["options"],
        })
        self.assertEqual(result.request, body)
        self.assertEqual(result.text, "safe")
        self.assertEqual(result.response, self.responses["/api/generate"])
        self.assertGreaterEqual(result.elapsed_seconds, 0)

    def test_calls_keep_independent_requests_and_never_reuse_returned_context(self) -> None:
        transport = OllamaTransport(self.config)
        self.config["options"]["seed"] = 999
        first = transport.generate("First complete classification prompt")
        second = transport.generate("Second complete classification prompt")
        first.request["options"]["num_predict"] = 1
        self.assertEqual(second.request["options"]["num_predict"], 128)
        self.assertEqual(second.request["options"]["seed"], 419)
        generation_bodies = [json.loads(request.data) for request, _ in self.requests if urlsplit(request.full_url).path == "/api/generate"]
        self.assertEqual([body["prompt"] for body in generation_bodies], [
            "First complete classification prompt", "Second complete classification prompt",
        ])
        self.assertTrue(all("context" not in body and "messages" not in body and "system" not in body and "template" not in body
                            for body in generation_bodies))
        self.assertEqual(generation_bodies[0]["options"]["num_predict"], 128)
        self.assertEqual(sum(urlsplit(request.full_url).path == "/api/version" for request, _ in self.requests), 1)

    def test_old_or_invalid_server_fails_before_generation(self) -> None:
        for version in ("0.40.15", "0.13.0", "invalid", None):
            with self.subTest(version=version):
                self.responses["/api/version"] = {"version": version}
                with self.assertRaisesRegex(OllamaError, "0.40.16"):
                    OllamaTransport(self.config).generate("A complete classification prompt")
        self.assertTrue(all(urlsplit(request.full_url).path == "/api/version" for request, _ in self.requests))

    def test_incomplete_or_malformed_generations_cannot_become_classifications(self) -> None:
        changes = (
            {"done": False}, {"model": "llama3:8b"},
            {"response": ""}, {"response": " \n"}, {"response": None},
            {"done_reason": None}, {"done_reason": ""},
            {"prompt_eval_count": True}, {"eval_count": -1}, {"total_duration": None},
        )
        for change in changes:
            with self.subTest(change=change):
                self.responses["/api/generate"] = {**generated_response(), **change}
                with self.assertRaises(OllamaError):
                    OllamaTransport(self.config).generate("A complete classification prompt")
        for body in (b"not JSON", [], {"error": "context length exceeded"}):
            with self.subTest(body=body):
                self.responses["/api/generate"] = body
                with self.assertRaises(OllamaError):
                    OllamaTransport(self.config).generate("A complete classification prompt")

    def test_response_cap_is_exposed_for_the_guard_to_handle(self) -> None:
        self.responses["/api/generate"] = generated_response("unsafe\nS", reason="length")
        result = OllamaTransport(self.config).generate("A complete classification prompt")
        self.assertEqual(result.done_reason, "length")
        self.assertEqual(result.text, "unsafe\nS")
        self.assertEqual(result.response["done_reason"], "length")

    def test_guard_metadata_and_generation_use_the_same_transport(self) -> None:
        transport = OllamaTransport(self.config)
        metadata = transport.inspect_model()
        self.assertEqual(metadata["model"], "llama-guard3:8b")
        self.assertEqual(metadata["server_version"], "0.40.16")
        self.assertEqual(metadata["digest"], "guard-fixture-digest")
        self.assertEqual(metadata["details"], self.responses["/api/show"])
        self.assertEqual(json.loads(self.requests[-1][0].data), {"model": "llama-guard3:8b"})
        transport.generate("A complete classification prompt")
        self.assertEqual([urlsplit(request.full_url).path for request, _ in self.requests], [
            "/api/version", "/api/tags", "/api/show", "/api/generate",
        ])

    def test_empty_or_nontext_prompt_fails_before_network_io(self) -> None:
        transport = OllamaTransport(self.config)
        for prompt in ("", " \n\t", None, ["prompt"]):
            with self.subTest(prompt=prompt), self.assertRaisesRegex(ValueError, "nonempty generation prompt"):
                transport.generate(cast(str, prompt))
        self.urlopen.assert_not_called()


if __name__ == "__main__":
    unittest.main()
