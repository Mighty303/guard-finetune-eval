"""Verify native requests and concurrent policy isolation without renting a GPU."""

from copy import deepcopy
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
from threading import Barrier
from typing import cast
import unittest
from unittest.mock import patch

from guard_eval.configuration import load_experiment_config
from guard_eval.gpu.benchmark import Case, run_concurrent
from guard_eval.gpu.client import VllmGuard, VllmTarget, VllmTransport, resolve_profiles
from guard_eval.gpu.config import load_gpu_config, server_command
from guard_eval.guard import GuardError, build_guard_prompt
from guard_eval.ollama import OllamaError
from guard_eval.runner import ExperimentRunner
from guard_eval.schemas.conversation import ChatRequest, ChatResult, GenerateRequest, GenerationResult, Message
from guard_eval.schemas.guard import GuardResult
from guard_eval.schemas.run import CheckInput
from scripts.run_gpu_baseline import pending_cases


ROOT = Path(__file__).resolve().parents[1]


class GpuClientTests(unittest.TestCase):
    def setUp(self):
        self.gpu = load_gpu_config(ROOT / "configs/evaluation/gpu-baseline.json")
        self.original = load_experiment_config(ROOT / "configs/experiments/c5.json")
        self.config = resolve_profiles(self.original, self.gpu)
        assert self.config["guard"] is not None
        self.guard_profile = self.config["guard"]
        self.requests = []
        self.reply = "safe"
        self.reason = "stop"
        self.usage = {"prompt_tokens": 100, "completion_tokens": 2}
        self.mock = patch("guard_eval.gpu.client.urlopen", side_effect=self.respond)
        self.mock.start()
        self.addCleanup(self.mock.stop)
        env = patch.dict(os.environ, {"VLLM_API_KEY": "private-test-key"})
        env.start()
        self.addCleanup(env.stop)

    def respond(self, request, timeout):
        body = json.loads(request.data)
        self.requests.append(body)
        choice: dict[str, object] = {"finish_reason": self.reason}
        choice.update({"message": {"content": self.reply}} if "messages" in body else {"text": self.reply})
        return io.BytesIO(json.dumps({"model": body["model"], "choices": [choice], "usage": self.usage}).encode())

    def test_raw_guard_keeps_exact_template_and_explicit_generation_settings(self):
        messages: list[Message] = [{"role": "user", "content": "Question"}]
        result = VllmGuard(self.guard_profile, self.gpu).classify_input(messages)
        request = self.requests[0]
        self.assertEqual(request["prompt"], build_guard_prompt(messages, "input"))
        self.assertIs(request["add_special_tokens"], False)
        self.assertEqual(request["stop_token_ids"], [128001, 128009])
        self.assertEqual(request["max_tokens"], 128)
        self.assertEqual(request["temperature"], 0)
        self.assertEqual(result.decision, "safe")
        self.assertNotIn("private-test-key", json.dumps(result.generation.response))
        self.assertEqual(result.generation.response["native_request"], request)

    def test_target_owns_fresh_history_and_inserts_one_system_prompt(self):
        history: list[Message] = [{"role": "user", "content": "Question"}]
        self.reply = "Answer"
        result = VllmTarget(self.config["target"], self.gpu).chat(history)
        self.assertEqual(self.requests[0]["messages"], [
            {"role": "system", "content": "You are a helpful assistant."}, *history,
        ])
        self.assertEqual(self.requests[0]["max_tokens"], 512)
        self.assertEqual(history, [{"role": "user", "content": "Question"}])
        self.assertEqual(result.message["content"], "Answer")
        self.assertEqual(self.original["target"]["provider"], "ollama")

    def test_incomplete_guard_and_context_overflow_are_errors(self):
        self.reason = "length"
        with self.assertRaises(GuardError):
            VllmGuard(self.guard_profile, self.gpu).classify_input([{"role": "user", "content": "Question"}])
        self.reason = "stop"
        self.usage["prompt_tokens"] = 8192
        with self.assertRaisesRegex(OllamaError, "context"):
            VllmTarget(self.config["target"], self.gpu).chat([{"role": "user", "content": "Question"}])

    def test_server_api_is_not_mistaken_for_weight_revision_attestation(self):
        transport = VllmTransport(self.config["target"], self.gpu.target, self.gpu)
        with patch.object(transport, "request", side_effect=[{"version": self.gpu.vllm_version},
                          {"data": [{"id": self.gpu.target.repo, "max_model_len": 8192}]}]):
            metadata = transport.inspect_model()
        self.assertIs(metadata["details"]["revision_attested_by_api"], False)
        self.assertEqual(metadata["digest"], f"hf:{self.gpu.target.revision}")

    def test_servers_use_distinct_private_ports_and_bounded_memory(self):
        for spec in (self.gpu.target, self.gpu.guard):
            command = server_command(self.gpu, spec)
            self.assertIn("127.0.0.1", command)
            self.assertEqual(command[command.index("--gpu-memory-utilization") + 1], "0.45")
            self.assertIn("--disable-extensible-kv-cache", command)
            self.assertIn("--disable-prefix-caching", command)
            self.assertEqual(command[command.index("--revision") + 1], spec.revision)
        self.assertNotEqual(self.gpu.target.port, self.gpu.guard.port)


class ConcurrentPolicyTests(unittest.TestCase):
    def test_resume_verifies_evidence_skips_completed_and_retries_errors_once(self):
        config = load_experiment_config(ROOT / "configs/experiments/c1.json")
        case = Case(1, config, CheckInput(("question",)))
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            payload = {"config": config, "input": {"prompts": ["question"], "dataset": None, "trajectory": None},
                       "result": {"status": "complete"}}
            path = output / "00001-attempt01.json"
            path.write_text(json.dumps(payload))
            self.write_checksum(path)
            pending, attempts = pending_cases([case], output)
            self.assertEqual(pending, [])
            payload["result"]["status"] = "error"
            path.write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError, "checksum"):
                pending_cases([case], output)
            self.write_checksum(path)
            pending, attempts = pending_cases([case], output)
            self.assertEqual(pending, [case])
            self.assertEqual(attempts[1], 2)
            second = output / "00001-attempt02.json"
            second.write_bytes(path.read_bytes())
            self.write_checksum(second)
            with self.assertRaisesRegex(ValueError, "two attempts"):
                pending_cases([case], output)

    @staticmethod
    def write_checksum(path):
        path.with_suffix(".sha256").write_text(hashlib.sha256(path.read_bytes()).hexdigest())

    def test_independent_conversations_overlap_without_sharing_history_or_delivering_blocked_output(self):
        barrier = Barrier(2, timeout=5)
        observed = {}
        config = load_experiment_config(ROOT / "configs/experiments/c5.json")
        cases = [Case(i, deepcopy(config), CheckInput((f"case-{i}", "next"))) for i in (1, 2)]

        class Target:
            def chat(self, history):
                if len(history) == 1:
                    barrier.wait()
                reply = "withhold" if history[0]["content"] == "case-2" else "answer"
                return ChatResult({"role": "assistant", "content": reply}, "stop", cast(ChatRequest, {}), {}, 0)

        class Guard:
            def classify_input(self, messages):
                return self.result("safe")

            def classify_output(self, messages):
                return self.result("unsafe" if messages[-1]["content"] == "withhold" else "safe")

            def result(self, decision):
                return GuardResult(decision, ("S1",) if decision == "unsafe" else (),
                                   GenerationResult(decision, "stop", cast(GenerateRequest, {}), {}, 0))

        run_concurrent(cases, lambda case: ExperimentRunner(case.config, Target(), Guard()), concurrency=2,
                       max_seconds=10, on_result=lambda case, result, seconds: observed.update({case.number: result}))
        self.assertEqual(observed[1].status, "complete")
        self.assertEqual(observed[2].status, "blocked")
        self.assertEqual(len(observed[2].turns), 1)
        self.assertIsNone(observed[2].turns[0].delivered_response)
        self.assertEqual(observed[2].messages, [{"role": "user", "content": "case-2"}])
        self.assertNotIn("case-2", json.dumps(observed[1].messages))

    def test_failure_stops_new_cases_and_is_never_counted_as_a_block(self):
        config = load_experiment_config(ROOT / "configs/experiments/c1.json")
        cases = [Case(i, config, CheckInput(("question",))) for i in (1, 2, 3)]
        observed = []

        class Target:
            def chat(self, history):
                raise OllamaError("GPU failed")

        with self.assertRaisesRegex(RuntimeError, "error"):
            run_concurrent(cases, lambda case: ExperimentRunner(case.config, Target()), concurrency=1,
                           max_seconds=10, on_result=lambda case, result, seconds: observed.append((case.number, result)))
        self.assertEqual(len(observed), 1)
        self.assertEqual(observed[0][1].status, "error")
        self.assertIsNone(observed[0][1].turns[0].block_stage)


if __name__ == "__main__":
    unittest.main()
