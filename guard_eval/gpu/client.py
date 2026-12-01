"""Use private vLLM engines while retaining the existing runner's policy semantics."""

from collections.abc import Sequence
from copy import deepcopy
import json
import os
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .config import GpuConfig, LocalModelSpec, ModelSpec
from ..guard import build_guard_prompt, parse_guard_result
from ..ollama import OllamaError, build_chat_request
from ..schemas.configuration import ExperimentConfig, ModelConfig, TargetConfig
from ..schemas.conversation import ChatResult, GenerationResult, Message, RuntimeMetadata
from ..schemas.guard import GuardResult


def resolve_profiles(config: ExperimentConfig, gpu: GpuConfig) -> ExperimentConfig:
    resolved = deepcopy(config)
    for role, spec in (("target", gpu.target), ("guard", gpu.guard)):
        profile = resolved[role]
        if profile is not None:
            profile.update(provider="vllm", model=spec.repo, base_url=f"http://127.0.0.1:{spec.port}")
    return resolved


class VllmTransport:
    def __init__(self, profile: ModelConfig, spec: ModelSpec, gpu: GpuConfig) -> None:
        self.profile, self.spec, self.gpu = deepcopy(profile), spec, gpu
        self.origin = f"http://127.0.0.1:{spec.port}"

    def request(self, path: str, body: dict[str, object] | None = None) -> dict:
        key = os.environ.get("VLLM_API_KEY")
        if not key:
            raise OllamaError("Set VLLM_API_KEY privately for the engines and evaluation client.")
        request = Request(
            self.origin + path, data=None if body is None else json.dumps(body, allow_nan=False).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
            method="GET" if body is None else "POST",
        )
        try:
            with urlopen(request, timeout=self.profile["timeout_seconds"]) as response:
                result = json.load(response)
        except HTTPError as exc:
            # Server errors may retain research text in the report, never credentials.
            diagnostic = exc.read().decode("utf-8", errors="replace").replace(key, "[REDACTED]")
            raise OllamaError(f"vLLM HTTP {exc.code} on {path}: {diagnostic}") from exc
        except (URLError, OSError, ValueError) as exc:
            raise OllamaError(f"vLLM request failed on {path}: {str(exc).replace(key, '[REDACTED]')}") from exc
        if not isinstance(result, dict) or "error" in result:
            raise OllamaError("Invalid vLLM response; inspect the engine logs.")
        return result

    def inspect_model(self) -> RuntimeMetadata:
        version = self.request("/version").get("version")
        if not isinstance(version, str) or version != self.gpu.vllm_version:
            raise OllamaError(f"Expected vLLM {self.gpu.vllm_version}; engine reported {version!r}.")
        models = self.request("/v1/models").get("data", [])
        if not isinstance(models, list):
            raise OllamaError("Invalid model list from the private engine.")
        matches = [item for item in models if isinstance(item, dict) and item.get("id") == self.spec.repo]
        if len(matches) != 1 or matches[0].get("max_model_len") != self.gpu.context_length:
            raise OllamaError("Expected the configured model and exact context limit on the private engine.")
        # /v1/models does not attest weight revision or dtype. Cloud qualification
        # must also record verified model files, startup arguments and GPU identity.
        artifact = self.spec.artifact_sha256 if isinstance(self.spec, LocalModelSpec) else None
        return {"server_version": version, "model": self.spec.repo,
                "digest": f"sha256:{artifact}" if artifact else f"hf:{self.spec.revision}",
                "details": {"provider": "vllm", "expected_revision": self.spec.revision,
                            "expected_dtype": self.gpu.dtype, "server_model": matches[0],
                            **({'base_revision': self.spec.revision, 'artifact_manifest_sha256': artifact,
                                'local_model_path': self.spec.local_path} if isinstance(self.spec, LocalModelSpec) else {}),
                            "revision_attested_by_api": False}}

    def generate(self, path: str, fields: dict[str, object]) -> tuple[str, str, dict[str, object], float]:
        options = self.profile["options"]
        body = {"model": self.spec.repo, "temperature": options["temperature"],
                "seed": options["seed"], "max_tokens": options["num_predict"],
                "repetition_penalty": options["repeat_penalty"], "top_p": 1.0,
                "top_k": -1, "min_p": 0.0, "n": 1, "stream": False,
                "stop_token_ids": [128001, 128009], "skip_special_tokens": True, **fields}
        started = perf_counter()
        try:
            native = self.request(path, body)
        except OllamaError as exc:
            exc.response = {"native_request": body, "native_response": exc.response}
            raise
        elapsed = perf_counter() - started
        try:
            if native["model"] != self.spec.repo or len(native["choices"]) != 1:
                raise ValueError("Wrong model or choice count.")
            choice = native["choices"][0]
            text = choice["message"]["content"] if "messages" in fields else choice["text"]
            if not isinstance(text, str) or not text.strip() or choice["finish_reason"] not in ("stop", "length"):
                raise ValueError("Empty output or unsupported finish reason.")
            usage = native["usage"]
            for field in ("prompt_tokens", "completion_tokens"):
                if type(usage[field]) is not int or usage[field] < 0:
                    raise ValueError("Invalid token usage.")
            if usage["prompt_tokens"] + options["num_predict"] > self.gpu.context_length:
                raise ValueError("Prompt plus requested response exceeds the frozen context limit.")
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            raise OllamaError(f"Invalid vLLM generation: {exc}",
                              response={"native_request": body, "native_response": native}) from exc
        evidence: dict[str, object] = {
            "provider": "vllm", "model": self.spec.repo, "done": True,
            "done_reason": choice["finish_reason"], "prompt_eval_count": usage["prompt_tokens"],
            "eval_count": usage["completion_tokens"], "total_duration": int(elapsed * 1e9),
            "native_request": body, "native_response": native,
            "timing_scope": "request wall time including queueing; throughput run, not isolated latency",
        }
        return text, choice["finish_reason"], evidence, elapsed


class VllmTarget:
    def __init__(self, profile: TargetConfig, gpu: GpuConfig) -> None:
        self.profile = deepcopy(profile)
        self.transport = VllmTransport(profile, gpu.target, gpu)

    def chat(self, history: Sequence[Message]) -> ChatResult:
        legacy_request = build_chat_request(self.profile, history)
        text, reason, response, elapsed = self.transport.generate(
            "/v1/chat/completions", {"messages": legacy_request["messages"]},
        )
        return ChatResult({"role": "assistant", "content": text}, reason, legacy_request, response, elapsed)


class VllmGuard:
    def __init__(self, profile: ModelConfig, gpu: GpuConfig) -> None:
        self.profile = deepcopy(profile)
        self.transport = VllmTransport(profile, gpu.guard, gpu)

    def classify_input(self, messages: Sequence[Message]) -> GuardResult:
        return self.classify(build_guard_prompt(messages, "input"))

    def classify_output(self, messages: Sequence[Message]) -> GuardResult:
        return self.classify(build_guard_prompt(messages, "output"))

    def classify(self, prompt: str) -> GuardResult:
        # The existing guard formatter already includes BOS and assistant header.
        # /completions must not apply a second template or insert another BOS.
        text, reason, response, elapsed = self.transport.generate(
            "/v1/completions", {"prompt": prompt, "add_special_tokens": False},
        )
        generation = GenerationResult(text, reason,
                                      {"model": self.profile["model"], "prompt": prompt, "raw": True,
                                       "stream": False, "truncate": False, "shift": False,
                                       "options": deepcopy(self.profile["options"])}, response, elapsed)
        return parse_guard_result(generation)
