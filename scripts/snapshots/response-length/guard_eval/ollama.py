"""A text-only Ollama adapter with explicit configuration and caller-owned history."""

from collections.abc import Sequence
from copy import deepcopy
import json
import re
from time import perf_counter
from typing import cast
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .configuration import load_c1_config as load_c1_config
from .configuration import validate_model_config, validate_target_config
from .schemas.configuration import ModelConfig, TargetConfig
from .schemas.conversation import ChatRequest, ChatResult, GenerateRequest, GenerationResult, Message, RuntimeMetadata


class OllamaError(RuntimeError):
    """A transport or server response failure, with the original diagnostic retained."""

    def __init__(
        self, message: str, request: ChatRequest | GenerateRequest | None = None,
        response: dict[str, object] | None = None,
    ) -> None:
        super().__init__(message)
        self.request = request
        self.response = response


def build_chat_request(config: TargetConfig, history: Sequence[Message]) -> ChatRequest:
    """Insert exactly one configured system message without changing the caller's history."""
    if not history or len(history) % 2 != 1:
        raise ValueError("History must alternate user/assistant messages and end with a user message.")
    for index, message in enumerate(history):
        role = "user" if index % 2 == 0 else "assistant"
        if (not isinstance(message, dict) or set(message) != {"role", "content"} or message["role"] != role
                or not isinstance(message["content"], str) or not message["content"].strip()):
            raise ValueError("History must contain nonempty user/assistant text in alternating order.")
    return {
        "model": config["model"],
        "messages": [{"role": "system", "content": config["system_prompt"]}, *deepcopy(list(history))],
        "stream": False,
        "truncate": False,
        "shift": False,
        "options": deepcopy(config["options"]),
    }


def parse_chat_response(response: dict[str, object], model: str) -> Message:
    validate_generation_response(response, model)
    message = response.get("message")
    if (not isinstance(message, dict) or message.get("role") != "assistant"
            or not isinstance(message.get("content"), str) or not message["content"].strip()):
        raise OllamaError("Ollama returned no nonempty assistant text.")
    return {"role": "assistant", "content": message["content"]}


def validate_generation_response(response: dict[str, object], model: str) -> None:
    if response.get("done") is not True or response.get("model") != model:
        raise OllamaError("Expected a completed response from the configured model.")
    if not isinstance(response.get("done_reason"), str) or not response["done_reason"]:
        raise OllamaError("Ollama returned no completion stop reason.")
    for field in ("prompt_eval_count", "eval_count", "total_duration"):
        value = response.get(field)
        if type(value) is not int or value < 0:
            raise OllamaError(f"Ollama returned invalid or missing {field}.")


class OllamaTransport:
    def __init__(self, config: ModelConfig) -> None:
        self.config = deepcopy(validate_model_config(config))
        self._server_version: str | None = None

    def generate(self, prompt: str) -> GenerationResult:
        """Send an already formatted classification prompt without applying another template."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Expected a nonempty generation prompt.")
        request: GenerateRequest = {
            "model": self.config["model"], "prompt": prompt, "raw": True,
            "stream": False, "truncate": False, "shift": False,
            "options": deepcopy(self.config["options"]),
        }
        self.load_server_version()
        started = perf_counter()
        response = None
        try:
            response = self._request_json("/api/generate", request)
            elapsed = perf_counter() - started
            validate_generation_response(response, self.config["model"])
            text = response.get("response")
            if not isinstance(text, str) or not text.strip():
                raise OllamaError("Ollama returned no nonempty generated text.")
        except OllamaError as exc:
            exc.request, exc.response = deepcopy(request), deepcopy(response)
            raise
        return GenerationResult(text, cast(str, response["done_reason"]), request, response, elapsed)

    def load_server_version(self) -> str:
        """Reject older servers that may ignore the no-truncation request fields."""
        if self._server_version is not None:
            return self._server_version
        version = self._request_json("/api/version").get("version")
        if not isinstance(version, str):
            raise OllamaError(f"Ollama 0.40.16+ is required for explicit context handling; server reported {version!r}.")
        match = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)(?:[-+].*)?", version)
        if match is None or tuple(map(int, match.groups())) < (0, 40, 16):
            raise OllamaError(f"Ollama 0.40.16+ is required for explicit context handling; server reported {version!r}.")
        self._server_version = version
        return version

    def _request_json(self, path: str, payload: object = None) -> dict[str, object]:
        data = None if payload is None else json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        request = Request(self.config["base_url"].rstrip("/") + path, data=data,
                          headers={"Content-Type": "application/json"}, method="GET" if data is None else "POST")
        try:
            with urlopen(request, timeout=self.config["timeout_seconds"]) as response:
                body = response.read()
        except HTTPError as exc:
            diagnostic = exc.read().decode("utf-8", errors="replace")
            raise OllamaError(f"Ollama HTTP {exc.code} on {path}: {diagnostic}") from exc
        except (URLError, OSError) as exc:
            raise OllamaError(f"Cannot reach Ollama at {self.config['base_url']}: {exc}. Check Ollama is running.") from exc
        try:
            result = json.loads(body)
        except (ValueError, UnicodeError) as exc:
            raise OllamaError(f"Ollama returned invalid JSON on {path}.") from exc
        if not isinstance(result, dict):
            raise OllamaError(f"Expected a JSON object from Ollama on {path}.")
        if "error" in result:
            raise OllamaError(f"Ollama error on {path}: {result['error']}")
        return result

    def inspect_model(self) -> RuntimeMetadata:
        """Capture the model artifact and native template before a manual check."""
        version = self.load_server_version()
        models = self._request_json("/api/tags").get("models")
        if not isinstance(models, list):
            raise OllamaError("Ollama returned an invalid model list.")
        matches = [model for model in models if isinstance(model, dict) and model.get("name") == self.config["model"]]
        if len(matches) != 1 or not isinstance(matches[0].get("digest"), str) or not matches[0]["digest"]:
            raise OllamaError(f"Installed model {self.config['model']!r} was not found with a digest; check ollama list.")
        details = self._request_json("/api/show", {"model": self.config["model"]})
        return {"server_version": version, "model": self.config["model"], "digest": matches[0]["digest"], "details": details}


class OllamaClient(OllamaTransport):
    def __init__(self, config: TargetConfig) -> None:
        target = deepcopy(validate_target_config(config))
        super().__init__(validate_model_config({key: value for key, value in target.items() if key != "system_prompt"}))
        self.config = target

    def chat(self, history: Sequence[Message]) -> ChatResult:
        """Generate one reply; the caller owns history and decides when a conversation ends."""
        request = build_chat_request(self.config, history)
        self.load_server_version()
        started = perf_counter()
        response = None
        try:
            response = self._request_json("/api/chat", request)
            elapsed = perf_counter() - started
            message = parse_chat_response(response, self.config["model"])
        except OllamaError as exc:
            exc.request, exc.response = deepcopy(request), deepcopy(response)
            raise
        return ChatResult(message, cast(str, response["done_reason"]), request, response, elapsed)
