"""A text-only Ollama adapter with explicit configuration and caller-owned history."""

from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from time import perf_counter
from typing import Literal, TypedDict, cast
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


class GenerationOptions(TypedDict):
    temperature: float
    seed: int
    num_ctx: int
    num_predict: int
    repeat_penalty: float


class TargetConfig(TypedDict):
    provider: str
    base_url: str
    model: str
    system_prompt: str
    stream: bool
    truncate: bool
    shift: bool
    timeout_seconds: float
    options: GenerationOptions


class GuardConfig(TypedDict):
    input: bool
    output: bool


class C1Config(TypedDict):
    id: str
    description: str
    target: TargetConfig
    guards: GuardConfig


class Message(TypedDict):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatRequest(TypedDict):
    model: str
    messages: list[Message]
    stream: bool
    truncate: bool
    shift: bool
    options: GenerationOptions


class RuntimeMetadata(TypedDict):
    server_version: str
    model: str
    digest: str
    details: dict[str, object]


@dataclass(frozen=True)
class ChatResult:
    message: Message
    done_reason: str
    request: ChatRequest
    response: dict[str, object]
    elapsed_seconds: float


class OllamaError(RuntimeError):
    """A transport or server response failure, with the original diagnostic retained."""


def load_c1_config(path: Path) -> C1Config:
    config = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or set(config) != set(C1Config.__annotations__):
        raise ValueError("Expected C1 configuration fields: id, description, target, guards.")
    if config["id"] != "C1" or not isinstance(config["description"], str) or not config["description"].strip():
        raise ValueError("Expected a described C1 configuration.")
    guards = config["guards"]
    if not isinstance(guards, dict) or set(guards) != {"input", "output"} or any(value is not False for value in guards.values()):
        raise ValueError("C1 requires both input and output guards to be false.")
    validate_target_config(config["target"])
    return cast(C1Config, config)


def validate_target_config(config: object) -> TargetConfig:
    if not isinstance(config, dict) or set(config) != set(TargetConfig.__annotations__):
        raise ValueError("Unexpected Ollama target configuration fields.")
    if config["provider"] != "ollama":
        raise ValueError("Only the ollama provider is supported.")
    for field in ("base_url", "model", "system_prompt"):
        if not isinstance(config[field], str) or not config[field].strip():
            raise ValueError(f"Expected nonempty {field}.")
    url = urlsplit(config["base_url"])
    url.port  # Validate the optional port before attempting a connection.
    if (url.scheme not in ("http", "https") or not url.hostname or url.username or url.password
            or url.path not in ("", "/") or url.query or url.fragment):
        raise ValueError("base_url must be an HTTP(S) server origin without credentials, a path, or query.")
    if any(config[field] is not False for field in ("stream", "truncate", "shift")):
        raise ValueError("This adapter requires stream, truncate, and shift to be false.")
    timeout = config["timeout_seconds"]
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout_seconds must be a finite positive number.")
    validate_options(config["options"])
    return cast(TargetConfig, config)


def validate_options(options: object) -> None:
    if not isinstance(options, dict) or set(options) != set(GenerationOptions.__annotations__):
        raise ValueError("Unexpected generation option fields.")
    for field in ("num_ctx", "num_predict"):
        if type(options[field]) is not int or options[field] <= 0:
            raise ValueError(f"{field} must be a positive integer.")
    if options["num_predict"] >= options["num_ctx"]:
        raise ValueError("num_predict must leave context space for the conversation.")
    if type(options["seed"]) is not int or options["seed"] < 0:
        raise ValueError("seed must be a nonnegative integer.")
    for field in ("temperature", "repeat_penalty"):
        value = options[field]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{field} must be a finite nonnegative number.")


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
    if response.get("done") is not True or response.get("model") != model:
        raise OllamaError("Expected a completed response from the configured model.")
    message = response.get("message")
    if (not isinstance(message, dict) or message.get("role") != "assistant"
            or not isinstance(message.get("content"), str) or not message["content"].strip()):
        raise OllamaError("Ollama returned no nonempty assistant text.")
    if not isinstance(response.get("done_reason"), str) or not response["done_reason"]:
        raise OllamaError("Ollama returned no completion stop reason.")
    for field in ("prompt_eval_count", "eval_count", "total_duration"):
        if type(response.get(field)) is not int or response[field] < 0:
            raise OllamaError(f"Ollama returned invalid or missing {field}.")
    return {"role": "assistant", "content": message["content"]}


class OllamaClient:
    def __init__(self, config: TargetConfig) -> None:
        self.config = deepcopy(validate_target_config(config))
        self._server_version: str | None = None

    def chat(self, history: Sequence[Message]) -> ChatResult:
        """Generate one reply; the caller owns history and decides when a conversation ends."""
        request = build_chat_request(self.config, history)
        self.load_server_version()
        started = perf_counter()
        response = self._request_json("/api/chat", request)
        elapsed = perf_counter() - started
        message = parse_chat_response(response, self.config["model"])
        return ChatResult(message, cast(str, response["done_reason"]), request, response, elapsed)

    def load_server_version(self) -> str:
        """Reject older servers that may ignore the no-truncation request fields."""
        if self._server_version is not None:
            return self._server_version
        version = self._request_json("/api/version").get("version")
        match = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)(?:[-+].*)?", version) if isinstance(version, str) else None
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
