"""Messages, native Ollama requests, and generation results."""

from dataclasses import dataclass
from typing import Literal, TypedDict

from .configuration import GenerationOptions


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


class GenerateRequest(TypedDict):
    model: str
    prompt: str
    raw: bool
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


@dataclass(frozen=True)
class GenerationResult:
    text: str
    done_reason: str
    request: GenerateRequest
    response: dict[str, object]
    elapsed_seconds: float
