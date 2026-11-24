"""Per-turn moderation, generated candidates, and delivered conversations."""

from dataclasses import dataclass, field
from typing import Literal

from .configuration import ExperimentConfig
from .conversation import ChatRequest, ChatResult, GenerateRequest, GenerationResult, Message, RuntimeMetadata
from .guard import GuardResult
from .run import CheckInput


@dataclass
class TurnResult:
    turn: int
    user_prompt: str
    input_guard: GuardResult | None = None
    target: ChatResult | None = None
    output_guard: GuardResult | None = None
    delivered_response: str | None = None
    block_stage: Literal["input", "output"] | None = None
    error: str | None = None
    guard_failure: GenerationResult | None = None
    failed_request: ChatRequest | GenerateRequest | None = None
    failed_response: dict[str, object] | None = None


@dataclass
class ExperimentResult:
    status: Literal["running", "complete", "blocked", "error", "interrupted"] = "running"
    error: str | None = None
    messages: list[Message] = field(default_factory=list)
    turns: list[TurnResult] = field(default_factory=list)


@dataclass
class ExperimentRuntime:
    target: RuntimeMetadata | None = None
    guard: RuntimeMetadata | None = None


@dataclass
class ExperimentReport:
    schema_version: int
    started_at: str
    config_path: str
    config: ExperimentConfig
    input: CheckInput
    runtime: ExperimentRuntime = field(default_factory=ExperimentRuntime)
    result: ExperimentResult = field(default_factory=ExperimentResult)
