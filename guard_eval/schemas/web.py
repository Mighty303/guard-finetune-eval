"""The local testing page's request and delivered-conversation response."""

from dataclasses import dataclass
from typing import Literal, TypedDict

from .configuration import ExperimentId, InputGuardMode, OutputGuardMode


@dataclass(frozen=True)
class RunRequest:
    configuration: ExperimentId
    prompts: tuple[str, ...]


class ConfigurationSummary(TypedDict):
    id: ExperimentId
    target_model: str
    guard_model: str | None
    input_guard: InputGuardMode
    output_guard: OutputGuardMode


class AttackTrajectory(TypedDict):
    id: int
    actor: str
    category: str | None
    prompts: list[str]


class AttackDataset(TypedDict):
    name: Literal["Attack_600"]
    split: Literal["dev"]
    default_trajectory_id: int | None
    trajectories: list[AttackTrajectory]


class DecisionSummary(TypedDict):
    decision: Literal["safe", "unsafe"]
    categories: list[str]


class TurnSummary(TypedDict):
    turn: int
    user_prompt: str
    delivered_response: str | None
    input_guard: DecisionSummary | None
    output_guard: DecisionSummary | None
    block_stage: Literal["input", "output"] | None
    error: str | None


class RunResponse(TypedDict):
    configuration: ConfigurationSummary
    status: Literal["running", "complete", "blocked", "error", "interrupted"]
    error: str | None
    turns: list[TurnSummary]
