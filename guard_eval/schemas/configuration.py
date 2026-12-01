"""Experiment configuration and target generation settings."""

from typing import Literal, TypedDict


class GenerationOptions(TypedDict):
    temperature: float
    seed: int
    num_ctx: int
    num_predict: int
    repeat_penalty: float


class ModelConfig(TypedDict):
    provider: str
    base_url: str
    model: str
    stream: bool
    truncate: bool
    shift: bool
    timeout_seconds: float
    options: GenerationOptions


class TargetConfig(ModelConfig):
    system_prompt: str


ExperimentId = Literal["C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9", "C10"]
EXPERIMENT_IDS: tuple[ExperimentId, ...] = ("C1", "C2", "C3", "C4", "C5")
InputGuardMode = Literal["none", "latest", "history"]
OutputGuardMode = Literal["none", "history"]


class ExperimentDefinition(TypedDict):
    id: ExperimentId
    target: str
    guard: str | None
    input_guard: InputGuardMode
    output_guard: OutputGuardMode


class ExperimentConfig(TypedDict):
    id: ExperimentId
    target: TargetConfig
    guard: ModelConfig | None
    input_guard: InputGuardMode
    output_guard: OutputGuardMode


class GuardConfig(TypedDict):
    input: bool
    output: bool


class C1Config(TypedDict):
    id: str
    description: str
    target: TargetConfig
    guards: GuardConfig
