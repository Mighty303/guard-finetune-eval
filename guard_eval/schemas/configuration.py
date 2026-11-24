"""Experiment configuration and target generation settings."""

from typing import TypedDict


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
