"""Selected evaluation inputs, dataset provenance, and saved check reports."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, TypedDict

from .configuration import C1Config
from .conversation import ChatResult, Message, RuntimeMetadata
from .dataset import Trajectory


class DatasetReference(TypedDict):
    name: str
    split: str
    manifest: Mapping[str, object]


@dataclass(frozen=True)
class CheckInput:
    prompts: tuple[str, ...]
    dataset: DatasetReference | None = None
    trajectory: Trajectory | None = None


class CheckReport(TypedDict):
    schema_version: int
    started_at: str
    status: Literal["running", "complete", "error", "interrupted"]
    error: str | None
    config: C1Config
    input: CheckInput
    runtime: RuntimeMetadata | None
    messages: list[Message]
    turns: list[ChatResult]
