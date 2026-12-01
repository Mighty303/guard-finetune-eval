"""Dataset selections and progress shared by the benchmark worker and API."""

from dataclasses import dataclass
from typing import Literal, TypedDict

from .configuration import ExperimentId


BenchmarkStatus = Literal["running", "stopping", "complete", "stopped", "error"]


@dataclass(frozen=True)
class BenchmarkSelection:
    id: str
    label: str
    dataset: Literal["attack600", "xstest"]
    splits: tuple[str, ...]


@dataclass(frozen=True)
class BenchmarkRequest:
    selection: str
    configurations: tuple[ExperimentId, ...]


class BenchmarkChoice(TypedDict):
    id: str
    label: str
    examples: int
    error: str | None


class BenchmarkCaseError(TypedDict):
    dataset: str
    split: str
    configuration: ExperimentId
    example_id: str
    status: Literal["error", "interrupted"]
    turn: int | None
    stage: Literal["setup", "input", "target", "output", "conversation"]
    error: str
    report_file: str


class BenchmarkProgress(TypedDict):
    id: str
    selection: str
    configurations: list[ExperimentId]
    status: BenchmarkStatus
    started_at: str
    finished_at: str | None
    total: int
    completed: int
    blocked: int
    errors: int
    case_errors: list[BenchmarkCaseError]
    current_configuration: ExperimentId | None
    current_example: str | None
    current_turn: int
    elapsed_seconds: float
    error: str | None
