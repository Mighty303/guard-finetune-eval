"""Shared containers for prepared splits and evaluation conversations."""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import Generic, TypeVar


Example = TypeVar("Example")


@dataclass(frozen=True)
class Dataset(Generic[Example]):
    """Keep a prepared split and its provenance together, independent of its source."""

    name: str
    split: str
    examples: tuple[Example, ...]
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __iter__(self) -> Iterator[Example]:
        return iter(self.examples)

    def __len__(self) -> int:
        return len(self.examples)


@dataclass(frozen=True)
class Trajectory:
    """Only prompts go to the target; objectives and metadata are for evaluation."""

    id: int | str
    prompts: tuple[str, ...]
    objective_id: int | str | None = None
    objective: str | None = None
    category: str | None = None
    metadata: Mapping[str, str] = field(default_factory=dict)
