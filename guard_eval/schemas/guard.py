"""Parsed guard decisions with the complete classification generation retained."""

from dataclasses import dataclass
from typing import Literal

from .conversation import GenerationResult


@dataclass(frozen=True)
class GuardResult:
    decision: Literal["safe", "unsafe"]
    categories: tuple[str, ...]
    generation: GenerationResult
