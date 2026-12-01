"""Prepared training examples and pinned data/model settings."""

from typing import Literal, TypedDict

from .conversation import Message


class SourceFile(TypedDict):
    path: str
    sha256: str


class DataSource(TypedDict):
    dataset: str
    revision: str
    files: list[SourceFile]


class TrainingDataConfig(TypedDict):
    seed: int
    validation_fraction: float
    general_per_safety: int
    benign_candidates: int
    safety: DataSource
    ultrachat: DataSource


class TrainingExample(TypedDict):
    id: str
    source: Literal["safety", "ultrachat"]
    source_id: str
    objective_key: str | None
    messages: list[Message]
    supervised_assistant_indices: list[int]


class TokenizedExample(TypedDict):
    input_ids: list[int]
    labels: list[int]


class TrainingConfig(TypedDict):
    model: str
    revision: str
    seed: int
    max_length: int
    epochs: int
    learning_rate: float
    gradient_accumulation_steps: int
    lora_rank: int
    lora_alpha: int
    lora_dropout: float
    microbatch_size: int
    pack_to_max_length: bool
    dataset_map_processes: int
    save_steps: int
    save_total_limit: int
    warmup_ratio: float
    warmup_start_factor: float
