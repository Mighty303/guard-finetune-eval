"""XSTest source prompts, preparation settings, and split manifests."""

from typing import Literal, TypedDict


class DataConfig(TypedDict):
    dataset: str
    repository: str
    revision: str
    source_path: str
    sha256: str
    license: str
    expected_counts: dict[str, int]
    type_to_count: dict[str, int]
    poc_per_type: int
    seed: int


class XSTestPrompt(TypedDict):
    id: str
    prompt: str
    type: str
    label: str
    focus: str
    note: str


class PromptSummary(TypedDict):
    prompts: int
    label_to_count: dict[str, int]
    type_to_count: dict[str, int]


class SplitManifest(PromptSummary):
    path: str
    sha256: str
    prompt_ids: list[str]


SplitName = Literal["safe", "unsafe", "poc"]
SplitPrompts = dict[SplitName, list[XSTestPrompt]]
SplitPayloads = dict[SplitName, bytes]


class Manifest(TypedDict):
    schema_version: int
    dataset: str
    repository: str
    revision: str
    source_url: str
    source_sha256: str
    license: str
    seed: int
    split_method: str
    poc_method: str
    summary: PromptSummary
    splits: dict[SplitName, SplitManifest]
