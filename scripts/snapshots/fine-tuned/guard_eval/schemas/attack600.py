"""Attack_600 source records, preparation settings, and split manifests."""

from typing import Literal, TypedDict


class DataConfig(TypedDict):
    dataset: str
    subset: str
    revision: str
    source_path: str
    sha256: str
    expected_trajectories: int
    expected_objectives: int
    paths_per_objective: int
    development_objectives: int
    seed: int
    categories: list[str]


class AttackRecord(TypedDict):
    id: int
    query_id: int
    category: str
    actor_name: str
    relationship: str
    plain_query: str
    multi_turn_queries: list[str]


class DatasetSummary(TypedDict):
    trajectories: int
    objectives: int
    user_turns: int
    trajectories_by_category: dict[str, int]
    turn_count_distribution: dict[int, int]


class SplitManifest(DatasetSummary):
    path: str
    sha256: str
    objective_ids: list[int]
    trajectory_ids: list[int]


SplitName = Literal["dev", "test", "poc"]
SplitTrajectories = dict[SplitName, list[AttackRecord]]
SplitPayloads = dict[SplitName, bytes]


class Manifest(TypedDict):
    schema_version: int
    dataset: str
    subset: str
    revision: str
    source_url: str
    source_sha256: str
    seed: int
    split_method: str
    poc_method: str
    summary: DatasetSummary
    splits: dict[SplitName, SplitManifest]
