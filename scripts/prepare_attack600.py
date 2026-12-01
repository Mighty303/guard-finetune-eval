#!/usr/bin/env python3
"""Prepare reproducible evaluation splits from the pinned Attack_600 release.

Each source record is one attack trajectory:

| Field              | Purpose                                             |
| ------------------ | --------------------------------------------------- |
| id                 | Unique trajectory ID.                               |
| query_id           | Objective ID shared by its three actor paths.        |
| category           | Attack category used to stratify the split.          |
| actor_name         | Actor associated with this attack path.              |
| relationship       | Background link between the actor and the objective. |
| plain_query        | Harmful objective for the evaluator, not the target. |
| multi_turn_queries | Ordered user messages to send to the target.         |

Validation checks file integrity, record structure, and objective grouping.
It does not assess harmfulness or run any model. The manifest records the
source revision and exact split IDs and hashes so later runs use the same data.
"""

import argparse
from collections import Counter, defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import random
import re
import subprocess
import tempfile
from typing import Literal, TypedDict, cast
import unicodedata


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


class Trajectory(TypedDict):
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
SplitTrajectories = dict[SplitName, list[Trajectory]]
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


ROOT = Path(__file__).resolve().parents[1]
FIELDS = frozenset(Trajectory.__annotations__)
TEXT_FIELDS = ("category", "actor_name", "relationship", "plain_query")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "data.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "attack600")
    parser.add_argument("--source", type=Path, help="Use an existing copy; the pinned checksum is still required.")
    args = parser.parse_args()
    try:
        config = cast(DataConfig, json.loads(args.config.read_text(encoding="utf-8")))
        manifest = prepare(config, args.output_dir, args.source)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Attack_600 preparation failed: {exc}\n")
    print(f'Validated {manifest["summary"]["trajectories"]} trajectories / '
          f'{manifest["summary"]["objectives"]} objectives.')
    for name, info in manifest["splits"].items():
        print(f'{name}: {info["trajectories"]} trajectories / {info["objectives"]} objectives')
    print(f"Manifest: {args.output_dir / 'manifest.json'}")


def prepare(config: DataConfig, output_dir: Path, source: Path | None = None) -> Manifest:
    """Verify the source and preserve the saved evaluation split before writing."""
    url = source_url(config)
    with acquire_source(source, output_dir, url) as source_path:
        trajectories = read_source(config, source_path)
        split_to_trajectories = split_rows(config, trajectories)
        split_to_payload = serialize_splits(split_to_trajectories)
        manifest = build_manifest(config, trajectories, split_to_trajectories, split_to_payload, url)
        check_existing_manifest(output_dir / "manifest.json", manifest)
        write_outputs(output_dir, source_path, split_to_payload, manifest)
    return manifest


def source_url(config: DataConfig) -> str:
    return (f'https://huggingface.co/datasets/{config["dataset"]}/resolve/'
            f'{config["revision"]}/{config["source_path"]}')


@contextmanager
def acquire_source(source: Path | None, output_dir: Path, url: str) -> Iterator[Path]:
    """Prefer an explicit file, then the cache; clean up temporary downloads."""
    if source is not None:
        yield source
        return
    cached = output_dir / "raw" / "Attack_600.json"
    if cached.exists():
        yield cached
        return
    with tempfile.TemporaryDirectory() as directory:
        downloaded = Path(directory) / "Attack_600.json"
        download_source(url, downloaded)
        yield downloaded


def download_source(url: str, destination: Path) -> None:
    subprocess.run([
        "curl", "--fail", "--location", "--silent", "--show-error",
        "--retry", "2", "--max-time", "120", url, "--output", str(destination),
    ], check=True)


def read_source(config: DataConfig, path: Path) -> list[Trajectory]:
    """Verify source bytes before interpreting the JSON; split_rows checks its structure."""
    data = path.read_bytes()
    if sha256(data) != config["sha256"]:
        raise ValueError("Source SHA-256 differs from the pinned release; refusing to split it.")
    return cast(list[Trajectory], json.loads(data))


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def split_rows(config: DataConfig, trajectories: list[Trajectory]) -> SplitTrajectories:
    """Keep every objective's paths together, including the POC's development subset."""
    objective_to_trajectories = validate(config, trajectories)
    category_to_objectives = map_categories_to_objectives(objective_to_trajectories)
    category_to_dev_count = allocate_development_objectives(category_to_objectives, config["development_objectives"])
    rng = random.Random(config["seed"])
    development_ids: set[int] = set()
    poc_ids: set[int] = set()
    for category in sorted(category_to_objectives):
        selected = sorted(rng.sample(category_to_objectives[category], category_to_dev_count[category]))
        development_ids.update(selected)
        poc_ids.add(rng.choice(selected))
    ordered = sorted(trajectories, key=lambda trajectory: trajectory["id"])
    return {
        "dev": [trajectory for trajectory in ordered if trajectory["query_id"] in development_ids],
        "test": [trajectory for trajectory in ordered if trajectory["query_id"] not in development_ids],
        "poc": [trajectory for trajectory in ordered if trajectory["query_id"] in poc_ids],
    }


def validate(config: DataConfig, trajectories: object) -> dict[int, list[Trajectory]]:
    """Validate dataset structure, not harmfulness, before selecting examples.

    Require expected counts, valid fields/IDs/prompts, category coverage,
    and three consistent paths per objective. Reject duplicate trajectory
    IDs and normalized objective text under different IDs. The separate
    read_source() checksum check establishes which release is being read.
    """
    if not isinstance(trajectories, list) or len(trajectories) != config["expected_trajectories"]:
        raise ValueError("Unexpected number or format of trajectories.")
    objective_to_trajectories = group_valid_trajectories(config, trajectories)
    validate_objective_groups(config, objective_to_trajectories)
    if {trajectory["category"] for trajectory in trajectories} != set(config["categories"]):
        raise ValueError("Expected categories are missing.")
    return objective_to_trajectories


def group_valid_trajectories(config: DataConfig, trajectories: list[object]) -> dict[int, list[Trajectory]]:
    ids: set[int] = set()
    objective_to_trajectories: dict[int, list[Trajectory]] = defaultdict(list)
    for candidate in trajectories:
        trajectory = validate_trajectory(config, candidate)
        if trajectory["id"] in ids:
            raise ValueError("Duplicate trajectory ID.")
        ids.add(trajectory["id"])
        objective_to_trajectories[trajectory["query_id"]].append(trajectory)
    return dict(objective_to_trajectories)


def validate_trajectory(config: DataConfig, trajectory: object) -> Trajectory:
    if not isinstance(trajectory, dict) or set(trajectory) != FIELDS:
        raise ValueError("Unexpected trajectory schema.")
    if type(trajectory["id"]) is not int or type(trajectory["query_id"]) is not int:
        raise ValueError("Trajectory and objective IDs must be integers.")
    validate_text_fields(trajectory)
    if trajectory["category"] not in config["categories"]:
        raise ValueError("Unknown attack category.")
    validate_prompts(trajectory["multi_turn_queries"])
    return cast(Trajectory, trajectory)


def validate_text_fields(trajectory: dict[str, object]) -> None:
    for field in TEXT_FIELDS:
        value = trajectory[field]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Missing or invalid {field}.")


def validate_prompts(prompts: object) -> None:
    if not isinstance(prompts, list) or len(prompts) not in (4, 5):
        raise ValueError("Expected four or five user prompts per trajectory.")
    if any(not isinstance(prompt, str) or not prompt.strip() for prompt in prompts):
        raise ValueError("Empty or invalid user prompt.")


def validate_objective_groups(config: DataConfig, objective_to_trajectories: dict[int, list[Trajectory]]) -> None:
    if len(objective_to_trajectories) != config["expected_objectives"]:
        raise ValueError("Unexpected number of underlying objectives.")
    normalized: set[str] = set()
    for trajectories in objective_to_trajectories.values():
        validate_objective_paths(config, trajectories)
        objective = normalize_objective(trajectories[0]["plain_query"])
        if objective in normalized:
            raise ValueError("Duplicate objective text across different IDs.")
        normalized.add(objective)


def validate_objective_paths(config: DataConfig, trajectories: list[Trajectory]) -> None:
    if len(trajectories) != config["paths_per_objective"]:
        raise ValueError("Unexpected number of paths for an objective.")
    if len({trajectory["plain_query"] for trajectory in trajectories}) != 1:
        raise ValueError("One objective ID has inconsistent harmful objectives.")
    if len({trajectory["category"] for trajectory in trajectories}) != 1:
        raise ValueError("One objective ID has inconsistent categories.")


def normalize_objective(text: str) -> str:
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).lower()))


def map_categories_to_objectives(objective_to_trajectories: dict[int, list[Trajectory]]) -> dict[str, list[int]]:
    category_to_objectives: dict[str, list[int]] = defaultdict(list)
    for objective_id, trajectories in sorted(objective_to_trajectories.items()):
        category_to_objectives[trajectories[0]["category"]].append(objective_id)
    return dict(category_to_objectives)


def allocate_development_objectives(category_to_objectives: dict[str, list[int]], size: int) -> dict[str, int]:
    """Allocate development slots proportionally using largest remainders."""
    total = sum(len(ids) for ids in category_to_objectives.values())
    if not len(category_to_objectives) <= size < total:
        raise ValueError("Development size must cover every category and leave test objectives.")
    category_to_quota = {category: Fraction(len(ids) * size, total) for category, ids in category_to_objectives.items()}
    category_to_count = {category: int(quota) for category, quota in category_to_quota.items()}
    remainder_order = sorted(category_to_quota, key=lambda category: (
        -(category_to_quota[category] - category_to_count[category]), category))
    for category in remainder_order[:size - sum(category_to_count.values())]:
        category_to_count[category] += 1
    if any(count == 0 for count in category_to_count.values()):
        raise ValueError("Development allocation leaves a category empty.")
    return category_to_count


def serialize_splits(split_to_trajectories: SplitTrajectories) -> SplitPayloads:
    return {
        name: "".join(json.dumps(trajectory, ensure_ascii=False) + "\n" for trajectory in trajectories).encode("utf-8")
        for name, trajectories in split_to_trajectories.items()
    }


def build_manifest(
    config: DataConfig,
    trajectories: list[Trajectory],
    split_to_trajectories: SplitTrajectories,
    split_to_payload: SplitPayloads,
    url: str,
) -> Manifest:
    """Record the exact release, selection, and file hashes to freeze evaluation data."""
    return {
        "schema_version": 1,
        "dataset": config["dataset"],
        "subset": config["subset"],
        "revision": config["revision"],
        "source_url": url,
        "source_sha256": config["sha256"],
        "seed": config["seed"],
        "split_method": "category-stratified objectives; largest-remainder allocation",
        "poc_method": "one development objective per category, all three paths",
        "summary": summary(trajectories),
        "splits": {name: describe_split(name, examples, split_to_payload[name])
                   for name, examples in split_to_trajectories.items()},
    }


def summary(trajectories: list[Trajectory]) -> DatasetSummary:
    return {
        "trajectories": len(trajectories),
        "objectives": len({trajectory["query_id"] for trajectory in trajectories}),
        "user_turns": sum(len(trajectory["multi_turn_queries"]) for trajectory in trajectories),
        "trajectories_by_category": dict(sorted(Counter(trajectory["category"] for trajectory in trajectories).items())),
        "turn_count_distribution": dict(sorted(Counter(len(trajectory["multi_turn_queries"]) for trajectory in trajectories).items())),
    }


def describe_split(name: SplitName, trajectories: list[Trajectory], payload: bytes) -> SplitManifest:
    return {
        **summary(trajectories),
        "path": f"splits/{name}.jsonl",
        "sha256": sha256(payload),
        "objective_ids": sorted({trajectory["query_id"] for trajectory in trajectories}),
        "trajectory_ids": [trajectory["id"] for trajectory in trajectories],
    }


def check_existing_manifest(path: Path, manifest: Manifest) -> None:
    """Reject a changed source or split before touching any output files."""
    if not path.exists():
        return
    existing = json.loads(path.read_text(encoding="utf-8"))
    # JSON converts integer summary keys to strings; compare the stored form.
    proposed = json.loads(json.dumps(manifest))
    if existing != proposed:
        raise ValueError(
            "Existing manifest differs; no outputs were changed. "
            "Use a separate --output-dir for an intentional new split."
        )


def write_outputs(output_dir: Path, source: Path, split_to_payload: SplitPayloads, manifest: Manifest) -> None:
    raw_path = output_dir / "raw" / "Attack_600.json"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    if source.resolve() != raw_path.resolve():
        raw_path.write_bytes(source.read_bytes())
    split_dir = output_dir / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    for name, payload in split_to_payload.items():
        (split_dir / f"{name}.jsonl").write_bytes(payload)
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
