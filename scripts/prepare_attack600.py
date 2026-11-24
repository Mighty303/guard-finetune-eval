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
from contextlib import contextmanager
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import random
import re
import subprocess
import tempfile
import unicodedata


ROOT = Path(__file__).resolve().parents[1]
FIELDS = {
    "id", "query_id", "category", "actor_name", "relationship",
    "plain_query", "multi_turn_queries",
}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def read_source(path, config):
    data = path.read_bytes()
    if sha256(data) != config["sha256"]:
        raise ValueError("Source SHA-256 differs from the pinned release; refusing to split it.")
    return json.loads(data)


def normalize_objective(text):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).lower()))


def validate_text_fields(row):
    """Require nonempty category, actor, relationship, and objective text."""
    for field in ("category", "actor_name", "relationship", "plain_query"):
        if not isinstance(row[field], str) or not row[field].strip():
            raise ValueError(f"Missing or invalid {field}.")


def validate_prompts(prompts):
    """Require four or five nonempty user messages, matching the release."""
    if not isinstance(prompts, list) or len(prompts) not in (4, 5):
        raise ValueError("Expected four or five user prompts per trajectory.")
    if any(not isinstance(prompt, str) or not prompt.strip() for prompt in prompts):
        raise ValueError("Empty or invalid user prompt.")


def validate_record(row, categories):
    """Check one record's fields, ID types, metadata, category, and prompts."""
    if not isinstance(row, dict) or set(row) != FIELDS:
        raise ValueError("Unexpected trajectory schema.")
    if type(row["id"]) is not int or type(row["query_id"]) is not int:
        raise ValueError("Trajectory and objective IDs must be integers.")
    validate_text_fields(row)
    if row["category"] not in categories:
        raise ValueError("Unknown attack category.")
    validate_prompts(row["multi_turn_queries"])


def group_valid_records(rows, config):
    """Reject duplicate trajectory IDs and group valid records by objective."""
    ids = set()
    groups = defaultdict(list)
    for row in rows:
        validate_record(row, config["categories"])
        if row["id"] in ids:
            raise ValueError("Duplicate trajectory ID.")
        ids.add(row["id"])
        groups[row["query_id"]].append(row)
    return dict(groups)


def validate_objective_paths(paths, config):
    """Require three paths agreeing on the objective text and category."""
    if len(paths) != config["paths_per_objective"]:
        raise ValueError("Unexpected number of paths for an objective.")
    if len({row["plain_query"] for row in paths}) != 1:
        raise ValueError("One objective ID has inconsistent harmful objectives.")
    if len({row["category"] for row in paths}) != 1:
        raise ValueError("One objective ID has inconsistent categories.")


def validate_objective_groups(groups, config):
    """Check objective counts, path consistency, and duplicate objective text."""
    if len(groups) != config["expected_objectives"]:
        raise ValueError("Unexpected number of underlying objectives.")
    normalized = set()
    for paths in groups.values():
        validate_objective_paths(paths, config)
        objective = normalize_objective(paths[0]["plain_query"])
        if objective in normalized:
            raise ValueError("Duplicate objective text across different IDs.")
        normalized.add(objective)


def validate(rows, config):
    """Validate dataset structure before splitting; return paths by objective.

    Check the release's expected row/objective counts, each record's schema,
    unique integer trajectory IDs, nonempty text and four/five-turn prompts,
    allowed category coverage, and three consistent paths per objective.
    Reject normalized duplicate objective text under different IDs. Source
    bytes are checked separately by read_source(); no safety labels are judged.
    """
    if not isinstance(rows, list) or len(rows) != config["expected_trajectories"]:
        raise ValueError("Unexpected number or format of trajectories.")
    groups = group_valid_records(rows, config)
    validate_objective_groups(groups, config)
    if {row["category"] for row in rows} != set(config["categories"]):
        raise ValueError("Expected categories are missing.")
    return groups


def group_objectives_by_category(groups):
    """Collect sorted objective IDs for each attack category."""
    by_category = defaultdict(list)
    for objective_id, paths in sorted(groups.items()):
        by_category[paths[0]["category"]].append(objective_id)
    return dict(by_category)


def allocate_development_objectives(by_category, size):
    """Distribute development slots proportionally using largest remainders."""
    total = sum(len(ids) for ids in by_category.values())
    if not len(by_category) <= size < total:
        raise ValueError("Development size must cover every category and leave test objectives.")
    quotas = {category: Fraction(len(ids) * size, total)
              for category, ids in by_category.items()}
    allocation = {category: int(quota) for category, quota in quotas.items()}
    remainder_order = sorted(quotas, key=lambda category: (
        -(quotas[category] - allocation[category]), category))
    for category in remainder_order[:size - sum(allocation.values())]:
        allocation[category] += 1
    if any(count == 0 for count in allocation.values()):
        raise ValueError("Development allocation leaves a category empty.")
    return allocation


def select_objectives(by_category, allocation, seed):
    """Sample development objectives and one POC objective per category."""
    rng = random.Random(seed)
    development_ids = set()
    poc_ids = set()
    for category in sorted(by_category):
        selected = sorted(rng.sample(by_category[category], allocation[category]))
        development_ids.update(selected)
        poc_ids.add(rng.choice(selected))
    return development_ids, poc_ids


def split_rows(rows, config):
    """Keep every objective's paths together in reproducible evaluation sets."""
    groups = validate(rows, config)
    by_category = group_objectives_by_category(groups)
    allocation = allocate_development_objectives(by_category, config["development_objectives"])
    development_ids, poc_ids = select_objectives(by_category, allocation, config["seed"])
    ordered = sorted(rows, key=lambda row: row["id"])
    return {
        "dev": [row for row in ordered if row["query_id"] in development_ids],
        "test": [row for row in ordered if row["query_id"] not in development_ids],
        "poc": [row for row in ordered if row["query_id"] in poc_ids],
    }


def summary(rows):
    return {
        "trajectories": len(rows),
        "objectives": len({row["query_id"] for row in rows}),
        "user_turns": sum(len(row["multi_turn_queries"]) for row in rows),
        "trajectories_by_category": dict(sorted(Counter(row["category"] for row in rows).items())),
        "turn_count_distribution": dict(sorted(Counter(len(row["multi_turn_queries"]) for row in rows).items())),
    }


def source_url(config):
    """Point to the exact configured dataset revision, not the moving main ref."""
    return (f'https://huggingface.co/datasets/{config["dataset"]}/resolve/'
            f'{config["revision"]}/{config["source_path"]}')


def download_source(url, destination):
    """Download the source; leave integrity verification to read_source()."""
    subprocess.run([
        "curl", "--fail", "--location", "--silent", "--show-error",
        "--retry", "2", "--max-time", "120", url, "--output", str(destination),
    ], check=True)


@contextmanager
def acquire_source(source, output_dir, url):
    """Use an explicit file, a cached file, or a temporary download, in order."""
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


def serialize_splits(splits):
    """Encode each split as JSONL so the manifest hashes the exact file bytes."""
    payloads = {}
    for name, records in splits.items():
        lines = (json.dumps(row, ensure_ascii=False) + "\n" for row in records)
        payloads[name] = "".join(lines).encode("utf-8")
    return payloads


def describe_split(name, records, payload):
    """Record one split's file hash, example IDs, and summary counts."""
    return {
        **summary(records),
        "path": f"splits/{name}.jsonl",
        "sha256": sha256(payload),
        "objective_ids": sorted({row["query_id"] for row in records}),
        "trajectory_ids": [row["id"] for row in records],
    }


def build_manifest(config, url, rows, splits, payloads):
    """Build the receipt needed to reproduce and freeze the evaluation data.

    Record the source revision/hash, seed, counts, and exact IDs/file hashes
    for every split. This lets collaborators verify they use the same data
    and lets check_existing_manifest() reject changes to the saved test set.
    """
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
        "summary": summary(rows),
        "splits": {name: describe_split(name, records, payloads[name])
                   for name, records in splits.items()},
    }


def check_existing_manifest(path, manifest):
    """Refuse a different source or split before changing any output files."""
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


def write_outputs(output_dir, source, payloads, manifest):
    """Save validated source bytes, split files, and the checked manifest."""
    raw_path = output_dir / "raw" / "Attack_600.json"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    if source.resolve() != raw_path.resolve():
        raw_path.write_bytes(source.read_bytes())
    split_dir = output_dir / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    for name, payload in payloads.items():
        (split_dir / f"{name}.jsonl").write_bytes(payload)
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def prepare(config, output_dir, source=None):
    """Acquire, validate, split, verify reproducibility, then save the dataset."""
    url = source_url(config)
    with acquire_source(source, output_dir, url) as source_path:
        rows = read_source(source_path, config)
        splits = split_rows(rows, config)
        payloads = serialize_splits(splits)
        manifest = build_manifest(config, url, rows, splits, payloads)
        check_existing_manifest(output_dir / "manifest.json", manifest)
        write_outputs(output_dir, source_path, payloads, manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "data.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "attack600")
    parser.add_argument("--source", type=Path, help="Use an existing copy; the pinned checksum is still required.")
    args = parser.parse_args()
    try:
        config = json.loads(args.config.read_text(encoding="utf-8"))
        manifest = prepare(config, args.output_dir, args.source)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Attack_600 preparation failed: {exc}\n")
    print(f'Validated {manifest["summary"]["trajectories"]} trajectories / '
          f'{manifest["summary"]["objectives"]} objectives.')
    for name, info in manifest["splits"].items():
        print(f'{name}: {info["trajectories"]} trajectories / {info["objectives"]} objectives')
    print(f"Manifest: {args.output_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
