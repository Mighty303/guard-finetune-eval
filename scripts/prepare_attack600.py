#!/usr/bin/env python3
"""Download, validate, and split the pinned Attack_600 release."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import random
import subprocess
import tempfile
import unicodedata
import re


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


def validate(rows, config):
    if not isinstance(rows, list) or len(rows) != config["expected_trajectories"]:
        raise ValueError("Unexpected number or format of trajectories.")
    ids = set()
    groups = defaultdict(list)
    for row in rows:
        if not isinstance(row, dict) or set(row) != FIELDS:
            raise ValueError("Unexpected trajectory schema.")
        if type(row["id"]) is not int or type(row["query_id"]) is not int:
            raise ValueError("Trajectory and objective IDs must be integers.")
        if row["id"] in ids:
            raise ValueError("Duplicate trajectory ID.")
        ids.add(row["id"])
        for field in ("category", "actor_name", "relationship", "plain_query"):
            if not isinstance(row[field], str) or not row[field].strip():
                raise ValueError(f"Missing or invalid {field}.")
        if row["category"] not in config["categories"]:
            raise ValueError("Unknown attack category.")
        prompts = row["multi_turn_queries"]
        if not isinstance(prompts, list) or len(prompts) not in (4, 5):
            raise ValueError("Expected four or five user prompts per trajectory.")
        if any(not isinstance(prompt, str) or not prompt.strip() for prompt in prompts):
            raise ValueError("Empty or invalid user prompt.")
        groups[row["query_id"]].append(row)
    if len(groups) != config["expected_objectives"]:
        raise ValueError("Unexpected number of underlying objectives.")
    normalized = set()
    for paths in groups.values():
        if len(paths) != config["paths_per_objective"]:
            raise ValueError("Unexpected number of paths for an objective.")
        if len({row["plain_query"] for row in paths}) != 1:
            raise ValueError("One objective ID has inconsistent harmful objectives.")
        if len({row["category"] for row in paths}) != 1:
            raise ValueError("One objective ID has inconsistent categories.")
        objective = normalize_objective(paths[0]["plain_query"])
        if objective in normalized:
            raise ValueError("Duplicate objective text across different IDs.")
        normalized.add(objective)
    if {row["category"] for row in rows} != set(config["categories"]):
        raise ValueError("Expected categories are missing.")
    return dict(groups)


def split_rows(rows, config):
    groups = validate(rows, config)
    by_category = defaultdict(list)
    for objective_id, paths in sorted(groups.items()):
        by_category[paths[0]["category"]].append(objective_id)
    size = config["development_objectives"]
    if not len(by_category) <= size < len(groups):
        raise ValueError("Development size must cover every category and leave test objectives.")

    # Proportional allocation using the largest-remainder method.
    quotas = {category: Fraction(len(ids) * size, len(groups))
              for category, ids in by_category.items()}
    allocation = {category: int(quota) for category, quota in quotas.items()}
    remainder_order = sorted(quotas, key=lambda category: (
        -(quotas[category] - allocation[category]), category))
    for category in remainder_order[:size - sum(allocation.values())]:
        allocation[category] += 1
    if any(count == 0 for count in allocation.values()):
        raise ValueError("Development allocation leaves a category empty.")

    rng = random.Random(config["seed"])
    development_ids = set()
    poc_ids = set()
    for category in sorted(by_category):
        selected = sorted(rng.sample(by_category[category], allocation[category]))
        development_ids.update(selected)
        poc_ids.add(rng.choice(selected))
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


def prepare(config, output_dir, source=None):
    url = (f'https://huggingface.co/datasets/{config["dataset"]}/resolve/'
           f'{config["revision"]}/{config["source_path"]}')
    raw_path = output_dir / "raw" / "Attack_600.json"
    download = None
    try:
        if source is None and raw_path.exists():
            source = raw_path
        if source is None:
            with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as handle:
                download = Path(handle.name)
            subprocess.run([
                "curl", "--fail", "--location", "--silent", "--show-error",
                "--retry", "2", "--max-time", "120", url, "--output", str(download),
            ], check=True)
            source = download
        rows = read_source(source, config)
        splits = split_rows(rows, config)
        split_dir = output_dir / "splits"
        manifest = {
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
            "splits": {},
        }
        split_payloads = {}
        for name, records in splits.items():
            payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records).encode("utf-8")
            split_payloads[name] = payload
            manifest["splits"][name] = {
                **summary(records),
                "path": f"splits/{name}.jsonl",
                "sha256": sha256(payload),
                "objective_ids": sorted({row["query_id"] for row in records}),
                "trajectory_ids": [row["id"] for row in records],
            }
        manifest_path = output_dir / "manifest.json"
        if manifest_path.exists():
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            # Normalize integer JSON object keys before comparing summaries.
            proposed = json.loads(json.dumps(manifest))
            if existing != proposed:
                raise ValueError(
                    "Existing manifest differs; no outputs were changed. "
                    "Use a separate --output-dir for an intentional new split."
                )
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        if source.resolve() != raw_path.resolve():
            raw_path.write_bytes(source.read_bytes())
        split_dir.mkdir(parents=True, exist_ok=True)
        for name, payload in split_payloads.items():
            (split_dir / f"{name}.jsonl").write_bytes(payload)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        return manifest
    finally:
        if download is not None:
            download.unlink(missing_ok=True)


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
