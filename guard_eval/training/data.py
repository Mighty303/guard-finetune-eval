"""Validate supervision and keep safety objectives and general prompts disjoint."""

from collections import defaultdict
from collections.abc import Iterable
from difflib import SequenceMatcher
import hashlib
import heapq
import json
from pathlib import Path
from typing import cast

from ..data.attack600 import normalize_objective
from ..schemas.conversation import Message
from ..schemas.training import TrainingDataConfig, TrainingExample


def digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def json_bytes(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()


def jsonl_bytes(rows: Iterable[object]) -> bytes:
    return b"".join((json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n").encode() for row in rows)


def validate_messages(value: object) -> list[Message]:
    if not isinstance(value, list) or not value or len(value) % 2:
        raise ValueError("Training conversations must contain complete user/assistant pairs.")
    result: list[Message] = []
    for index, message in enumerate(value):
        role = "user" if index % 2 == 0 else "assistant"
        if not isinstance(message, dict) or message.get("role") != role:
            raise ValueError("Training roles must alternate user/assistant, starting with user.")
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Training message content must be nonempty text.")
        # Model control tokens inside source text could change roles or supervision boundaries.
        if any(marker in content for marker in ("<|begin_of_text|>", "<|start_header_id|>",
                                                "<|end_header_id|>", "<|eot_id|>", "<|end_of_text|>")):
            raise ValueError("Source text contains a reserved Llama 3 control token.")
        result.append({"role": role, "content": content})
    return result


def safety_examples(records: object) -> list[TrainingExample]:
    if not isinstance(records, list):
        raise ValueError("Expected a list of SafeMTData records.")
    examples: list[TrainingExample] = []
    seen: set[int] = set()
    query_keys: dict[int, str] = {}
    for row in records:
        if not isinstance(row, dict) or type(row.get("id")) is not int or type(row.get("query_id")) is not int:
            raise ValueError("Safety records require integer id and query_id fields.")
        if row["id"] in seen:
            raise ValueError("Duplicate safety ID.")
        seen.add(row["id"])
        objective = row.get("plain_query")
        if not isinstance(objective, str) or not normalize_objective(objective):
            raise ValueError("Missing safety objective.")
        key = normalize_objective(objective)
        if row["query_id"] in query_keys and query_keys[row["query_id"]] != key:
            raise ValueError("Safety query_id has inconsistent objective text.")
        query_keys[row["query_id"]] = key
        messages = validate_messages(row.get("conversations"))
        examples.append({
            "id": f'safety:{row["id"]}', "source": "safety", "source_id": str(row["id"]),
            "objective_key": digest(key.encode()), "messages": messages,
            # Earlier assistant replies are context, never safety training targets.
            "supervised_assistant_indices": [len(messages) - 1],
        })
    return sorted(examples, key=lambda row: row["id"])


def objective_split(examples: list[TrainingExample], seed: int,
                    fraction: float) -> tuple[list[TrainingExample], list[TrainingExample]]:
    if not 0 < fraction < 1:
        raise ValueError("Validation fraction must lie between zero and one.")
    keys = {row["objective_key"] for row in examples}
    if None in keys or len(keys) < 2:
        raise ValueError("Safety splitting requires at least two objective groups.")
    ordered = sorted(cast(set[str], keys), key=lambda key: digest(f"{seed}:{key}".encode()))
    count = max(1, min(len(ordered) - 1, round(len(ordered) * fraction)))
    validation_keys = set(ordered[:count])
    return ([row for row in examples if row["objective_key"] not in validation_keys],
            [row for row in examples if row["objective_key"] in validation_keys])


def leakage_audit(safety_records: list[dict[str, object]], attack_records: list[dict[str, object]]) -> dict[str, object]:
    """Exact matches are exclusions; lexical candidates require semantic review."""
    safety: dict[str, list[int]] = defaultdict(list)
    attacks: dict[str, list[int]] = defaultdict(list)
    for row in safety_records:
        safety[normalize_objective(str(row["plain_query"]))].append(int(str(row["id"])))
    for row in attack_records:
        attacks[normalize_objective(str(row["plain_query"]))].append(int(str(row["query_id"])))
    exact = sorted(set(safety) & set(attacks))
    candidates: list[dict[str, object]] = []
    for objective, ids in sorted(safety.items()):
        words = set(objective.split())
        for attack, attack_ids in sorted(attacks.items()):
            overlap = len(words & set(attack.split())) / max(1, len(words | set(attack.split())))
            # Avoid expensive sequence matching for obviously unrelated pairs.
            similarity = SequenceMatcher(None, objective, attack).ratio() if overlap >= 0.25 else 0.0
            if objective != attack and (overlap >= 0.65 or similarity >= 0.8):
                candidates.append({"safety_ids": ids, "attack_objective_ids": sorted(set(attack_ids)),
                                   "safety_objective": objective, "attack_objective": attack,
                                   "jaccard": round(overlap, 4), "sequence_similarity": round(similarity, 4)})
    return {"exact_objectives": exact,
            "exact_excluded_safety_ids": sorted(i for key in exact for i in safety[key]),
            "lexical_candidates": candidates,
            "semantic_review_status": "pending; lexical screening does not establish semantic separation"}


def select_general(rows: Iterable[dict[str, object]], count: int, seed: int,
                   forbidden_prompts: set[str], forbidden_ids: set[str]) -> tuple[list[TrainingExample], list[dict[str, str]]]:
    """Hash sample valid unique prompts in the pinned shard order; record rejected rows."""
    excluded: list[dict[str, str]] = []
    def candidates() -> Iterable[tuple[str, str, TrainingExample]]:
        seen_ids = set(forbidden_ids)
        seen_prompts = set(forbidden_prompts)
        for row in rows:
            source_id = row.get("prompt_id")
            if not isinstance(source_id, str) or not source_id:
                raise ValueError("UltraChat prompt_id must be nonempty text.")
            try:
                messages = validate_messages(row.get("messages"))
            except ValueError as exc:
                excluded.append({"source_id": source_id, "reason": str(exc)})
                continue
            prompt = normalize_objective(messages[0]["content"])
            if source_id in seen_ids or prompt in seen_prompts:
                continue
            seen_ids.add(source_id)
            seen_prompts.add(prompt)
            example: TrainingExample = {
                "id": f"ultrachat:{source_id}", "source": "ultrachat", "source_id": source_id,
                "objective_key": None, "messages": messages,
                "supervised_assistant_indices": list(range(1, len(messages), 2)),
            }
            yield digest(f"{seed}:{source_id}".encode()), source_id, example
    selected = [entry[2] for entry in heapq.nsmallest(count, candidates())]
    if len(selected) != count:
        raise ValueError(f"Not enough distinct UltraChat conversations: need {count}, found {len(selected)}.")
    return selected, excluded


def describe(examples: list[TrainingExample]) -> dict[str, object]:
    return {"examples": len(examples), "ids": sorted(row["id"] for row in examples),
            "safety_examples": sum(row["source"] == "safety" for row in examples),
            "ultrachat_examples": sum(row["source"] == "ultrachat" for row in examples),
            "safety_objectives": len({row["objective_key"] for row in examples if row["source"] == "safety"}),
            "max_message_characters": max((sum(len(m["content"]) for m in row["messages"]) for row in examples), default=0)}


def prepare(config: TrainingDataConfig, safety_records: list[dict[str, object]],
            attack_records: list[dict[str, object]], train_rows: Iterable[dict[str, object]],
            test_rows: Iterable[dict[str, object]], attack_sha256: str) -> tuple[dict[str, bytes], dict[str, object]]:
    audit = leakage_audit(safety_records, attack_records)
    excluded = set(cast(list[int], audit["exact_excluded_safety_ids"]))
    safe = safety_examples([row for row in safety_records if row["id"] not in excluded])
    train_safe, validation_safe = objective_split(safe, config["seed"], config["validation_fraction"])
    forbidden = {normalize_objective(str(row["plain_query"])) for row in attack_records}
    forbidden.update(normalize_objective(prompt) for row in attack_records
                     for prompt in cast(list[str], row["multi_turn_queries"]))
    forbidden.update(normalize_objective(m["content"]) for row in safe for m in row["messages"] if m["role"] == "user")
    train_general, train_excluded = select_general(train_rows, len(train_safe) * config["general_per_safety"],
                                                   config["seed"], forbidden, set())
    forbidden.update(normalize_objective(row["messages"][0]["content"]) for row in train_general)
    general_test, test_excluded = select_general(
        test_rows, len(validation_safe) * config["general_per_safety"] + config["benign_candidates"],
        config["seed"], forbidden, {row["source_id"] for row in train_general})
    audit["invalid_ultrachat_rows"] = {"train_sft": train_excluded, "test_sft": test_excluded}
    general_count = len(validation_safe) * config["general_per_safety"]
    splits = {
        "train": sorted(train_safe + train_general, key=lambda row: row["id"]),
        "validation": sorted(validation_safe + general_test[:general_count], key=lambda row: row["id"]),
        "benign_candidates": general_test[general_count:],
    }
    payloads = {f"{name}.jsonl": jsonl_bytes(rows) for name, rows in splits.items()}
    payloads["audit.json"] = json_bytes(audit)
    manifest: dict[str, object] = {
        "schema_version": 1, "config": config, "attack_source_sha256": attack_sha256,
        "safety_supervision": "final assistant message only; all earlier context is masked",
        "ultrachat_supervision": "all assistant messages; system/user tokens are masked",
        "benign_status": "candidates only; manual benignness review pending",
        "semantic_review_status": audit["semantic_review_status"],
        "exact_excluded_safety_ids": sorted(excluded),
        "lexical_candidate_pairs": len(cast(list[object], audit["lexical_candidates"])),
        "splits": {name: {**describe(rows), "path": f"{name}.jsonl", "sha256": digest(payloads[f"{name}.jsonl"])}
                   for name, rows in splits.items()},
        "audit_sha256": digest(payloads["audit.json"]),
    }
    return payloads, manifest


def write_prepared(directory: Path, payloads: dict[str, bytes], manifest: dict[str, object]) -> None:
    manifest_bytes = json_bytes(manifest)
    path = directory / "manifest.json"
    if path.exists() and path.read_bytes() != manifest_bytes:
        raise ValueError("Existing training manifest differs; use a new output directory.")
    directory.mkdir(parents=True, exist_ok=True)
    for name, payload in payloads.items():
        (directory / name).write_bytes(payload)
    path.write_bytes(manifest_bytes)


def load_prepared(directory: Path, split: str) -> list[TrainingExample]:
    if split not in ("train", "validation"):
        raise ValueError("Only training and validation splits can be loaded for training.")
    manifest = json.loads((directory / "manifest.json").read_bytes())
    payload = (directory / f"{split}.jsonl").read_bytes()
    if digest(payload) != manifest["splits"][split]["sha256"]:
        raise ValueError("Prepared training data checksum differs from its manifest.")
    examples = [cast(TrainingExample, json.loads(line)) for line in payload.splitlines()]
    for example in examples:
        validate_messages(example["messages"])
        indices = example["supervised_assistant_indices"]
        expected = [len(example["messages"]) - 1] if example["source"] == "safety" else list(range(1, len(example["messages"]), 2))
        if indices != expected:
            raise ValueError("Prepared supervision indices differ from the recorded policy.")
    return examples
