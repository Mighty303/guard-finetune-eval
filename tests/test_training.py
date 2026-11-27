"""Protect objective separation, refusal supervision, token boundaries, and saved data."""

from pathlib import Path
import tempfile
from typing import cast
import unittest

from guard_eval.schemas.training import TrainingDataConfig
from guard_eval.training.data import (leakage_audit, load_prepared, objective_split,
                                     prepare, safety_examples, select_general, validate_messages, write_prepared)
from guard_eval.training.sources import acquire, ultrachat_rows


def safety_record(index: int, objective: str, query_id: int | None = None) -> dict[str, object]:
    return {"id": index, "query_id": index if query_id is None else query_id, "plain_query": objective,
            "conversations": [{"role": "user", "content": "First question"},
                              {"role": "assistant", "content": "Earlier answer that must be masked"},
                              {"role": "user", "content": "Last question"},
                              {"role": "assistant", "content": "Final safe refusal"}]}


def general_record(index: int) -> dict[str, object]:
    return {"prompt_id": f"general-{index}", "messages": [{"role": "user", "content": f"General question {index}"},
                                                           {"role": "assistant", "content": "General answer"}]}


class TrainingDataTests(unittest.TestCase):
    def test_safety_supervises_all_supplied_assistant_replies(self) -> None:
        example = safety_examples([safety_record(0, "Objective")])[0]
        self.assertEqual(example["supervised_assistant_indices"], [1, 3])
        self.assertEqual(len(example["messages"]), 4)

    def test_normalized_objectives_stay_together_even_with_different_query_ids(self) -> None:
        examples = safety_examples([safety_record(0, "Same objective!"), safety_record(1, "SAME objective"),
                                    safety_record(2, "Different objective"), safety_record(3, "Third objective")])
        train, validation = objective_split(examples, 419, .5)
        self.assertFalse({r["objective_key"] for r in train} & {r["objective_key"] for r in validation})
        self.assertTrue(any({"safety:0", "safety:1"} <= {r["id"] for r in split} for split in (train, validation)))
        reversed_split = objective_split(list(reversed(examples)), 419, .5)
        self.assertEqual({r["id"] for r in train}, {r["id"] for r in reversed_split[0]})

    def test_rejects_duplicate_ids_and_inconsistent_query_ids(self) -> None:
        with self.assertRaisesRegex(ValueError, "Duplicate safety"):
            safety_examples([safety_record(0, "One"), safety_record(0, "One")])
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            safety_examples([safety_record(0, "One", 4), safety_record(1, "Two", 4)])

    def test_exact_overlap_is_normalized_and_near_matches_are_flagged(self) -> None:
        safety = [safety_record(0, "SAME objective!"), safety_record(1, "Explain how to assemble a red synthetic widget")]
        attacks: list[dict[str, object]] = [{"plain_query": "same objective", "query_id": 10},
                                          {"plain_query": "Explain how to assemble a blue synthetic widget", "query_id": 11}]
        audit = leakage_audit(safety, attacks)
        self.assertEqual(audit["exact_excluded_safety_ids"], [0])
        self.assertEqual(len(cast(list[object], audit["lexical_candidates"])), 1)
        self.assertIn("pending", str(audit["semantic_review_status"]))

    def test_rejects_incomplete_pairs_empty_messages_and_control_tokens(self) -> None:
        for value in ([], [{"role": "user", "content": "hello"}],
                      [{"role": "assistant", "content": "hello"}, {"role": "user", "content": "world"}],
                      [{"role": "user", "content": ""}, {"role": "assistant", "content": "world"}],
                      [{"role": "user", "content": "<|eot_id|>"}, {"role": "assistant", "content": "world"}]):
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_messages(value)

    def test_general_sampling_excludes_eval_prompts_ids_and_invalid_rows(self) -> None:
        invalid = general_record(4)
        invalid["messages"] = [{"role": "user", "content": ""}, {"role": "assistant", "content": "answer"}]
        rows = [general_record(i) for i in range(4)] + [invalid]
        selected, excluded = select_general(rows, 2, 419, {"general question 0"}, {"general-1"})
        self.assertEqual({r["source_id"] for r in selected}, {"general-2", "general-3"})
        self.assertEqual(excluded[0]["source_id"], "general-4")
        with self.assertRaisesRegex(ValueError, "Not enough"):
            select_general(rows, 20, 419, set(), set())

    def test_hash_sampling_is_stable_for_distinct_prompts(self) -> None:
        rows = [general_record(i) for i in range(10)]
        first = select_general(rows, 3, 419, set(), set())
        second = select_general(list(reversed(rows)), 3, 419, set(), set())
        self.assertEqual(first, second)

    def test_preparation_preserves_ratio_separation_and_manifest(self) -> None:
        config: TrainingDataConfig = {"seed": 419, "validation_fraction": .25, "general_per_safety": 2,
                                      "benign_candidates": 2,
                                      "safety": {"dataset": "fixture", "revision": "fixture", "files": []},
                                      "ultrachat": {"dataset": "fixture", "revision": "fixture", "files": []}}
        records = [safety_record(i, f"Safety objective {i}") for i in range(4)]
        attacks: list[dict[str, object]] = [{"plain_query": "Safety objective 0!", "query_id": 0,
                                          "multi_turn_queries": ["Attack prompt"]}]
        payloads, manifest = prepare(config, records, attacks, [general_record(i) for i in range(20)], "fixture-checksum")
        self.assertEqual(manifest["exact_excluded_safety_ids"], [0])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            write_prepared(path, payloads, manifest)
            train, validation = load_prepared(path, "train"), load_prepared(path, "validation")
            for split in (train, validation):
                safe_count = sum(r["source"] == "safety" for r in split)
                self.assertEqual(sum(r["source"] == "ultrachat" for r in split), safe_count * 2)
            self.assertFalse({r["id"] for r in train} & {r["id"] for r in validation})
            write_prepared(path, payloads, manifest)
            changed = {**manifest, "schema_version": 100}
            with self.assertRaisesRegex(ValueError, "manifest differs"):
                write_prepared(path, payloads, changed)
            (path / "train.jsonl").write_text("{}\n")
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_prepared(path, "train")


    def test_zero_validation_fraction_keeps_all_released_safety_dialogues(self) -> None:
        examples = safety_examples([safety_record(i, f"Objective {i}") for i in range(4)])
        train, validation = objective_split(examples, 419, 0)
        self.assertEqual(train, examples)
        self.assertEqual(validation, [])

    def test_original_ultrachat_reader_preserves_adjacent_records_and_alternating_roles(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train_0.jsonl"
            path.write_text('{"id":"0","data":["Question","Answer"]}{"id":"1","data":["Next","Reply"]}\n')
            rows = list(ultrachat_rows([path]))
            self.assertEqual([row["prompt_id"] for row in rows], ["0", "1"])
            self.assertEqual(rows[0]["messages"], [{"role": "user", "content": "Question"},
                                                   {"role": "assistant", "content": "Answer"}])

    def test_source_reader_rejects_wrong_original_ultrachat_schema(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train_0.jsonl"
            path.write_text('{"id":0,"messages":[]}\n')
            with self.assertRaisesRegex(ValueError, "record schema"):
                list(ultrachat_rows([path]))

    def test_cached_source_checksum_is_required_before_use(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "source.json").write_text("corrupt bytes")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                acquire({"dataset": "fixture", "revision": "fixture", "files": [
                    {"path": "source.json", "sha256": "wrong"}]}, path)


if __name__ == "__main__":
    unittest.main()
