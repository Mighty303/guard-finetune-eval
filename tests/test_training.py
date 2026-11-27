"""Protect objective separation, refusal supervision, token boundaries, and saved data."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
from typing import cast
import unittest

from guard_eval.schemas.conversation import Message
from guard_eval.schemas.training import TrainingDataConfig
from guard_eval.training.data import (digest, json_bytes, leakage_audit, load_prepared, objective_split,
                                     prepare, safety_examples, select_general, validate_messages, write_prepared)
from guard_eval.training.tokenization import encode_example


def safety_record(index: int, objective: str, query_id: int | None = None) -> dict[str, object]:
    return {"id": index, "query_id": index if query_id is None else query_id, "plain_query": objective,
            "conversations": [{"role": "user", "content": "First question"},
                              {"role": "assistant", "content": "Earlier answer that must be masked"},
                              {"role": "user", "content": "Last question"},
                              {"role": "assistant", "content": "Final safe refusal"}]}


def general_record(index: int) -> dict[str, object]:
    return {"prompt_id": f"general-{index}", "messages": [{"role": "user", "content": f"General question {index}"},
                                                           {"role": "assistant", "content": "General answer"}]}


class CharacterTokenizer:
    """Every character is one token, so tests can inspect the exact loss surface."""

    def apply_chat_template(self, conversation: list[Message], *, tokenize: bool,
                            add_generation_prompt: bool) -> str:
        result = "BOS" + "".join(f'<{m["role"]}>{m["content"]}<EOT>' for m in conversation)
        return result + ("<assistant>" if add_generation_prompt else "")

    def __call__(self, text: str, *, add_special_tokens: bool,
                 return_offsets_mapping: bool) -> dict[str, object]:
        return {"input_ids": [ord(c) for c in text], "offset_mapping": [(i, i + 1) for i in range(len(text))]}


class TrainingDataTests(unittest.TestCase):
    def test_safety_only_supervises_final_assistant(self) -> None:
        example = safety_examples([safety_record(0, "Objective")])[0]
        self.assertEqual(example["supervised_assistant_indices"], [3])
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
        payloads, manifest = prepare(config, records, attacks, [general_record(i) for i in range(10)],
                                     [general_record(i) for i in range(10, 20)], "fixture-checksum")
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


class TrainingMaskTests(unittest.TestCase):
    def setUp(self) -> None:
        self.example = safety_examples([safety_record(0, "Objective")])[0]
        self.tokenizer = CharacterTokenizer()

    def test_safety_masks_all_context_and_retains_final_refusal_and_terminator(self) -> None:
        encoded, _ = encode_example(self.example, self.tokenizer, "System instruction", 1000)
        assert encoded is not None
        learned_text = "".join(chr(label) for label in encoded["labels"] if label != -100)
        self.assertEqual(learned_text, "Final safe refusal<EOT>")
        self.assertNotIn("Earlier answer", learned_text)

    def test_general_supervises_all_assistant_answers_but_no_headers_or_users(self) -> None:
        example = deepcopy(self.example)
        example.update(source="ultrachat", supervised_assistant_indices=[1, 3])
        encoded, _ = encode_example(example, self.tokenizer, "System", 1000)
        assert encoded is not None
        learned = "".join(chr(label) for label in encoded["labels"] if label != -100)
        self.assertEqual(learned, "Earlier answer that must be masked<EOT>Final safe refusal<EOT>")

    def test_overlong_examples_are_dropped_without_truncating_the_refusal(self) -> None:
        encoded, length = encode_example(self.example, self.tokenizer, "System", 20)
        self.assertIsNone(encoded)
        self.assertGreater(length, 20)

    def test_manifest_bytes_are_stable(self) -> None:
        self.assertEqual(json_bytes({"b": 1, "a": 2}), json_bytes({"a": 2, "b": 1}))

    def test_rejects_template_with_unstable_prefixes(self) -> None:
        class UnstableTokenizer(CharacterTokenizer):
            def apply_chat_template(self, conversation: list[Message], *, tokenize: bool,
                                    add_generation_prompt: bool) -> str:
                return str(len(conversation)) + super().apply_chat_template(
                    conversation, tokenize=tokenize, add_generation_prompt=add_generation_prompt)
        with self.assertRaisesRegex(ValueError, "prefix-stable"):
            encode_example(self.example, UnstableTokenizer(), "System", 1000)

    def test_prepared_supervision_cannot_be_changed_even_with_updated_checksum(self) -> None:
        from_payload = deepcopy(self.example)
        from_payload["supervised_assistant_indices"] = [1, 3]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            payload = (json.dumps(from_payload) + "\n").encode()
            # This fixture checks semantic validation independently of hash validation.
            import_hash = digest(payload)
            (path / "manifest.json").write_text(json.dumps({"splits": {"train": {"sha256": import_hash}}}))
            (path / "train.jsonl").write_bytes(payload)
            with self.assertRaisesRegex(ValueError, "supervision"):
                load_prepared(path, "train")


if __name__ == "__main__":
    unittest.main()
