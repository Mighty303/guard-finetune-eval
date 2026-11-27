"""Check the tensor loss mask and failure reporting without downloading model weights."""

import json
from pathlib import Path
import tempfile
from typing import cast
import unittest
from unittest.mock import patch

from guard_eval.schemas.training import TokenizedExample, TrainingConfig
from guard_eval.training.runtime import Collator, run, tiny_fixture
from guard_eval.training.tokenization import ChatTokenizer, encode_example


ROOT = Path(__file__).resolve().parents[1]


class TrainingRuntimeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = cast(TrainingConfig, json.loads((ROOT / "configs/training/llama3-8b.json").read_bytes()))

    def test_padding_is_never_a_training_target(self) -> None:
        rows: list[TokenizedExample] = [
            {"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1], "labels": [-100, 2, 3]},
            {"input_ids": [4], "attention_mask": [1], "labels": [4]},
        ]
        batch = Collator(99)(rows)
        self.assertEqual(batch["input_ids"].tolist(), [[1, 2, 3], [4, 99, 99]])
        self.assertEqual(batch["attention_mask"].tolist(), [[1, 1, 1], [1, 0, 0]])
        self.assertEqual(batch["labels"].tolist(), [[-100, 2, 3], [4, -100, -100]])

    def test_real_fast_tokenizer_masks_the_earlier_safety_reply(self) -> None:
        _, tokenizer, examples = tiny_fixture(self.config)
        encoded, _ = encode_example(examples[0], cast(ChatTokenizer, tokenizer), "System", 256)
        assert encoded is not None
        labels = [label for label in encoded["labels"] if label != -100]
        self.assertEqual(tokenizer.decode(labels), "safe answer [EOT]")

    def test_existing_result_is_not_changed_by_failed_attempt_to_reuse_directory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            path = output / "run.json"
            path.write_text('{"status": "complete"}\n')
            before = path.read_bytes()
            with self.assertRaisesRegex(ValueError, "not empty"):
                run(self.config, output, output, "cpu-smoke")
            self.assertEqual(before, path.read_bytes())

    def test_preparation_failure_is_saved_in_run_record(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            with patch("guard_eval.training.runtime.prepare_inputs", side_effect=ValueError("tokenizer fixture error")):
                with self.assertRaisesRegex(ValueError, "tokenizer fixture"):
                    run(self.config, output, output, "cpu-smoke")
            record = json.loads((output / "run.json").read_bytes())
            self.assertEqual(record["status"], "error")
            self.assertEqual(record["error"], "tokenizer fixture error")

    def test_real_smoke_fails_before_downloading_without_cuda(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch("torch.cuda.is_available", return_value=False):
            output = Path(directory) / "run"
            with self.assertRaisesRegex(ValueError, "Runpod CUDA"):
                run(self.config, output, output, "smoke")
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
