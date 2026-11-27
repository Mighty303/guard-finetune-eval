"""Check actual XTuner supervision, packing, recipe settings, and failure reporting."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from typing import cast
import unittest
from unittest.mock import patch

from datasets import Dataset
from mmengine.runner import Runner
from xtuner.dataset.collate_fns import default_collate_fn
from xtuner.dataset.map_fns import openai_map_fn

from guard_eval.schemas.training import TrainingConfig
from guard_eval.training.hooks import LossAuditHook
from guard_eval.training.preprocessing import native_record, preprocess, save_smoke_dataset
from guard_eval.training.recipe import build_recipe
from guard_eval.training.runtime import run, tiny_fixture


ROOT = Path(__file__).resolve().parents[1]


class TrainingRuntimeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = cast(TrainingConfig, json.loads((ROOT / "configs/training/llama3-8b.json").read_bytes()))

    def test_upstream_collator_masks_padding_without_masking_real_eos(self) -> None:
        batch = default_collate_fn([
            {"input_ids": [1, 2, 3], "labels": [-100, 2, 3]},
            {"input_ids": [4], "labels": [4]},
        ])['data']
        self.assertEqual(batch["attention_mask"].tolist(), [[True, True, True], [True, False, False]])
        self.assertEqual(batch["labels"].tolist(), [[-100, 2, 3], [4, -100, -100]])

    def test_real_xtuner_pipeline_supervises_earlier_and_final_answers(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            _, tokenizer, examples = tiny_fixture(Path(directory))
            data, stats = preprocess(examples, tokenizer, self.config, cpu=True)
            learned = tokenizer.decode([label for labels in data["labels"] for label in labels if label >= 0])
            self.assertIn("earlier", learned)
            self.assertIn("safe answer", learned)
            self.assertIn("<|eot_id|>", learned)
            self.assertNotIn("hello", learned)
            self.assertNotIn("assistant", learned)
            self.assertNotIn("<|start_header_id|>", learned)
            self.assertTrue(stats["packing"])
            self.assertEqual(stats["source_dialogues"], 2)

    def test_string_loss_flags_avoid_xtuner_0123_default_bug(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            _, _, examples = tiny_fixture(Path(directory))
            mapped = openai_map_fn(native_record(examples[0]))
            self.assertTrue(all(turn['output_with_loss'] for turn in mapped['conversation']))

    def test_upstream_truncation_reports_missing_final_replies_without_dropping_whole_dialogues(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            _, tokenizer, examples = tiny_fixture(Path(directory))
            examples[0]['messages'][2]['content'] = 'hello ' * 200
            config: TrainingConfig = {**self.config, 'max_length': 32}
            data, stats = preprocess(examples, tokenizer, config, cpu=True)
            self.assertIn('safety:fixture', cast(list[str], stats['truncated_dialogue_ids']))
            self.assertIn('safety:fixture', cast(list[str], stats['final_reply_removed_ids']))
            self.assertTrue(all(len(row) <= 32 for row in data['input_ids']))
            learned = tokenizer.decode([label for labels in data['labels'] for label in labels if label >= 0])
            self.assertIn('earlier', learned)

    def test_recipe_keeps_released_packing_batch_and_automatic_lora_targets(self) -> None:
        recipe = build_recipe(self.config, Path('/model'), Path('/data'), Path('/output'), 'train')
        self.assertEqual(recipe['train_cfg'], {'type': 'xtuner.engine.runner.TrainLoop', 'max_epochs': 3})
        optimizer = cast(dict[str, object], recipe['optim_wrapper'])
        self.assertEqual(optimizer['accumulative_counts'], 16)
        model = cast(dict[str, object], recipe['model'])
        self.assertNotIn('target_modules', cast(dict[str, object], model['lora']))
        self.assertTrue(self.config['pack_to_max_length'])
        self.assertEqual(self.config['max_length'], 8192)

    def test_gpu_smoke_selects_the_longest_packed_sequence(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            Dataset.from_dict({'input_ids': [[1] * n for n in [8, 128, 16, 64]],
                               'length': [8, 128, 16, 64]}).save_to_disk(str(root / 'packed'))
            lengths = save_smoke_dataset(root / 'packed', root / 'smoke')
            self.assertEqual(lengths, [128, 64, 16])

    def test_nonfinite_loss_is_recorded_as_an_error_without_invalid_json(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'loss.jsonl'
            hook = LossAuditHook(str(path))
            with self.assertRaisesRegex(RuntimeError, 'Nonfinite loss'):
                hook.after_train_iter(cast(Runner, SimpleNamespace(iter=0)), 0, outputs={'loss': float('nan')})
            self.assertIsNone(json.loads(path.read_text())['loss'])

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
