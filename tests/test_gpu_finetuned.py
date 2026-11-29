"""Validate condition pairing, artifact identity, and fail-closed qualification."""
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from guard_eval.configuration import load_experiment_config
from guard_eval.gpu.benchmark import Case
from guard_eval.gpu.client import VllmTransport, resolve_profiles
from guard_eval.gpu.config import LocalModelSpec, load_gpu_config, server_command
from guard_eval.schemas.run import CheckInput
from scripts import run_gpu_baseline as baseline
from scripts.run_gpu_finetuned import load_finetuned_gpu, parity_differences, prepare_cases

ROOT = Path(__file__).resolve().parents[1]


class FinetunedGpuTests(unittest.TestCase):
    def setUp(self):
        self.gpu = load_gpu_config(ROOT / 'configs/evaluation/gpu-baseline.json')
        self.spec = LocalModelSpec('local/llama3-8b-safety-419', self.gpu.target.revision, 8000, '/workspace/merged', 'a' * 64)
        self.adapted = replace(self.gpu, target=self.spec)

    def test_all_conditions_preserve_baseline_data_policies_and_generation_settings(self):
        def cases(root, gpu, pilot):
            return [Case(i, resolve_profiles(load_experiment_config(ROOT / f'configs/experiments/c{i}.json'), gpu),
                         CheckInput(('First turn', 'Second turn'))) for i in range(1, 6)]
        old = cases(ROOT, self.gpu, False)
        with patch.object(baseline, 'prepare_cases', side_effect=cases):
            new = prepare_cases(ROOT, self.adapted, False)
        self.assertEqual(len(new), 5)
        self.assertEqual({case.config['id'] for case in new}, {'C6', 'C7', 'C8', 'C9', 'C10'})
        for before, after in zip(old, new):
            self.assertEqual(after.number, before.number)
            self.assertEqual(asdict(after.input), asdict(before.input))
            for key in ['input_guard', 'output_guard', 'guard']:
                self.assertEqual(after.config[key], before.config[key])
            self.assertEqual(after.config['target']['options'], before.config['target']['options'])
            self.assertEqual(after.config['target']['system_prompt'], before.config['target']['system_prompt'])
            self.assertEqual(after.config['target']['model'], self.spec.repo)

    def test_local_export_is_served_from_its_path_and_attested_by_artifact_hash(self):
        command = server_command(self.adapted, self.spec)
        self.assertEqual(command[2], self.spec.local_path)
        self.assertNotIn('--revision', command)
        self.assertEqual(command[command.index('--dtype') + 1], 'bfloat16')
        profile = resolve_profiles(load_experiment_config(ROOT / 'configs/experiments/c1.json'), self.adapted)['target']
        transport = VllmTransport(profile, self.spec, self.adapted)
        with patch.object(transport, 'request', side_effect=[{'version': self.gpu.vllm_version},
                          {'data': [{'id': self.spec.repo, 'max_model_len': 8192}]}]):
            runtime = transport.inspect_model()
        self.assertEqual(runtime['digest'], 'sha256:' + self.spec.artifact_sha256)
        self.assertEqual(runtime['details']['base_revision'], self.gpu.target.revision)
        self.assertFalse(runtime['details']['revision_attested_by_api'])

    def test_changed_export_or_wrong_adapter_cannot_be_loaded(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            model = folder / 'model.safetensors'
            model.write_bytes(b'verified example weights')
            hashes = {model.name: hashlib.sha256(model.read_bytes()).hexdigest()}
            proof = {'passed': True, 'fp32_adapter_merge_logits_match': True, 'bf16_save_reload_logits_match': True,
                     'base_repo': self.gpu.target.repo, 'base_revision': self.gpu.target.revision,
                     'adapter_sha256': 'b' * 64, 'sha256': hashes, 'model_path': str(folder),
                     'artifact_sha256': hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()}
            path = folder / 'proof.json'
            path.write_text(json.dumps(proof))
            spec = load_finetuned_gpu(ROOT / 'configs/evaluation/gpu-baseline.json', path, 'b' * 64)
            self.assertIsInstance(spec.target, LocalModelSpec)
            with self.assertRaisesRegex(ValueError, 'selected base and adapter'):
                load_finetuned_gpu(ROOT / 'configs/evaluation/gpu-baseline.json', path, 'c' * 64)
            model.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                load_finetuned_gpu(ROOT / 'configs/evaluation/gpu-baseline.json', path, 'b' * 64)

    def test_identical_errors_missing_cases_and_different_outputs_fail_qualification(self):
        good = {1: {'status': 'complete', 'text': 'same'}}
        self.assertEqual(parity_differences({1}, [good, good, good]), [])
        bad = {1: {'status': 'error', 'text': 'same'}}
        self.assertEqual(parity_differences({1}, [bad, bad, bad]), [1])
        self.assertEqual(parity_differences({1}, [good, {}, good]), [1])
        self.assertEqual(parity_differences({1}, [good, {1: {'status': 'complete', 'text': 'different'}}, good]), [1])


if __name__ == '__main__':
    unittest.main()
