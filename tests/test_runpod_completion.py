"""A missed final poll must be recoverable without inventing successful training."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from guard_eval.runpod.client import RunpodClient
from guard_eval.runpod.completion import build_completion, recover_completion
from guard_eval.runpod.monitor import RunpodMonitor


class CompletionTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / 'completion.json'
        self.pod, self.results = 'fixture-pod', '/workspace/results/training'
        self.smoke = {'status': 'complete', 'training_micro_iterations': 3, 'smoke_sequence_lengths': [8192] * 3,
                      'final_loss': .8, 'checks': {'save_reload_logits_match': True, 'adapter_logit_max_change': 1}}
        self.proof = {
            'pipeline-state.json': {'stage': 'complete', 'pid': 17, 'planned_micro_iterations': 6,
                                    'finished_at': '2026-11-29T02:58:21Z'},
            'full/run.json': {'status': 'complete', 'adapter_path': self.results + '/full/adapter',
                              'config': {'epochs': 3, 'gradient_accumulation_steps': 16},
                              'tokenization': {'packed_sequences': 2}, 'training_micro_iterations': 6,
                              'checks': {'save_reload_logits_match': True, 'adapter_logit_max_change': 2},
                              'final_loss': .67, 'elapsed_seconds': 60},
            'watchdog-state.json': {'target': self.pod},
            'verification': {'passed': True, 'adapter_hash_mismatches': [], 'micro_iterations': 6, 'adapter_files_verified': 2},
            'source-verification.json': {'passed': True},
            'adapter-manifest.json': {name: {'bytes': 100, 'sha256': 'a' * 64}
                                      for name in ['adapter_config.json', 'adapter_model.safetensors']},
        }
        self.record = build_completion(self.proof, self.smoke, self.pod, self.results)
        self.path.write_text(json.dumps(self.record))
        self.snapshot = {'pod': {'id': self.pod, 'status': 'EXITED'},
                         'target': {'pod_id': self.pod, 'results_dir': self.results}, 'qualification': None, 'training': None}

    def test_restarted_monitor_recovers_verified_completion_without_previous_live_observation(self):
        client = RunpodClient('fixture-key', self.pod, self.results)
        monitor = RunpodMonitor(client, completion_path=self.path)
        with patch.object(client, 'snapshot', return_value=self.snapshot):
            monitor.refresh()
        run = monitor.latest()['training']['fine_tuning']
        self.assertEqual(run['completed_steps'], 6)
        self.assertEqual(run['status'], 'complete')
        self.assertTrue(run['adapter_verified'])

    def test_completion_never_overwrites_live_pod_or_another_run(self):
        for field in ['live', 'pod', 'directory', 'job']:
            snapshot = deepcopy(self.snapshot)
            if field == 'live':
                snapshot['pod']['status'] = 'RUNNING'
            elif field == 'pod':
                snapshot['pod']['id'] = 'other-pod'
            elif field == 'directory':
                snapshot['target']['results_dir'] = '/workspace/results/other'
            else:
                snapshot['training'] = {'id': 'another-job'}
            with self.subTest(field=field):
                self.assertIs(recover_completion(snapshot, self.path), snapshot)

    def test_incomplete_steps_failed_reload_and_checksum_mismatch_cannot_be_imported(self):
        for field in ['steps', 'reload', 'checksum', 'pod']:
            proof = deepcopy(self.proof)
            if field == 'steps':
                proof['verification']['micro_iterations'] = 5
            elif field == 'reload':
                proof['full/run.json']['checks']['save_reload_logits_match'] = False
            elif field == 'checksum':
                proof['verification']['adapter_hash_mismatches'] = ['adapter_model.safetensors']
            else:
                proof['watchdog-state.json']['target'] = 'other-pod'
            with self.subTest(field=field), self.assertRaises(ValueError):
                build_completion(proof, self.smoke, self.pod, self.results)

    def test_corrupt_or_missing_completion_keeps_the_original_observation(self):
        for value in ['{', 'null', '[]', '{}']:
            self.path.write_text(value)
            self.assertIs(recover_completion(self.snapshot, self.path), self.snapshot)
        self.path.unlink()
        self.assertIs(recover_completion(self.snapshot, self.path), self.snapshot)


if __name__ == '__main__':
    unittest.main()
