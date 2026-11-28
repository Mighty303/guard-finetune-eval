"""Training progress must follow persisted losses and verified adapter artifacts."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from guard_eval.runpod.client import RunpodClient
from guard_eval.runpod.monitor import RunpodMonitor
from guard_eval.runpod.remote_status import inspect_training


class TrainingStatusTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.write('pipeline-state.json', {'pid': 17, 'selection': 'final epoch', 'stage': 'gpu-smoke',
                                         'updated_at': '2026-11-28T21:08:42Z', 'planned_micro_iterations': 6})
        self.write('source-verification.json', {'passed': True})
        self.smoke = {'status': 'complete', 'config': {'epochs': 3, 'gradient_accumulation_steps': 16},
                      'training_micro_iterations': 3, 'smoke_sequence_lengths': [8192] * 3,
                      'checks': {'adapter_logit_max_change': 2.0, 'save_reload_logits_match': True},
                      'tokenization': {'packed_sequences': 2}}
        self.write('gpu-smoke/run.json', self.smoke)
        self.losses('gpu-smoke/loss.jsonl', 3)

    def write(self, name, value):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    def losses(self, name, count):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(''.join(json.dumps({'iteration': i, 'loss': 1 / i}) + '\n' for i in range(1, count + 1)))

    def inspect(self):
        with patch('guard_eval.runpod.remote_status.process_alive', return_value=True):
            result = inspect_training(self.root)
        assert result is not None
        return result

    def test_three_losses_do_not_pass_before_adapter_verification(self):
        self.smoke['status'] = 'running'
        self.smoke.pop('checks')
        self.write('gpu-smoke/run.json', self.smoke)
        result = self.inspect()
        self.assertEqual(result['smoke']['completed_steps'], 3)
        self.assertEqual(result['smoke']['status'], 'running')
        self.assertEqual(result['smoke']['checks'][-1]['status'], 'pending')

    def test_smoke_passes_and_partial_append_is_not_a_training_step(self):
        self.write('full/run.json', {**self.smoke, 'status': 'running'})
        self.losses('full/loss.jsonl', 2)
        with (self.root / 'full/loss.jsonl').open('a') as stream:
            stream.write('{"iteration": 3, "loss":')
        result = self.inspect()
        self.assertEqual(result['smoke']['status'], 'passed')
        self.assertEqual(result['fine_tuning']['completed_steps'], 2)
        self.assertEqual(result['fine_tuning']['total_steps'], 6)
        self.assertAlmostEqual(result['fine_tuning']['latest_loss'], .5)

    def test_nonfinite_smoke_loss_is_not_a_pass(self):
        with (self.root / 'gpu-smoke/loss.jsonl').open('a') as stream:
            stream.write('{"iteration":4,"loss":null}\n')
        self.assertEqual(self.inspect()['smoke']['status'], 'failed')

    def test_all_steps_require_final_verification_before_complete(self):
        self.losses('full/loss.jsonl', 6)
        self.write('full/run.json', self.smoke)
        self.write('pipeline-state.json', {'pid': 17, 'selection': 'final epoch', 'stage': 'complete', 'planned_micro_iterations': 6})
        self.assertFalse(self.inspect()['fine_tuning']['adapter_verified'])
        self.write('adapter-manifest.json', {'adapter_model.safetensors': {'sha256': 'verified'}})
        result = self.inspect()['fine_tuning']
        self.assertEqual(result['status'], 'complete')
        self.assertTrue(result['adapter_verified'])

    def test_live_rate_comes_from_training_timers(self):
        path = self.root / 'full/xtuner/session/vis_data/scalars.json'
        path.parent.mkdir(parents=True)
        path.write_text('{"time":6.0,"step":10}\n{"time":7.0,"step":20}\n')
        self.assertEqual(self.inspect()['fine_tuning']['seconds_per_step'], 6.5)

    def test_stopped_pod_preserves_training_and_does_not_claim_completion(self):
        client = RunpodClient('fixture-key', 'fixture-pod', '/workspace/results/training')
        training = self.inspect()
        training['fine_tuning']['status'] = 'running'
        base = {'connection': 'connected', 'pod': {'status': 'RUNNING'}, 'qualification': None, 'training': training}
        monitor = RunpodMonitor(client)
        with patch.object(client, 'snapshot', side_effect=[base, {**base, 'pod': {'status': 'EXITED'}, 'training': None}]):
            monitor.refresh()
            monitor.refresh()
        self.assertEqual(monitor.latest()['training']['fine_tuning']['status'], 'interrupted')
        self.assertEqual(monitor.latest()['training']['smoke']['status'], 'passed')

    def test_training_completion_notifies_once_and_survives_pod_shutdown(self):
        client = RunpodClient('fixture-key', 'fixture-pod', '/workspace/results/training')
        training = self.inspect()
        training['fine_tuning'].update(status='complete', adapter_verified=True)
        base = {'connection': 'connected', 'pod': {'status': 'RUNNING'}, 'qualification': None, 'training': training}
        monitor = RunpodMonitor(client, notify=True)
        with patch.object(client, 'snapshot', side_effect=[base, base, {**base, 'pod': {'status': 'EXITED'}, 'training': None}]), patch.object(monitor, '_notify', return_value=True) as notify:
            for _ in range(3):
                monitor.refresh()
        notify.assert_called_once_with('training_complete')
        self.assertEqual(monitor.latest()['training']['fine_tuning']['status'], 'complete')


if __name__ == '__main__':
    unittest.main()
