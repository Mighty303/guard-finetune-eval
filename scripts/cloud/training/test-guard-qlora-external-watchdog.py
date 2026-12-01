import os
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch


class WatchdogTests(unittest.TestCase):
    def exercise(self, scenario):
        with patch.dict(os.environ, {'GUARD_RUNPOD_API_KEY': 'fixture-only', 'RUNPOD_POD_ID': 'fixture-controller'}):
            module = runpy.run_path(str(Path(__file__).with_name('guard-qlora-external-watchdog-20261128.py')), run_name='watchdog_test')
            ns = module['main'].__globals__
            states = {ns['TARGET']: 'RUNNING', 'fixture-controller': 'RUNNING'}
            stopped = []
            probes = []

            def api(path, body=None):
                if path == '/billing/balance':
                    return {'balanceAmount': 6 if scenario == 'credit' else 26}
                if path.endswith('/exec'):
                    probes.append(True)
                    if scenario == 'unreachable':
                        raise OSError('simulated unavailable container')
                    stage = 'complete' if scenario == 'complete' else 'failed' if scenario == 'failed' else 'baseline_running'
                    return {'exitCode': 0, 'stdout': __import__('json').dumps({'stage': stage, 'pid': 17, 'alive': scenario != 'process_lost'})}
                if path.endswith('/action'):
                    self.assertEqual(body, {'action': 'stop'})
                    pod = path.split('/')[2]
                    self.assertIn(pod, states)
                    states[pod] = 'EXITED'
                    stopped.append(pod)
                    return {'status': 'EXITED'}
                return {'status': states[path.split('/')[2]]}

            ns.update(api=api, log=lambda **kwargs: None)
            moment = ns['DEADLINE'] + 1 if scenario == 'deadline' else ns['DEADLINE'] - 3600
            with patch.object(ns['time'], 'time', return_value=moment), patch.object(ns['time'], 'sleep'):
                ns['main']()
            self.assertEqual(stopped, [ns['TARGET'], 'fixture-controller'])
            if scenario == 'unreachable':
                self.assertEqual(len(probes), 10)

    def test_completion_stops_gpu_then_controller(self):
        self.exercise('complete')

    def test_failure_stops_gpu_then_controller(self):
        self.exercise('failed')

    def test_credit_limit_stops_gpu_then_controller(self):
        self.exercise('credit')

    def test_time_limit_stops_gpu_then_controller(self):
        self.exercise('deadline')

    def test_lost_pipeline_stops_gpu_then_controller(self):
        self.exercise('process_lost')

    def test_ten_failed_probes_stop_gpu_then_controller(self):
        self.exercise('unreachable')


if __name__ == '__main__':
    unittest.main()
