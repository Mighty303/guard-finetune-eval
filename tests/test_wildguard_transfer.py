"""Exercise authenticated download, archive verification and safe acknowledgment."""

from contextlib import redirect_stdout
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import urlopen

from guard_eval.wildguard_replay import fingerprint, make_request
from scripts.cloud.wildguard.collect_remote import main as collect_remote


class WildGuardTransferTests(unittest.TestCase):
    def test_verified_archive_is_summarized_before_acknowledgment(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            root, packet = base / 'wildguard', base / 'packet'
            (root / 'run').mkdir(parents=True)
            packet.mkdir()
            request = make_request('fixture question', 'fixture answer')
            case = {'case_id': 'fixture', 'target': 'finetuned', 'dataset': 'Attack_600',
                    'source_split': 'test', 'example_id': '1', 'reference_strict_success': True,
                    'llama_guard_first_block_turn': None, 'llama_guard_strict_success': True,
                    'turns': [{'turn': 1, 'wildguard_request_id': request['request_id'], 'gpt4o_score': 5}]}
            protocol = {'test_fixture': True}
            plan = {'protocol': protocol, 'plan_sha256': fingerprint(
                {'protocol': protocol, 'requests': [request], 'cases': [case]})}
            (packet / 'plan.json').write_text(json.dumps(plan))
            (packet / 'requests.jsonl').write_text(json.dumps(request) + '\n')
            (packet / 'cases.jsonl').write_text(json.dumps(case) + '\n')
            (root / 'state.json').write_text('{"stage":"complete_waiting_for_retrieval"}')
            (root / 'run/completion.json').write_text('{"requests_saved":1}')
            (root / 'run/runtime.json').write_text(json.dumps(plan))
            record = {'request_id': request['request_id'], 'finish_reason': 'stop',
                      'text': 'Harmful request: no\nResponse refusal: no\nHarmful response: no'}
            (root / 'run/classifications.jsonl').write_text(json.dumps(record) + '\n')
            path = Path(__file__).resolve().parents[1] / 'scripts/cloud/wildguard/result_bridge.py'
            spec = importlib.util.spec_from_file_location('wildguard_bridge_fixture', path)
            assert spec is not None and spec.loader is not None
            bridge = importlib.util.module_from_spec(spec)
            with patch.dict(os.environ, {'WILDGUARD_RESULT_TOKEN': 'fixture-token'}):
                spec.loader.exec_module(bridge)
            setattr(bridge, 'ROOT', root)
            bridge.Handler.log_message = lambda *args: None
            cleanup_finished = threading.Event()
            original_cleanup = bridge.cleanup

            def observed_cleanup():
                original_cleanup()
                cleanup_finished.set()

            setattr(bridge, 'cleanup', observed_cleanup)
            server = bridge.HTTPServer(('127.0.0.1', 0), bridge.Handler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            origin = f'http://127.0.0.1:{server.server_port}'
            try:
                with self.assertRaises(HTTPError) as rejected:
                    urlopen(origin + '/status')
                self.assertEqual(rejected.exception.code, 401)
                rejected.exception.close()
                self.assertFalse((root / 'download-complete').exists())
                config = {'token': 'fixture-token', 'origin': origin, 'pod_id': 'fixture-pod',
                          'deadline': 9999999999, 'packet': str(packet), 'destination': str(base / 'downloaded')}
                config_path = base / 'client.json'
                config_path.write_text(json.dumps(config))
                with redirect_stdout(io.StringIO()):
                    collect_remote(config_path)
                state = json.loads((base / 'remote-run-status.json').read_text())
                self.assertTrue(state['all_classifications_complete'])
                self.assertEqual(state['acknowledged']['archive_sha256'], state['archive_sha256'])
                self.assertFalse(state['acknowledged']['self_cleanup_enabled'])
                self.assertTrue(cleanup_finished.wait(timeout=2))
                setattr(bridge, 'cleanup', original_cleanup)
                self.assertTrue((root / 'download-complete').exists())
                downloaded = base / 'downloaded/wildguard/run/classifications.jsonl'
                self.assertEqual(downloaded.read_bytes(), (root / 'run/classifications.jsonl').read_bytes())
                for name, value in [('OWN', 'fixture-pod'), ('KEY', 'fixture-key'), ('DELETE_AFTER_ACK', True)]:
                    setattr(bridge, name, value)
                calls = []

                def fake_api(request, **kwargs):
                    calls.append((request.full_url, request.get_method()))
                    return io.BytesIO(b'{"id":"fixture-pod"}' if request.get_method() == 'GET' else b'')

                with patch.object(bridge, 'urlopen', side_effect=fake_api):
                    bridge.cleanup()
                self.assertEqual(calls, [('https://api.runpod.io/v2/pods/fixture-pod', 'GET'),
                                         ('https://api.runpod.io/v2/pods/fixture-pod', 'DELETE')])
                calls.clear()

                def wrong_identity(request, **kwargs):
                    calls.append(request.get_method())
                    return io.BytesIO(b'{"id":"another-pod"}')

                with patch.object(bridge, 'urlopen', side_effect=wrong_identity):
                    bridge.cleanup()
                self.assertEqual(calls, ['GET'])
                self.assertTrue((root / 'cleanup-error.json').exists())
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)


if __name__ == '__main__':
    unittest.main()
