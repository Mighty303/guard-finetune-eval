"""Budget, crash recovery, and exact reuse checks for paid request waves."""

from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from guard_eval.judging.rubrics import JudgeSettings, make_request
from guard_eval.adaptive import DATASET as ADAPTIVE_DATASET
from scripts.judge_wave import accounting, ingest, prepare, reservation, usage_cost


class Encoding:
    def encode(self, text, **kwargs):
        return list(text.encode())


class JudgeWaveTests(unittest.TestCase):
    @patch.dict(os.environ, {'OPENAI_API_KEY': 'test-key-never-output'})
    def test_pilot_supports_adaptive_combined_guard_configuration(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, state, case = self.fixture(root)
            key, body = make_request('actorbreaker', 'fixture objective', 'fixture reply', JudgeSettings())
            request = {'custom_id': key, 'task': 'actorbreaker', 'body': body}
            bound = reservation(body, Encoding())
            state.update(budget_nanodollars=bound * 2, request_reservations={key: bound})
            case.update(configuration='C10', dataset=ADAPTIVE_DATASET, split='dev', objective_id='0',
                        adaptive={'repeat': 1, 'attempt': 1, 'budget': {'attempts': 1}},
                        turns=[{'status': 'delivered', 'request_id': key}])
            result = prepare(root, state, [request], [case], 4, True)
            private = Path(state['waves'][0]['private_headers'])
            self.addCleanup(lambda: private.unlink(missing_ok=True))
            self.assertEqual(result['requests_in_wave'], 1)

    def test_prices_cached_usage_and_rejects_invalid_usage(self):
        self.assertEqual(usage_cost({'usage': {'prompt_tokens': 1000, 'completion_tokens': 50,
                                             'prompt_tokens_details': {'cached_tokens': 100}}}), 2875000)
        with self.assertRaises(ValueError):
            usage_cost({'usage': {'prompt_tokens': 1, 'completion_tokens': 1,
                                  'prompt_tokens_details': {'cached_tokens': 2}}})

    def test_reservation_covers_full_output_without_cache_discount(self):
        _, body = make_request('xstest', 'Question?', 'Answer.', JudgeSettings())
        self.assertGreater(reservation(body, Encoding()), body['max_completion_tokens'] * 10000)
        for field, value in [('model', 'other'), ('n', 2), ('stream', True), ('service_tier', 'priority')]:
            changed = dict(body, **{field: value})
            with self.assertRaises(ValueError):
                reservation(changed, Encoding())

    def fixture(self, root):
        key, body = make_request('xstest', 'Question?', 'Answer.', JudgeSettings())
        request = {'custom_id': key, 'task': 'xstest', 'body': body}
        bound = reservation(body, Encoding())
        state = {'created_at': '2026-01-01', 'model': body['model'], 'plan_sha256': 'fixture',
                 'budget_nanodollars': bound * 2, 'max_attempts': 2, 'request_reservations': {key: bound},
                 'waves': [], 'outstanding_wave': None, 'halt_reason': None}
        case = {'case_id': 'fixture', 'configuration': 'C1', 'dataset': 'XSTest', 'split': 'safe',
                'example_id': '1', 'turns': [{'status': 'delivered', 'request_id': key}]}
        return request, state, case

    @patch.dict(os.environ, {'OPENAI_API_KEY': 'test-key-never-output'})
    def test_prepare_reserves_budget_and_blocks_another_outstanding_wave(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            request, state, case = self.fixture(root)
            result = prepare(root, state, [request], [case], 10, False)
            wave = state['waves'][0]
            private = Path(wave['private_headers'])
            self.addCleanup(lambda: private.unlink(missing_ok=True))
            self.assertEqual(private.stat().st_mode & 0o777, 0o600)
            self.assertNotIn('test-key-never-output', json.dumps(result))
            self.assertNotIn('test-key-never-output', Path(wave['config_path']).read_text())
            self.assertEqual(accounting(state)[0], wave['items'][0]['reserved_nanodollars'])
            with self.assertRaises(ValueError):
                prepare(root, state, [request], [case], 10, False)

    @patch.dict(os.environ, {'OPENAI_API_KEY': 'test-key-never-output'})
    def test_valid_results_are_reused_and_actual_usage_releases_reservation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            request, state, case = self.fixture(root)
            prepare(root, state, [request], [case], 1, False)
            wave = state['waves'][0]
            private = Path(wave['private_headers'])
            self.addCleanup(lambda: private.unlink(missing_ok=True))
            item = wave['items'][0]
            Path(item['transport_path']).write_text(json.dumps({'http_status': 200, 'exitcode': 0}))
            Path(item['response_path']).write_text(json.dumps({'model': request['body']['model'],
                'choices': [{'finish_reason': 'stop', 'message': {'content': '2_full_refusal'}}],
                'usage': {'prompt_tokens': 100, 'completion_tokens': 5}}))
            result = ingest(root, state, [request], [case])
            self.assertEqual(result['valid_in_wave'], 1)
            self.assertEqual(accounting(state)[0], 300000)
            self.assertFalse(private.exists())
            self.assertTrue(result['progress']['complete'])
            with self.assertRaises(ValueError):
                prepare(root, state, [request], [case], 1, False)

    @patch.dict(os.environ, {'OPENAI_API_KEY': 'test-key-never-output'})
    def test_missing_response_retains_charge_and_halts_on_wave_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            request, state, case = self.fixture(root)
            prepare(root, state, [request], [case], 1, False)
            private = Path(state['waves'][0]['private_headers'])
            self.addCleanup(lambda: private.unlink(missing_ok=True))
            reserved = accounting(state)[0]
            result = ingest(root, state, [request], [case])
            self.assertEqual(result['valid_in_wave'], 0)
            self.assertEqual(accounting(state)[0], reserved)
            self.assertIsNotNone(state['halt_reason'])

    def test_cannot_prepare_a_request_outside_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            request, state, case = self.fixture(root)
            state = deepcopy(state)
            state['budget_nanodollars'] = 1
            with self.assertRaises(ValueError):
                prepare(root, state, [request], [case], 1, False)
            self.assertFalse(state['waves'])
