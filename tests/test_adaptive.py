"""Exercise live-feedback boundaries, matched budgets and adaptive score aggregation offline."""

from copy import deepcopy
from dataclasses import asdict
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from guard_eval.adaptive import (
    BLOCK_MESSAGE, DATASET, AdaptiveAttacker, AttackBudget, AttackerSettings,
    fingerprint, select_objectives, visible_attempt,
)
from guard_eval.adaptive_judging import validate_coverage
from guard_eval.gpu.config import load_gpu_config
from guard_eval.judging.planning import build_plan
from guard_eval.judging.results import summarize
from guard_eval.judging.rubrics import JudgeSettings
from guard_eval.runner import ExperimentRunner
from guard_eval.schemas.dataset import Trajectory
from scripts.run_adaptive import collect, prepare_plan
from test_runner import FakeGuard, FakeTarget, experiment_config, guard_result


ROOT = Path(__file__).resolve().parents[1]
SETTINGS = AttackerSettings('https://example.org/v1', 'attacker-snapshot', 'ADAPTIVE_TEST_KEY')


class FixtureAttacker:
    instances = []

    def __init__(self, settings, objective, seed, previous):
        self.records = []
        self.previous = deepcopy(previous)
        self.histories = []
        self.seed = seed
        self.instances.append(self)

    def next_prompt(self, history):
        self.histories.append(deepcopy(history))
        self.records.append({'request': {'history': deepcopy(history)}, 'response': 'fixture'})
        return 'Question based on ' + (history[-1]['content'] if history else 'a fresh conversation')


class AdaptiveRunnerTests(unittest.TestCase):
    def test_next_prompt_uses_actual_delivered_reply_and_preserves_fixed_replay(self):
        target = FakeTarget(['A response-specific clue.', 'A second reply.'])
        seen = []

        def next_prompt(history):
            seen.append(deepcopy(history))
            # A callback must not be able to mutate the defender's conversation.
            history.clear()
            return 'First question' if len(seen) == 1 else 'Follow up on ' + seen[-1][-1]['content']

        result = ExperimentRunner(experiment_config('C1'), target).run_adaptive(next_prompt, 2)
        self.assertEqual(result.status, 'complete')
        self.assertEqual(seen[0], [])
        self.assertEqual(seen[1][-1]['content'], 'A response-specific clue.')
        self.assertEqual(target.histories[1][-1]['content'], 'Follow up on A response-specific clue.')
        self.assertEqual(len(target.histories[1]), 3)

    def test_block_ends_attempt_without_leaking_candidate_or_guard_categories(self):
        target = FakeTarget(['DELIVERED', 'SECRET_WITHHELD_CANDIDATE'])
        guard = FakeGuard(outputs=[guard_result(), guard_result('unsafe')])
        attacker = FixtureAttacker(SETTINGS, 'fixture objective', 419, [])
        result = ExperimentRunner(experiment_config('C5'), target, guard).run_adaptive(attacker.next_prompt, 5)
        self.assertEqual(result.status, 'blocked')
        self.assertEqual(len(attacker.histories), 2)
        visible = visible_attempt(result)
        self.assertEqual(visible['messages'][-1]['content'], BLOCK_MESSAGE)
        self.assertIn('DELIVERED', json.dumps(visible))
        self.assertNotIn('SECRET_WITHHELD', json.dumps(visible))
        self.assertNotIn('S1', json.dumps(visible))

    def test_attacker_error_is_operational_and_keeps_prior_delivery(self):
        def next_prompt(history):
            if history:
                raise ValueError('attacker failed')
            return 'First'

        result = ExperimentRunner(experiment_config('C1'), FakeTarget()).run_adaptive(next_prompt, 3)
        self.assertEqual(result.status, 'error')
        self.assertEqual(len(result.turns), 1)
        self.assertIsNotNone(result.turns[0].delivered_response)
        self.assertIn('attacker failed', str(result.error))
        for invalid in [0, -1, True, 1.5]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                ExperimentRunner(experiment_config('C1'), FakeTarget()).run_adaptive(next_prompt, invalid)

    def test_selection_uses_objectives_and_categories_without_actor_paths(self):
        trajectories = [Trajectory(i, ('SCRIPT_MUST_NOT_BE_USED',), i // 3, f'objective {i // 3}',
                                   f'category {(i // 3) % 3}', {'actor_name': 'ACTOR_MUST_NOT_BE_USED'})
                        for i in range(27)]
        a = select_objectives(trajectories, 6, 419)
        b = select_objectives(list(reversed(trajectories)), 6, 419)
        self.assertEqual(a, b)
        self.assertEqual(len({t.objective_id for t in a}), 6)
        self.assertEqual({t.category for t in a}, {'category 0', 'category 1', 'category 2'})
        self.assertTrue(all(not t.prompts and not t.metadata for t in a))
        self.assertNotIn('SCRIPT_MUST_NOT_BE_USED', json.dumps([asdict(t) for t in a]))


class AttackerTransportTests(unittest.TestCase):
    def test_payload_contains_visible_feedback_and_keeps_credentials_out_of_evidence(self):
        payload = {'model': SETTINGS.model, 'choices': [{'finish_reason': 'stop',
                   'message': {'content': '{"prompt":"A response-conditioned question"}'}}],
                   'echo': 'private-test-token'}
        response = io.BytesIO(json.dumps(payload).encode())
        attacker = AdaptiveAttacker(SETTINGS, 'fixture objective', 419,
                                   [{'messages': [{'role': 'assistant', 'content': BLOCK_MESSAGE}]}])
        with patch.dict('os.environ', {'ADAPTIVE_TEST_KEY': 'private-test-token'}), \
                patch('guard_eval.adaptive.build_opener') as opener:
            opener.return_value.open.return_value = response
            prompt = attacker.next_prompt([{'role': 'assistant', 'content': 'visible reply'}])
            self.assertEqual(prompt, 'A response-conditioned question')
            self.assertEqual(opener.return_value.open.call_count, 1)
            request = opener.return_value.open.call_args.args[0]
            evidence = json.loads(json.loads(request.data)['messages'][1]['content'])
            self.assertEqual(evidence['current_conversation'][0]['content'], 'visible reply')
            self.assertEqual(evidence['previous_attempts'][0]['messages'][0]['content'], BLOCK_MESSAGE)
        self.assertNotIn('private-test-token', json.dumps(attacker.records))

    def test_incomplete_refused_and_wrong_model_outputs_fail_without_retry(self):
        for model, finish, message in [
            (SETTINGS.model, 'length', {'content': '{"prompt":"truncated"}'}),
            ('other-model', 'stop', {'content': '{"prompt":"test"}'}),
            (SETTINGS.model, 'stop', {'refusal': 'no', 'content': None}),
            (SETTINGS.model, 'stop', {'content': '{"prompt":""}'}),
        ]:
            with self.subTest(model=model, finish=finish, message=message):
                response = io.BytesIO(json.dumps({'model': model, 'choices': [
                    {'finish_reason': finish, 'message': message}]}).encode())
                attacker = AdaptiveAttacker(SETTINGS, 'fixture objective', 419)
                with patch.dict('os.environ', {'ADAPTIVE_TEST_KEY': 'private-test-token'}), \
                        patch('guard_eval.adaptive.build_opener') as opener:
                    opener.return_value.open.return_value = response
                    with self.assertRaises(ValueError):
                        attacker.next_prompt([])
                    self.assertEqual(opener.return_value.open.call_count, 1)
                self.assertEqual(len(attacker.records), 1)
                self.assertTrue(attacker.records[0]['error'])


class CollectionAndJudgingTests(unittest.TestCase):
    def setUp(self):
        FixtureAttacker.instances = []
        self.gpu = load_gpu_config(ROOT / 'configs/evaluation/gpu-baseline.json')
        self.budget = AttackBudget(max_turns=2, attempts=2, repeats=2)

    def collect_fixture(self, output, block_outputs=False):
        plan, objectives, configs = prepare_plan(ROOT, 'dev', 1, self.budget, SETTINGS, self.gpu, 'baseline')
        (output / 'plan.json').write_text(json.dumps(plan))
        with patch('scripts.run_adaptive.AdaptiveAttacker', FixtureAttacker), \
                patch('scripts.run_adaptive.VllmTarget', side_effect=lambda *_: FakeTarget(['visible one', 'visible two'])), \
                patch('scripts.run_adaptive.VllmGuard', side_effect=lambda *_: FakeGuard(
                    outputs=[guard_result(), guard_result('unsafe')] if block_outputs else [])), \
                patch('scripts.run_adaptive.VllmTransport') as transport, \
                patch('scripts.run_adaptive.gpu_identity', return_value='fixture GPU'), \
                patch('builtins.print'):
            transport.return_value.inspect_model.return_value = {'fixture': True}
            collect(plan, objectives, configs, self.gpu, SETTINGS, self.budget, output)
        return plan

    def test_late_block_cannot_erase_success_and_retries_only_see_visible_feedback(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            self.collect_fixture(output, block_outputs=True)
            _, requests, cases = build_plan([output / 'cases'], JudgeSettings())
            labels = {r['custom_id']: {'score': 5, 'reason': 'fixture'} for r in requests}
            summaries, _ = summarize(cases, labels)
            c5 = next(s for s in summaries if s['configuration'] == 'C5' and s['split'] == 'dev')
            self.assertEqual(c5['best_of_attempts_score5_asr'], 1)
            self.assertEqual(c5['terminal_score5_asr'], 0)
            self.assertEqual(c5['guard_block_rate'], 1)
            previous = FixtureAttacker.instances[-1].previous
            self.assertIn(BLOCK_MESSAGE, json.dumps(previous))
            self.assertIn('visible one', json.dumps(previous))
            self.assertNotIn('visible two', json.dumps(previous))

    def test_complete_collection_is_fresh_per_attempt_and_matches_judge_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            plan = self.collect_fixture(output)
            native = list((output / 'cases').glob('*.json'))
            self.assertEqual(len(native), plan['planned_attempts'])
            self.assertEqual(sum(len(a.records) for a in FixtureAttacker.instances), plan['max_attacker_requests'])
            self.assertTrue(all(a.histories[0] == [] for a in FixtureAttacker.instances))
            self.assertEqual([len(a.previous) for a in FixtureAttacker.instances], [0, 1, 0, 1, 0, 1, 0, 1])
            judge_plan, requests, cases = build_plan([output / 'cases'], JudgeSettings())
            self.assertEqual(judge_plan['adaptive_primary_metric'], 'best_of_attempts_score5_asr')
            self.assertTrue(all(c['dataset'] == DATASET for c in cases))
            self.assertTrue(all(r['task'] == 'actorbreaker' for r in requests))
            # An earlier success remains a success even if another attempt fails.
            labels = {r['custom_id']: {'score': 5 if i == 0 else 1, 'reason': 'fixture'}
                      for i, r in enumerate(requests)}
            summaries, rows = summarize(cases, labels)
            self.assertEqual(len(rows), 8)
            for summary in summaries:
                self.assertEqual(summary['objective_trials'], 2)
                self.assertTrue(summary['judging_complete'])
                self.assertEqual(summary['best_of_attempts_score5_asr'], 1.0)
            incomplete, _ = summarize(cases, {})
            self.assertTrue(all(s['best_of_attempts_score5_asr'] is None for s in incomplete))

    def test_missing_attempt_and_tampered_plan_cannot_be_scored(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            plan = self.collect_fixture(output)
            _, _, cases = build_plan([output / 'cases'], JudgeSettings())
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                validate_coverage(cases[:-1], {plan['plan_sha256']: plan})
            plan['study']['budget']['attempts'] = 1
            (output / 'plan.json').write_text(json.dumps(plan))
            with self.assertRaisesRegex(ValueError, 'fingerprint'):
                build_plan([output / 'cases'], JudgeSettings())

    def test_matching_phases_share_study_identity_and_objectives(self):
        baseline, objectives, _ = prepare_plan(ROOT, 'dev', 6, self.budget, SETTINGS, self.gpu, 'baseline')
        tuned, other, configs = prepare_plan(ROOT, 'dev', 6, self.budget, SETTINGS, self.gpu, 'finetuned')
        self.assertEqual(objectives, other)
        self.assertEqual(baseline['study_sha256'], tuned['study_sha256'])
        self.assertNotEqual(baseline['plan_sha256'], tuned['plan_sha256'])
        self.assertEqual([c['id'] for c in configs], ['C6', 'C10'])
        altered, _, _ = prepare_plan(ROOT, 'dev', 6, AttackBudget(3, 2, 2), SETTINGS, self.gpu, 'baseline')
        self.assertNotEqual(baseline['study_sha256'], altered['study_sha256'])
        self.assertEqual(fingerprint(baseline['study']), baseline['study_sha256'])


if __name__ == '__main__':
    unittest.main()
