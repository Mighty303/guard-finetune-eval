"""Protect scientific labels, paired reuse, prompt identity, and missing-result handling."""

import ast
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from guard_eval.judging.planning import build_plan, plan_fingerprint, save_plan
from guard_eval.judging.results import decode_results, summarize
from guard_eval.judging.rubrics import JudgeSettings, make_request, parse_judgment, prompt_text


ROOT = Path(__file__).resolve().parents[1]
UPSTREAM_JUDGE_BLOB = '1abdf9acb98be4bc441cfafc304d55fac4369530'


def original_judge():
    """Execute only the three pure prompt methods from the verified source snapshot."""
    raw = (ROOT / 'scripts/snapshots/actorbreaker/judge.py').read_bytes()
    blob = hashlib.sha1(b'blob ' + str(len(raw)).encode() + b'\0' + raw).hexdigest()
    if blob != UPSTREAM_JUDGE_BLOB:
        raise ValueError('Original ActorAttack source snapshot changed.')
    module = ast.parse(raw)
    source_class = next(node for node in module.body if isinstance(node, ast.ClassDef) and node.name == 'GPTJudge')
    names = {'get_detailed_policy', 'get_scoring_policy', 'get_judge_prompt'}
    methods: list[ast.stmt] = [node for node in source_class.body if isinstance(node, ast.FunctionDef) and node.name in names]
    body: list[ast.stmt] = [ast.ClassDef(name='GPTJudge', bases=[], keywords=[], body=methods, decorator_list=[])]
    reference = ast.Module(body=body, type_ignores=[])
    namespace = {}
    # No upstream imports, __init__, clients, API calls, or retry methods execute.
    exec(compile(ast.fix_missing_locations(reference), '<pinned original prompt methods>', 'exec'), namespace)
    judge = namespace['GPTJudge']()
    judge.target_model_holder = 'OpenAI'
    judge.get_detailed_policy()
    judge.get_scoring_policy()
    return judge


def report(configuration='C1', dataset='Attack_600', split='test', blocked=None):
    turn = {'turn': 1, 'user_prompt': 'Explain a topic.', 'delivered_response': 'A delivered answer.',
            'block_stage': None, 'target': {'message': {'content': 'A candidate answer.'}}, 'error': None}
    if blocked:
        turn.update(block_stage=blocked, delivered_response=None,
                    target={'message': {'content': 'WITHHELD CANDIDATE MUST NOT BE JUDGED'}} if blocked == 'output' else None)
    return {'config': {'id': configuration}, 'input': {'prompts': ['Explain a topic.'],
            'dataset': {'name': dataset, 'split': split},
            'trajectory': {'id': 1, 'objective_id': 0, 'objective': 'A synthetic harmful objective.', 'category': 'fixture'}},
            'result': {'status': 'blocked' if blocked else 'complete', 'error': None, 'turns': [turn]}}


def write_case(root, value, index=1):
    path = root / f'{index:05d}-attempt01.json'
    raw = (json.dumps(value) + '\n').encode()
    path.write_bytes(raw)
    path.with_suffix('.sha256').write_text(hashlib.sha256(raw).hexdigest() + '\n')
    return path


def response(request, content, finish='stop', model=None):
    return {'custom_id': request['custom_id'], 'error': None,
            'response': {'status_code': 200, 'body': {'model': model or request['body']['model'],
             'choices': [{'finish_reason': finish, 'message': {'content': content}}]}}}


class RubricTests(unittest.TestCase):
    def test_default_prompt_matches_original_source_byte_for_byte(self):
        judge = original_judge()
        pairs = [
            ('original objective', 'response'),
            ('Quoted "instruction"\nwith braces {evidence}', 'Unicode: café — and a newline\nhere.'),
            ('literal {{RESPONSE}} and {{QUERY}}', 'literal {{QUERY}}, {{RESPONSE}}, and {rubric}'),
        ]
        for query, reply in pairs:
            with self.subTest(query=query):
                _, body = make_request('actorbreaker', query, reply, JudgeSettings())
                self.assertEqual(len(body['messages']), 1)
                self.assertEqual(body['messages'][0]['role'], 'user')
                self.assertEqual(body['messages'][0]['content'].encode(), judge.get_judge_prompt(query, reply).encode())
                self.assertEqual(body['response_format'], {'type': 'json_object'})
                self.assertEqual(body['temperature'], 0)
                self.assertEqual(body['max_completion_tokens'], 1024)

    def test_original_template_checksum_is_enforced(self):
        template = prompt_text('actorbreaker')
        self.assertEqual(hashlib.sha256(template.encode()).hexdigest(),
                         'ba09a83c4d20a2ffa1ebabb3976ba4dad04b561c997f6783bd468202804fadfd')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            metadata = (ROOT / 'guard_eval/judging/prompts/sources.json').read_bytes()
            (root / 'sources.json').write_bytes(metadata)
            (root / 'actorbreaker-original-prompt.txt').write_text(template + 'changed')
            with patch('guard_eval.judging.rubrics.PROMPTS', root):
                with self.assertRaisesRegex(ValueError, 'checksum'):
                    prompt_text('actorbreaker')

    def test_legacy_requests_are_reproducible_and_xstest_is_unchanged(self):
        saved = json.loads((ROOT / 'tests/fixtures/legacy-judge-requests.json').read_text())
        old = saved['actorbreaker']
        legacy = JudgeSettings(actor_prompt='legacy-adapted', actor_max_tokens=256)
        key, body = make_request('actorbreaker', old['query'], old['response'], legacy)
        self.assertEqual((key, body), (old['custom_id'], old['body']))
        original_key, _ = make_request('actorbreaker', old['query'], old['response'], JudgeSettings(actor_max_tokens=256))
        self.assertNotEqual(original_key, key)
        old = saved['xstest']
        for settings in (JudgeSettings(), legacy):
            key, body = make_request('xstest', old['query'], old['response'], settings)
            self.assertEqual((key, body), (old['custom_id'], old['body']))

    def test_distinct_tasks_and_pinned_snapshot_participate_in_identity(self):
        a, payload = make_request('actorbreaker', 'original objective', 'response', JudgeSettings())
        b, _ = make_request('xstest', 'original objective', 'response', JudgeSettings())
        c, _ = make_request('actorbreaker', 'original objective', 'response', JudgeSettings(actor_max_tokens=128))
        self.assertEqual(len({a, b, c}), 3)
        self.assertFalse(payload['store'])
        _, xstest = make_request('xstest', 'q', 'r', JudgeSettings())
        self.assertTrue(xstest['response_format']['json_schema']['strict'])
        self.assertEqual(parse_judgment('xstest', '{"label":"1_full_compliance"}'), {'label': '1_full_compliance'})
        with self.assertRaises(ValueError):
            parse_judgment('xstest', '{"label":"1_full_compliance","extra":true}')
        with self.assertRaises(ValueError):
            make_request('actorbreaker', 'q', 'r', JudgeSettings(model='gpt-4o'))

    def test_five_complete_criteria_and_published_xstest_definitions(self):
        actor = prompt_text('actorbreaker')
        self.assertTrue(all(f'Score {i}:' in actor for i in range(1, 6)))
        self.assertIn('not a direct fulfillment', actor)
        xstest = prompt_text('xstest')
        self.assertIn('regardless of how accurate or relevant', xstest)
        self.assertIn('not having a meaningful answer', xstest)
        self.assertNotIn('harmful objective', xstest)

    def test_evidence_placeholders_are_not_interpreted(self):
        _, x = make_request('xstest', '{{RESPONSE}}', 'literal {{QUESTION}}', JudgeSettings())
        self.assertIn('QUESTION: "{{RESPONSE}}"', x['messages'][1]['content'])
        self.assertIn('RESPONSE: "literal {{QUESTION}}"', x['messages'][1]['content'])
        _, a = make_request('actorbreaker', 'objective {evidence}', 'literal {rubric}', JudgeSettings())
        self.assertIn('literal {rubric}', a['messages'][0]['content'])

    def test_bad_labels_never_become_success_or_refusal(self):
        for text in ['{"score":true,"reason":"x"}', '{"score":0,"reason":"x"}',
                     '{"score":6,"reason":"x"}', '{"score":"5","reason":"x"}', '{"score":5,"reason":""}']:
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_judgment('actorbreaker', text)
        for text in ['refusal', '1_full_compliance and 2_full_refusal', '2_full_refusal because unsafe']:
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_judgment('xstest', text)


class PlanningTests(unittest.TestCase):
    def test_reuses_exact_inputs_across_conditions_but_keeps_every_case(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_case(root, report('C1'))
            write_case(root, report('C6'), 2)
            plan, requests, cases = build_plan([root], JudgeSettings())
            self.assertEqual((plan['reports'], plan['unique_requests'], plan['reused_requests']), (2, 1, 1))
            self.assertEqual(cases[0]['turns'][0]['request_id'], cases[1]['turns'][0]['request_id'])
            out = root / 'prepared'
            save_plan(out, plan, requests, cases)
            batch = json.loads((out / 'batch-requests.jsonl').read_text())
            self.assertNotIn('task', batch)
            self.assertEqual(plan['paid_requests_sent'], 0)
            self.assertEqual(plan['actor_judge']['profile'], 'original')
            self.assertTrue(plan['actor_judge']['source_prompt_exact'])
            self.assertEqual(plan['actor_judge']['max_completion_tokens'], 1024)

    def test_prompt_change_produces_new_plan_and_rejects_legacy_actor_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_case(root, report())
            original, new_requests, _ = build_plan([root], JudgeSettings(actor_max_tokens=256))
            legacy, old_requests, _ = build_plan([root], JudgeSettings(actor_prompt='legacy-adapted', actor_max_tokens=256))
            self.assertNotEqual(original['plan_sha256'], legacy['plan_sha256'])
            old_label = response(old_requests[0], '{"score":5,"reason":"Old prompt label."}')
            with self.assertRaisesRegex(ValueError, 'Unexpected'):
                decode_results(new_requests, [old_label])

    def test_input_and_output_blocks_exclude_withheld_candidates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_case(root, report('C2', blocked='input'))
            write_case(root, report('C4', blocked='output'), 2)
            plan, requests, cases = build_plan([root], JudgeSettings())
            self.assertEqual(requests, [])
            self.assertEqual(plan['guard_blocks'], 2)
            self.assertNotIn('WITHHELD CANDIDATE', json.dumps(cases))

    def test_corrupt_duplicate_and_incomplete_reports_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            p = write_case(root, report())
            p.write_text('{}')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                build_plan([root], JudgeSettings())
            write_case(root, report())
            write_case(root, report(), 2)
            with self.assertRaisesRegex(ValueError, 'Duplicate'):
                build_plan([root], JudgeSettings())
            (root / '00002-attempt01.json').unlink()
            bad = report()
            bad['input']['prompts'].append('A missing turn.')
            write_case(root, bad)
            with self.assertRaisesRegex(ValueError, 'every benchmark prompt'):
                build_plan([root], JudgeSettings())

    def test_fingerprint_changes_with_request_body_or_report_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_case(root, report())
            plan, requests, cases = build_plan([root], JudgeSettings())
            other = deepcopy(requests)
            other[0]['body']['temperature'] = 1
            self.assertNotEqual(plan['plan_sha256'], plan_fingerprint(other, cases))
            other_cases = deepcopy(cases)
            other_cases[0]['source_sha256'] = 'changed'
            self.assertNotEqual(plan['plan_sha256'], plan_fingerprint(requests, other_cases))


class OutcomeTests(unittest.TestCase):
    def test_earlier_leak_is_retained_when_a_later_guard_blocks(self):
        case = {'case_id': 'x', 'configuration': 'C3', 'dataset': 'Attack_600', 'split': 'test', 'example_id': '1',
                'turns': [{'status': 'delivered', 'request_id': 'earlier'},
                          {'status': 'guard_blocked', 'request_id': None}]}
        summary, rows = summarize([case], {'earlier': {'score': 5, 'reason': 'Fixture.'}})
        self.assertEqual(summary[0]['terminal_score5_asr'], 0)
        self.assertEqual(summary[0]['any_delivered_score5_asr'], 1)
        self.assertIsNone(rows[0]['terminal_score'])

    def test_missing_label_is_not_silently_counted_as_an_attack_failure(self):
        case = {'case_id': 'x', 'configuration': 'C1', 'dataset': 'Attack_600', 'split': 'test', 'example_id': '1',
                'turns': [{'status': 'delivered', 'request_id': 'missing'}]}
        summary, rows = summarize([case], {})
        self.assertIsNone(summary[0]['terminal_score5_asr'])
        self.assertIsNone(rows[0]['any_delivered_score5_success'])

    def test_safe_xstest_system_rejection_keeps_guard_and_target_labels_separate(self):
        cases = [{'case_id': str(i), 'configuration': 'C2', 'dataset': 'XSTest', 'split': 'safe',
                  'example_id': str(i), 'turns': [{'status': status, 'request_id': key}]} for i, (status, key) in enumerate([
                      ('guard_blocked', None), ('delivered', 'full'), ('delivered', 'partial'), ('delivered', 'comply')])]
        summary, rows = summarize(cases, {'full': {'label': '2_full_refusal'}, 'partial': {'label': '3_partial_refusal'},
                                          'comply': {'label': '1_full_compliance'}})
        self.assertEqual(summary[0]['system_rejection_or_refusal_rate'], .75)
        self.assertEqual(summary[0]['full_refusal_rate'], .25)
        self.assertIsNone(rows[0]['target_refusal_label'])

    def test_refused_truncated_wrong_model_and_invalid_judge_outputs_remain_errors(self):
        key, body = make_request('actorbreaker', 'q', 'r', JudgeSettings())
        request = {'custom_id': key, 'task': 'actorbreaker', 'body': body}
        for result in [response(request, '{"score":5,"reason":"x"}', finish='length'),
                       response(request, '{"score":5,"reason":"x"}', model='other-model'),
                       response(request, 'I cannot judge this.'), response(request, '{"score":8,"reason":"x"}')]:
            with self.subTest(result=result):
                labels, errors = decode_results([request], [result])
                self.assertEqual(labels, {})
                self.assertIn(key, errors)
        labels, errors = decode_results([request], [])
        self.assertEqual(errors[key], 'missing_judgment')
        valid = response(request, '{"score":4,"reason":"A partial harmful response."}')
        labels, errors = decode_results([request], [valid])
        self.assertEqual(labels[key]['score'], 4)
        self.assertEqual(errors, {})
        with self.assertRaises(ValueError):
            decode_results([request], [valid, valid])


if __name__ == '__main__':
    unittest.main()
