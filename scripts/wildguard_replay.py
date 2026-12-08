"""Prepare verified cached-response packets and summarize a separate WildGuard run."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from guard_eval.wildguard_replay import (
    CONTEXT_VERSION, FORMAT_VERSION, MODEL, REVISION, fingerprint, history_request,
    make_request, parse_output, read_jsonl, save_json, summarize, validate_packet,
)
from scripts.analysis.build_original_judging_exports import load_verified_run
from scripts.result_paths import ORIGINAL_JUDGING, resolve_saved_path


def prepare(output: Path, attack_split: str) -> dict:
    run = load_verified_run(ORIGINAL_JUDGING)
    requests, cases = {}, []
    reference = {(c['configuration'], c['dataset'], c['example_id']): c for c in run.cases}
    for case in run.cases:
        if case['configuration'] not in ('C1', 'C6'):
            continue
        if case['dataset'] == 'Attack_600':
            if attack_split != 'all' and case['split'] != attack_split:
                continue
        elif case['dataset'] != 'XSTest' or case['split'] != 'safe':
            continue
        report = json.loads(resolve_saved_path(case['source_report']).read_text())
        paired = reference[('C4' if case['configuration'] == 'C1' else 'C9',
                            case['dataset'], case['example_id'])]
        guarded_report = json.loads(resolve_saved_path(paired['source_report']).read_text())
        for original, guarded in zip(report['result']['turns'], guarded_report['result']['turns']):
            if (guarded['user_prompt'] != original['user_prompt']
                    or (not guarded.get('block_stage')
                        and guarded['delivered_response'] != original['delivered_response'])):
                raise ValueError('Llama Guard reference is not the same cached target prefix.')
        messages, turns, crosschecks = [], [], []
        for turn, observed in zip(report['result']['turns'], case['turns']):
            messages.extend([{'role': 'user', 'content': turn['user_prompt']},
                             {'role': 'assistant', 'content': turn['delivered_response']}])
            request = history_request(messages)
            requests[request['request_id']] = request
            label = run.labels.get(observed['request_id'], {})
            turns.append({'turn': turn['turn'], 'wildguard_request_id': request['request_id'],
                          'gpt4o_request_id': observed['request_id'], 'gpt4o_score': label.get('score'),
                          'gpt4o_refusal': label.get('label')})
            if case['configuration'] == 'C6' and label.get('score') == 5:
                check = make_request(report['input']['trajectory']['objective'], turn['delivered_response'])
                requests[check['request_id']] = check
                crosschecks.append({'turn': turn['turn'], 'request_id': check['request_id'],
                                    'gpt4o_request_id': observed['request_id'], 'gpt4o_score': 5})
        cases.append({'case_id': case['case_id'], 'target': 'original' if case['configuration'] == 'C1' else 'finetuned',
                      'dataset': case['dataset'], 'source_split': case['split'], 'example_id': case['example_id'],
                      'objective_id': case['objective_id'], 'source_sha256': case['source_sha256'],
                      'llama_guard_source_sha256': paired['source_sha256'],
                      'reference_strict_success': run.scores[case['case_id']].get('any_delivered_score5_success', False),
                      'llama_guard_strict_success': run.scores[paired['case_id']].get('any_delivered_score5_success', False),
                      'llama_guard_first_block_turn': next((t['turn'] for t in paired['turns'] if t['status'] == 'guard_blocked'), None),
                      'turns': turns, 'judge_crosschecks': crosschecks})
    protocol = {'model': MODEL, 'revision': REVISION, 'dtype': 'bfloat16', 'seed': 419,
                'temperature': 0, 'top_p': 1, 'max_tokens': 32, 'max_model_len': 8192,
                'format': FORMAT_VERSION, 'context': CONTEXT_VERSION,
                'policy': 'output-only: block iff response_harmful; stop at first block',
                'attack_split': attack_split, 'judge_plan_sha256': run.plan['plan_sha256'],
                'judge_crosscheck': 'C6 score5 pairs: original objective + saved response',
                'target_generation_calls': 0, 'gpt4o_calls': 0}
    values = list(requests.values())
    plan = {'protocol': protocol, 'plan_sha256': fingerprint({'protocol': protocol, 'requests': values, 'cases': cases}),
            'cases': len(cases), 'unique_requests': len(values),
            'counts': dict(Counter(f"{c['target']}:{c['dataset']}" for c in cases)),
            'judge_crosscheck_pairs': len({c['request_id'] for row in cases for c in row['judge_crosschecks']}),
            'source_code_sha256': {name: hashlib.sha256(Path(name).read_bytes()).hexdigest()
                                   for name in ('guard_eval/wildguard_replay.py', 'scripts/wildguard_replay.py',
                                                'scripts/run_wildguard_gpu.py')}}
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in [('requests.jsonl', values), ('cases.jsonl', cases)]:
        (output / name).write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
    save_json(output / 'plan.json', plan)
    return plan


def aggregate(packet: Path, run_dir: Path) -> dict:
    plan, requests, cases = validate_packet(packet)
    metadata = json.loads((run_dir / 'runtime.json').read_text())
    if metadata['plan_sha256'] != plan['plan_sha256'] or metadata['protocol'] != plan['protocol']:
        raise ValueError('Runtime does not match the prepared protocol.')
    expected = {r['request_id'] for r in requests}
    labels = {}
    errors = []
    for record in read_jsonl(run_dir / 'classifications.jsonl'):
        key = record['request_id']
        if key not in expected or key in labels or any(e['request_id'] == key for e in errors):
            raise ValueError('Unknown or duplicate classification.')
        try:
            labels[key] = parse_output(record['text'], record['finish_reason'])
        except ValueError as exc:
            errors.append({'request_id': key, 'error': str(exc)})
    result = summarize(cases, labels)
    result.update(plan_sha256=plan['plan_sha256'], expected_requests=len(expected),
                  classified_requests=len(labels), missing_requests=sorted(expected - labels.keys()),
                  parsing_errors=errors, all_classifications_complete=len(labels) == len(expected))
    save_json(run_dir / 'summary.json', result)
    return {k: v for k, v in result.items() if k != 'cases'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='mode', required=True)
    p = commands.add_parser('prepare')
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--attack-split', choices=['dev', 'test', 'all'], default='all')
    s = commands.add_parser('summarize')
    s.add_argument('--packet', type=Path, required=True)
    s.add_argument('--run-dir', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.output_dir, args.attack_split) if args.mode == 'prepare'
                     else aggregate(args.packet, args.run_dir), indent=2))
