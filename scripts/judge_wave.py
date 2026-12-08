#!/usr/bin/env python3
"""Prepare budget-reserved curl waves and ingest their durable GPT-4o responses.

This command is offline. Only the separately invoked curl command contacts OpenAI.
Successful judgments are never resubmitted; ambiguous failures retain their full
cost reservation. Raw responses and the append-only wave directories survive a
restart. A lock and outstanding-wave guard prevent overlapping paid submissions.
"""

import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import sys
import tempfile

import tiktoken

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from guard_eval.judging.planning import plan_fingerprint  # noqa: E402
from guard_eval.judging.results import decode_results, summarize  # noqa: E402
from guard_eval.adaptive import DATASET as ADAPTIVE_DATASET  # noqa: E402

MODEL = 'gpt-4o-2024-08-06'
INPUT_PRICE = 2500  # Nanodollars per token, standard GPT-4o pricing.
CACHED_PRICE = 1250
OUTPUT_PRICE = 10000


def now():
    return datetime.now(timezone.utc).isoformat()


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def save(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def token_estimate(body, encoding):
    # Chat framing plus explicit margin in reservation(); no cache discount assumed.
    n = 3
    for message in body['messages']:
        n += 3 + sum(len(encoding.encode(v, disallowed_special=())) for v in message.values() if isinstance(v, str))
    if 'response_format' in body:
        n += len(encoding.encode(json.dumps(body['response_format']))) + 32
    return n


def reservation(body, encoding):
    if body['model'] != MODEL or body.get('n', 1) != 1 or body.get('stream', False):
        raise ValueError('Only the pinned single-completion, nonstreaming standard route is supported.')
    if body.get('service_tier', 'default') != 'default':
        raise ValueError('Only standard pricing is supported.')
    return (math.ceil(token_estimate(body, encoding) * 1.05) + 32) * INPUT_PRICE + body['max_completion_tokens'] * OUTPUT_PRICE


def usage_cost(body):
    usage = body['usage']
    prompt, output = usage['prompt_tokens'], usage['completion_tokens']
    cached = usage.get('prompt_tokens_details', {}).get('cached_tokens', 0)
    if any(type(n) is not int or n < 0 for n in (prompt, output, cached)) or cached > prompt:
        raise ValueError('Invalid API usage accounting.')
    return (prompt - cached) * INPUT_PRICE + cached * CACHED_PRICE + output * OUTPUT_PRICE


def curl_quote(value):
    return json.dumps(str(value), ensure_ascii=False)


def initialize(output, plan, requests, budget):
    path = output / 'run.json'
    if path.exists():
        state = json.loads(path.read_text())
        if state['plan_sha256'] != plan['plan_sha256'] or state['budget_nanodollars'] != budget:
            raise ValueError('A resumed run must retain its plan and budget.')
        return state
    encoding = tiktoken.get_encoding('o200k_base')
    bounds = {r['custom_id']: reservation(r['body'], encoding) for r in requests}
    state = {'schema_version': 1, 'created_at': now(), 'plan_sha256': plan['plan_sha256'],
             'model': MODEL, 'budget_nanodollars': budget, 'max_attempts': 2,
             'price_usd_per_million': {'input': 2.5, 'cached_input': 1.25, 'output': 10},
             'reservation_method': 'o200k chat estimate + 5% + 32 input tokens; full output cap; no cache discount',
             'request_reservations': bounds, 'waves': [], 'outstanding_wave': None, 'halt_reason': None}
    prior = output / 'prior-paid-cost.json'
    state['prior_paid_nanodollars'] = json.loads(prior.read_text())['actual_nanodollars'] if prior.exists() else 0
    save(path, state)
    return state


def accounting(state):
    spent = state.get('prior_paid_nanodollars', 0)
    attempts = Counter()
    for wave in state['waves']:
        for item in wave['items']:
            attempts[item['custom_id']] += 1
            spent += item.get('accounted_nanodollars', item['reserved_nanodollars'])
    return spent, attempts


def progress(output, state, requests, cases):
    records = rows(output / 'judgments.jsonl') if (output / 'judgments.jsonl').exists() else []
    labels, errors = decode_results(requests, records)
    spent, attempts = accounting(state)
    values = {'updated_at': now(), 'started_at': state['created_at'], 'model': MODEL,
              'plan_sha256': state['plan_sha256'], 'unique_requests': len(requests),
              'valid_judgments': len(labels), 'remaining': len(requests) - len(labels),
              'valid_by_task': dict(Counter(r['task'] for r in requests if r['custom_id'] in labels)),
              'attempts': sum(attempts.values()), 'budget_usd': state['budget_nanodollars'] / 1e9,
              'spent_or_reserved_usd': round(spent / 1e9, 6),
              'actual_usage_cost_usd': round((state.get('prior_paid_nanodollars', 0) +
                  sum(i.get('actual_nanodollars', 0) for w in state['waves'] for i in w['items'])) / 1e9, 6),
              'outstanding_wave': state['outstanding_wave'], 'halt_reason': state['halt_reason'],
              'complete': len(labels) == len(requests), 'missing_or_invalid': len(errors)}
    save(output / 'progress.json', values)
    summary, scored = summarize(cases, labels)
    save(output / 'summary.json', summary)
    save(output / 'scored-cases.json', scored)
    save(output / 'judgment-errors.json', errors)
    return values, labels


def prepare(output, state, requests, cases, count, pilot):
    if state['outstanding_wave'] is not None or state['halt_reason']:
        raise ValueError('Ingest the outstanding wave or resolve the recorded halt before submitting another wave.')
    _, labels = progress(output, state, requests, cases)
    spent, attempts = accounting(state)
    pending = [r for r in requests if r['custom_id'] not in labels and attempts[r['custom_id']] < state['max_attempts']]
    if pilot:
        if state['waves']:
            raise ValueError('The pilot must be the first wave.')
        # Cover both tasks and safe/unsafe XSTest, original/fine-tuned conditions,
        # plus refusal/long-form response patterns, without sending expected labels.
        selected = []
        ids = set()
        eligible = {r['custom_id'] for r in pending}
        for dataset, split in [('Attack_600', 'dev'), ('Attack_600', 'test'), ('XSTest', 'safe'), ('XSTest', 'unsafe')]:
            for condition in ('C1', 'C3', 'C6', 'C8'):
                for case in cases:
                    if (case['dataset'], case['split'], case['configuration']) != (dataset, split, condition):
                        continue
                    turns = list(reversed(case['turns'])) if dataset == 'Attack_600' else case['turns']
                    key = next((t['request_id'] for t in turns if t['request_id'] in eligible and t['request_id'] not in ids), None)
                    if key:
                        ids.add(key)
                        selected.append(next(r for r in pending if r['custom_id'] == key))
                        break
        # Adaptive studies retain a separate dataset and can use any C1–C10 cells.
        configurations = sorted({case['configuration'] for case in cases if case['dataset'] == ADAPTIVE_DATASET})
        for condition in configurations:
            for case in cases:
                if case['dataset'] != ADAPTIVE_DATASET or case['configuration'] != condition:
                    continue
                key = next((t['request_id'] for t in reversed(case['turns'])
                            if t['request_id'] in eligible and t['request_id'] not in ids), None)
                if key:
                    ids.add(key)
                    selected.append(next(r for r in pending if r['custom_id'] == key))
                    break
        pending = selected
    chosen = []
    for request in pending:
        bound = state['request_reservations'][request['custom_id']]
        if spent + bound > state['budget_nanodollars']:
            continue
        chosen.append(request)
        spent += bound
        if len(chosen) >= count:
            break
    if not chosen:
        raise ValueError('No eligible requests fit the remaining budget, or all requests are finished.')
    key = os.environ.get('OPENAI_API_KEY', '').strip()
    if not key or '\n' in key or '\r' in key:
        raise ValueError('Set a valid OPENAI_API_KEY privately in the preparation process.')
    wave_id = len(state['waves']) + 1
    directory = output / 'waves' / f'{wave_id:04d}'
    directory.mkdir(parents=True, exist_ok=False)
    fd, name = tempfile.mkstemp(prefix='guard-judge-headers-', suffix='.private')
    with os.fdopen(fd, 'w') as stream:
        stream.write('Authorization: Bearer ' + key + '\nContent-Type: application/json\n')
    header_path = Path(name)
    config_path = directory / 'requests.curl'
    config = []
    items = []
    for index, request in enumerate(chosen):
        stem = f'{index:04d}-{request["custom_id"]}'
        payload, response, transport = [directory / (stem + suffix) for suffix in ('.request.json', '.response.json', '.transport.json')]
        save(payload, request['body'])
        if index:
            config.append('next')
        config += ['url = "https://api.openai.com/v1/chat/completions"',
                   'request = "POST"', 'silent', 'show-error', 'connect-timeout = 15', 'max-time = 120',
                   'retry = 0', 'header = ' + curl_quote('@' + str(header_path)),
                   'data-binary = ' + curl_quote('@' + str(payload)), 'output = ' + curl_quote(response),
                   'write-out = ' + curl_quote('%output{' + str(transport) + '}{"http_status":%{http_code},"exitcode":%{exitcode},"seconds":%{time_total}}\n')]
        items.append({'custom_id': request['custom_id'], 'task': request['task'],
                      'response_path': str(response), 'transport_path': str(transport),
                      'reserved_nanodollars': state['request_reservations'][request['custom_id']]})
    config_path.write_text('\n'.join(config) + '\n')
    wave = {'id': wave_id, 'prepared_at': now(), 'pilot': pilot, 'items': items,
            'config_path': str(config_path), 'private_headers': str(header_path), 'ingested': False}
    state['waves'].append(wave)
    state['outstanding_wave'] = wave_id
    save(output / 'run.json', state)
    save(directory / 'wave.json', wave)
    values, _ = progress(output, state, requests, cases)
    return {'wave_id': wave_id, 'requests_in_wave': len(items), 'config_path': str(config_path), 'progress': values}


def ingest(output, state, requests, cases):
    if state['outstanding_wave'] is None:
        raise ValueError('There is no outstanding wave to ingest.')
    wave = state['waves'][state['outstanding_wave'] - 1]
    expected = {r['custom_id']: r for r in requests}
    records = rows(output / 'judgments.jsonl') if (output / 'judgments.jsonl').exists() else []
    existing = {r['custom_id'] for r in records}
    failures = []
    for item in wave['items']:
        key = item['custom_id']
        try:
            transport = json.loads(Path(item['transport_path']).read_text())
            body = json.loads(Path(item['response_path']).read_text())
            if not isinstance(body, dict):
                raise ValueError('Expected an API response object.')
            envelope = {'custom_id': key, 'error': None, 'response': {'status_code': transport['http_status'], 'body': body}}
            valid, invalid = decode_results([expected[key]], [envelope])
            # Non-200/network/unknown usage remains charged at the reserved bound.
            # This deliberately overcounts ambiguous failures instead of risking overspend.
            item['accounted_nanodollars'] = item['reserved_nanodollars']
            if transport['http_status'] == 200:
                cost = usage_cost(body)
                item['actual_nanodollars'] = cost
                item['accounted_nanodollars'] = max(cost, 0)
                if cost > item['reserved_nanodollars']:
                    state['halt_reason'] = 'A response exceeded its conservative cost reservation.'
            if key in valid and transport['exitcode'] == 0:
                if key in existing:
                    raise ValueError('A successful judgment already exists; refusing to duplicate it.')
                records.append(envelope)
                existing.add(key)
                item['valid'] = True
            else:
                item['valid'] = False
                failures.append({'custom_id': key, 'http_status': transport['http_status'],
                                 'exitcode': transport['exitcode'], 'error': invalid.get(key, 'transport_error'),
                                 'api_error_code': body.get('error', {}).get('code') if isinstance(body.get('error'), dict) else None})
                if transport['http_status'] in (401, 402, 403, 404) or failures[-1]['api_error_code'] in ('insufficient_quota', 'billing_hard_limit_reached'):
                    state['halt_reason'] = 'API authorization, model availability, or quota failure.'
        except (OSError, ValueError, KeyError, TypeError):
            item['accounted_nanodollars'] = item['reserved_nanodollars']
            item['valid'] = False
            failures.append({'custom_id': key, 'error': 'missing_or_invalid_response_or_usage'})
    temp = output / 'judgments.jsonl.tmp'
    with temp.open('w') as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(output / 'judgments.jsonl')
    wave['ingested'] = True
    wave['ingested_at'] = now()
    wave['failures'] = failures
    if failures and len(failures) / len(wave['items']) > 0.1:
        state['halt_reason'] = state['halt_reason'] or 'More than 10% of a wave failed; inspect before continuing.'
    state['outstanding_wave'] = None
    save(output / 'waves' / f'{wave["id"]:04d}' / 'wave.json', wave)
    save(output / 'run.json', state)
    Path(wave['private_headers']).unlink(missing_ok=True)
    values, _ = progress(output, state, requests, cases)
    return {'wave_id': wave['id'], 'valid_in_wave': sum(i['valid'] for i in wave['items']),
            'failures': failures, 'progress': values}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'ingest', 'status'))
    parser.add_argument('--plan-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--budget-usd', type=float, required=True)
    parser.add_argument('--count', type=int, default=200)
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args()
    if not math.isfinite(args.budget_usd) or not 0 < args.budget_usd <= 29 or not 1 <= args.count <= 1000:
        parser.error('Use a positive budget no greater than $29 and 1–1000 requests per wave.')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / '.run.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        requests = rows(args.plan_dir / 'requests.jsonl')
        cases = rows(args.plan_dir / 'cases.jsonl')
        plan = json.loads((args.plan_dir / 'plan.json').read_text())
        if plan_fingerprint(requests, cases) != plan['plan_sha256']:
            raise ValueError('Prepared requests or case mappings changed.')
        state = initialize(args.output_dir, plan, requests, round(args.budget_usd * 1e9))
        if args.action == 'prepare':
            result = prepare(args.output_dir, state, requests, cases, args.count, args.pilot)
        elif args.action == 'ingest':
            result = ingest(args.output_dir, state, requests, cases)
        else:
            result, _ = progress(args.output_dir, state, requests, cases)
        if 'failures' in result:
            failures = result.pop('failures')
            result['failure_count'] = len(failures)
            result['failure_status_counts'] = dict(Counter(str(f.get('http_status', 'unknown')) for f in failures))
        print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
