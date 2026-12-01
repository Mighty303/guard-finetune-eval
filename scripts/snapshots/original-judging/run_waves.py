"""Execute the authorized original-prompt rerun with a $29 total local cap."""
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[4]
os.chdir(ROOT)
os.environ['TIKTOKEN_CACHE_DIR'] = '/private/tmp/guard-judge-token-cache'
spec = importlib.util.spec_from_file_location('judge_wave', ROOT / 'scripts/judge_wave.py')
wave = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wave)
base = Path(__file__).resolve().parent.parent
output = base / 'full-live'
requests = wave.rows(base / 'prepared-plan/requests.jsonl')
cases = wave.rows(base / 'prepared-plan/cases.jsonl')
plan = json.loads((base / 'prepared-plan/plan.json').read_text())
assert wave.plan_fingerprint(requests, cases) == plan['plan_sha256']
encoding = wave.tiktoken.get_encoding('o200k_base')
lock = (output / '.run.lock').open('a')
fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
state = wave.initialize(output, plan, requests, 29_000_000_000)
last_started = None
while True:
    values, labels = wave.progress(output, state, requests, cases)
    print(json.dumps(values), flush=True)
    if values['complete']:
        print('COMPLETE', flush=True)
        break
    if state['halt_reason'] or state['outstanding_wave']:
        raise RuntimeError('Inspection required before resuming recorded halted/outstanding wave.')
    spent, attempts = wave.accounting(state)
    pending = [r for r in requests if r['custom_id'] not in labels and attempts[r['custom_id']] < state['max_attempts']]
    count, reserved, tokens = 0, spent, 0
    for request in pending:
        bound = state['request_reservations'][request['custom_id']]
        if reserved + bound > state['budget_nanodollars']:
            continue
        next_tokens = wave.token_estimate(request['body'], encoding) + request['body']['max_completion_tokens']
        if count and (tokens + next_tokens > 350_000 or count >= 180):
            break
        count += 1
        tokens += next_tokens
        reserved += bound
    if not count:
        print('STOP: no eligible requests fit the remaining budget; saved results retained.', flush=True)
        break
    if last_started is not None:
        remaining = 61 - (time.monotonic() - last_started)
        if remaining > 0:
            time.sleep(remaining)
    prepared = wave.prepare(output, state, requests, cases, count, False)
    print(json.dumps({'prepared_wave': prepared['wave_id'], 'requests': prepared['requests_in_wave'], 'estimated_tokens_with_full_completion_caps': tokens}), flush=True)
    last_started = time.monotonic()
    command = ['curl', '--parallel', '--parallel-max', '8', '--config', prepared['config_path']]
    completed = subprocess.run(command, check=False)
    ingested = wave.ingest(output, state, requests, cases)
    failures = ingested.pop('failures')
    print(json.dumps({'wave':ingested['wave_id'],'valid':ingested['valid_in_wave'],'failures':len(failures),'curl_exitcode':completed.returncode,'progress':ingested['progress']}), flush=True)
    if failures:
        print('STOP: inspect raw failed responses before retrying.', flush=True)
        break
