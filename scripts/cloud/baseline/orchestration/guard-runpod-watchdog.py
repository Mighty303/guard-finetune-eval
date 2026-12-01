"""Independent billing-stop process for this session's one authorized GPU Pod."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def request(key, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = Request('https://api.runpod.io/v2' + path, data=data,
                  headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json',
                           'User-Agent': 'guard-eval-billing-watchdog/1.0'})
    with urlopen(req, timeout=15) as response:
        return json.load(response)


def write(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pod', required=True)
    parser.add_argument('--deadline', required=True, type=float)
    parser.add_argument('--credit-floor', required=True, type=float)
    parser.add_argument('--directory', required=True, type=Path)
    args = parser.parse_args()
    key = os.environ.pop('GUARD_RUNPOD_API_KEY')
    args.directory.mkdir(parents=True, exist_ok=True)
    status_path = args.directory / 'watchdog.json'
    pod = request(key, '/pods/' + args.pod)
    assert pod['id'] == args.pod and pod['status'] == 'RUNNING'
    assert pod['gpu']['id'] == 'NVIDIA L40S' and pod['cost'] <= 1.09
    balance = float(request(key, '/billing/balance')['balanceAmount'])
    state = {'pod_id': args.pod, 'armed': True,
             'deadline_utc': datetime.fromtimestamp(args.deadline, timezone.utc).isoformat(),
             'credit_floor_usd': args.credit_floor, 'starting_balance_usd': balance,
             'note': 'Separate process inside the Pod; API/network or whole-host failure can prevent a stop.'}
    while True:
        reason = None
        try:
            balance = float(request(key, '/billing/balance')['balanceAmount'])
            state.update(balance_usd=balance, billing_read_ok=True)
            if balance <= args.credit_floor:
                reason = 'spending_limit'
        except Exception as exc:
            state.update(billing_read_ok=False, error_type=type(exc).__name__)
        if time.time() >= args.deadline:
            reason = 'time_limit'
        pipeline = args.directory / 'pipeline-state.json'
        if pipeline.exists():
            try:
                current = json.loads(pipeline.read_text())
                state['pipeline_stage'] = current['stage']
                if current['stage'] in ('complete', 'failed'):
                    reason = 'pipeline_' + current['stage']
                pid = current.get('pid')
                if pid and current['stage'] not in ('complete', 'failed'):
                    try:
                        alive = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[0] != 'Z'
                    except OSError:
                        alive = False
                    if not alive:
                        reason = 'pipeline_process_lost'
            except (OSError, ValueError, KeyError):
                pass
        state['checked_at'] = datetime.now(timezone.utc).isoformat()
        if reason:
            state.update(stop_reason=reason, stop_requested=True)
            write(status_path, state)
            try:
                before = request(key, '/pods/' + args.pod)
                if before['status'] != 'RUNNING':
                    state.update(stop_verified=True, pod_status=before['status'])
                    write(status_path, state)
                    return
                request(key, '/pods/' + args.pod + '/action', {'action': 'stop'})
                # The container may be stopped before this read can execute.
                after = request(key, '/pods/' + args.pod)
                state.update(stop_verified=after['status'] != 'RUNNING', pod_status=after['status'])
            except Exception as exc:
                state['stop_error_type'] = type(exc).__name__
            write(status_path, state)
            time.sleep(5)
        else:
            write(status_path, state)
            time.sleep(30)


if __name__ == '__main__':
    main()
