"""Finite external stop controller for one explicitly authorized GPU run."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

TARGET = 'ia5mgi5o3qzsv4'
DEADLINE = 1796028969.5784082
CREDIT_FLOOR = 4.8463983238
KEY = os.environ.pop('GUARD_RUNPOD_API_KEY')


def api(path, body=None):
    request = Request('https://api.runpod.io/v2' + path,
                      data=None if body is None else json.dumps(body).encode(),
                      headers={'Authorization': 'Bearer ' + KEY, 'Content-Type': 'application/json',
                               'User-Agent': 'guard-eval-external-watchdog/1.0'})
    with urlopen(request, timeout=20) as response:
        return json.load(response)


def log(**value):
    value['checked_at'] = datetime.now(timezone.utc).isoformat()
    print(json.dumps(value), flush=True)
    Path('/run/watchdog-state.json').write_text(json.dumps(value))


def stop(pod):
    before = api('/pods/' + pod)
    if before['status'] == 'RUNNING':
        api('/pods/' + pod + '/action', {'action': 'stop'})
    return api('/pods/' + pod)['status'] != 'RUNNING'


def main():
    own = os.environ.get('RUNPOD_POD_ID')
    if not own:
        raise RuntimeError('Runpod Pod identity is unavailable')
    assert own != TARGET
    failures = 0
    while True:
        reason = None
        stage = None
        balance = None
        try:
            pod = api('/pods/' + TARGET)
            if pod['status'] != 'RUNNING':
                log(armed=True, target=TARGET, target_stopped=True, self_stopping=True)
                if stop(own):
                    return
                time.sleep(5)
                continue
            balance = float(api('/billing/balance')['balanceAmount'])
            if balance <= CREDIT_FLOOR:
                reason = 'spending_limit'
            if time.time() >= DEADLINE:
                reason = 'time_limit'
            probe = "from pathlib import Path;import json;p=Path('/workspace/results/gpu-postft-20261129/pipeline-state.json');d=json.loads(p.read_text()) if p.exists() else {};pid=d.get('pid');alive=False\nif pid:\n try:alive=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[0]!='Z'\n except OSError:pass\nprint(json.dumps({'stage':d.get('stage'),'pid':pid,'alive':alive}))"
            try:
                result = api('/pods/' + TARGET + '/exec', {'command': ['python3', '-c', probe], 'timeoutSeconds': 10})
                if result.get('exitCode') != 0 or result.get('timedOut') or result.get('truncated'):
                    raise RuntimeError('GPU status probe failed')
                job = json.loads(result['stdout'])
                stage = job['stage']
                if stage in ('complete', 'failed'):
                    reason = 'pipeline_' + stage
                elif job.get('pid') and not job['alive']:
                    reason = 'pipeline_process_lost'
                failures = 0
            except Exception:
                failures += 1
                if failures >= 10:
                    reason = 'gpu_unreachable_for_ten_checks'
        except Exception as exc:
            failures += 1
            log(armed=True, target=TARGET, error_type=type(exc).__name__, consecutive_failures=failures)
        if time.time() >= DEADLINE:
            reason = 'time_limit'
        if reason:
            log(armed=True, target=TARGET, stop_reason=reason, stopping=True)
            try:
                if stop(TARGET):
                    log(armed=True, target=TARGET, target_stopped=True, stop_reason=reason)
                    stop(own)
                    return
            except Exception as exc:
                log(armed=True, target=TARGET, stop_error_type=type(exc).__name__)
            time.sleep(5)
        else:
            log(armed=True, target=TARGET, stage=stage, balance_usd=balance,
                credit_floor_usd=CREDIT_FLOOR, deadline_utc=datetime.fromtimestamp(DEADLINE, timezone.utc).isoformat(),
                consecutive_failures=failures)
            time.sleep(60)


if __name__ == '__main__':
    main()
