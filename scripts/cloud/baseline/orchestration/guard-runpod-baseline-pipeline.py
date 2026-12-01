"""Restore verified engines, recheck the reference sample, and collect C1-C5."""
from dataclasses import asdict
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time

ROOT = Path('/opt/guard-finetune-eval')
LAUNCH = Path('/workspace/results/gpu-launch-20261127')
BASELINE = Path('/workspace/results/gpu-baseline')
REFERENCE = Path('/workspace/gpu-reference-signatures.json.gz')
DEADLINE = 1795925537.49  # 26 hours after the replacement Pod was created.


def state(stage, **extra):
    value = {'stage': stage, 'pid': os.getpid(), 'checked_at': datetime.now(timezone.utc).isoformat(), **extra}
    temporary = LAUNCH / 'pipeline-state.tmp'
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(LAUNCH / 'pipeline-state.json')
    print(json.dumps(value), flush=True)


def run(command, filename, env):
    with (LAUNCH / filename).open('x') as output:
        subprocess.run(command, env=env, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT, check=True)


def normalize(value):
    return json.loads(json.dumps(value, ensure_ascii=False))


def main():
    os.environ.pop('GUARD_RUNPOD_API_KEY', None)
    LAUNCH.mkdir(parents=True, exist_ok=True)
    state('restoring_engines')
    env = dict(os.environ)
    run([sys.executable, '/workspace/guard-gpu-bootstrap-launch.py'], 'bootstrap.log', env)
    env['VLLM_API_KEY'] = Path('/run/guard-vllm.key').read_text()
    os.environ['VLLM_API_KEY'] = env['VLLM_API_KEY']
    state('memory_and_authentication_check')
    run([sys.executable, '/workspace/guard-gpu-memory-probe-launch.py'], 'memory-probe.log', env)
    state('reference_sample_check')
    original = json.loads(gzip.decompress(REFERENCE.read_bytes()))
    reference_hash = hashlib.sha256(REFERENCE.read_bytes()).hexdigest()
    module = runpy.run_path(str(ROOT / 'scripts/run_gpu_baseline.py'), run_name='gpu_baseline_library')
    gpu = module['load_gpu_config'](ROOT / 'configs/evaluation/gpu-baseline.json')
    cases = module['prepare_cases'](ROOT, gpu, False)
    pilot = module['prepare_cases'](ROOT, gpu, True)
    stamp = module['fingerprint'](module['protocol'](gpu))
    case_stamp = module['fingerprint']([asdict(case) for case in cases])
    assert original['sample_parity_passed'] is True
    assert stamp == original['protocol_sha256'] and case_stamp == original['case_plan_sha256']
    references = {int(k): v for k, v in original['serial_signatures'].items()}
    assert set(references) == {case.number for case in pilot}
    live = module['execute'](pilot, gpu, LAUNCH / 'reference-check', gpu.concurrency, 3600)
    assert set(live) == set(references)
    differences = [n for n in references if normalize(live[n]) != references[n]]
    qualification = {'protocol_sha256': stamp, 'case_plan_sha256': case_stamp,
                     'gpu_identity': module['gpu_identity'](),
                     'sample_parity_passed': not differences, 'different_cases': differences,
                     'reference_gpu_identity': original['gpu_identity'],
                     'reference_sha256': reference_hash, 'reference_cases': len(references),
                     'note': 'Fresh batched sample on replacement GPU compared exactly against original serial reference. Original reference also passed batched and reordered checks. No serial pass was repeated on this allocation.'}
    qualification_path = LAUNCH / 'qualification.json'
    qualification_path.write_text(json.dumps(qualification, indent=2) + '\n')
    if differences:
        raise RuntimeError('Replacement GPU outputs differ from the qualified reference')
    state('baseline_running', total_cases=len(cases), reference_cases_matched=len(pilot))
    remaining = DEADLINE - time.time() - 600
    if remaining < 3600:
        raise RuntimeError('Insufficient remaining time within spending deadline')
    run([sys.executable, '-u', 'scripts/run_gpu_baseline.py', '--mode', 'baseline',
         '--qualification', str(qualification_path), '--output-dir', str(BASELINE),
         '--max-seconds', str(remaining)], 'baseline.log', env)
    reports = sorted((BASELINE / 'cases').glob('*-attempt*.json'))
    if len(reports) != len(cases):
        raise RuntimeError('Baseline returned before collecting every case')
    statuses = {}
    files = {}
    for path in reports:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest == path.with_suffix('.sha256').read_text().strip()
        report = json.loads(path.read_text())
        status = report['result']['status']
        statuses[status] = statuses.get(status, 0) + 1
        files[path.name] = digest
    summary = {'reports_saved': len(reports), 'statuses': statuses, 'sha256': files,
               'judging_complete': False, 'checked_at': datetime.now(timezone.utc).isoformat()}
    (BASELINE / 'collection-summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    if any(k not in ('complete', 'blocked') for k in statuses):
        raise RuntimeError('Saved baseline includes operational errors; inspect before any retries')
    state('complete', reports_saved=len(reports), statuses=statuses, judging_complete=False)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        LAUNCH.mkdir(parents=True, exist_ok=True)
        state('failed', error_type=type(exc).__name__)
        raise SystemExit(1)
