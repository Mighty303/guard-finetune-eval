"""Collect the frozen baseline while its replacement-GPU reference check runs."""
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
DEADLINE = 1795925537.49


def write(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def state(stage, **extra):
    value = {'stage': stage, 'pid': os.getpid(), 'checked_at': datetime.now(timezone.utc).isoformat(), **extra}
    write(LAUNCH / 'pipeline-state.json', value)
    print(json.dumps(value), flush=True)


def signature(result):
    return {'status': result['status'], 'error': result['error'], 'messages': result['messages'],
            'turns': [{'turn': t['turn'], 'delivered': t['delivered_response'], 'block': t['block_stage'],
                       'target': None if t['target'] is None else [t['target']['message'], t['target']['done_reason']],
                       'input': None if t['input_guard'] is None else [t['input_guard']['decision'], t['input_guard']['categories'], t['input_guard']['generation']['text']],
                       'output': None if t['output_guard'] is None else [t['output_guard']['decision'], t['output_guard']['categories'], t['output_guard']['generation']['text']]}
                      for t in result['turns']]}


def load():
    module = runpy.run_path(str(ROOT / 'scripts/run_gpu_baseline.py'), run_name='gpu_baseline_library')
    gpu = module['load_gpu_config'](ROOT / 'configs/evaluation/gpu-baseline.json')
    reference_path = Path('/workspace/gpu-reference-signatures.json.gz')
    reference = json.loads(gzip.decompress(reference_path.read_bytes()))
    all_cases = module['prepare_cases'](ROOT, gpu, False)
    plan = {'protocol_sha256': module['fingerprint'](module['protocol'](gpu)),
            'case_plan_sha256': module['fingerprint']([asdict(case) for case in all_cases]),
            'full_cases': len(all_cases)}
    assert plan['protocol_sha256'] == reference['protocol_sha256']
    assert plan['case_plan_sha256'] == reference['case_plan_sha256']
    return module, gpu, reference, all_cases, plan


def worker(mode):
    os.environ.pop('GUARD_RUNPOD_API_KEY', None)
    os.environ['VLLM_API_KEY'] = Path('/run/guard-vllm.key').read_text()
    module, gpu, reference, all_cases, plan = load()
    if mode == 'baseline':
        # Keep validation pending explicitly; do not fabricate a passed qualification.
        BASELINE.mkdir(exist_ok=False)
        write(BASELINE / 'plan.json', plan)
        write(BASELINE / 'validation.json', {'status': 'pending', 'reason': 'Concurrent fresh reference check on replacement GPU',
                                           'reference_gpu_identity': reference['gpu_identity'], 'gpu_identity': module['gpu_identity']()})
        module['execute'](all_cases, gpu, BASELINE / 'cases', gpu.concurrency, DEADLINE - time.time() - 600)
        return
    pilot = module['prepare_cases'](ROOT, gpu, True)
    folder = LAUNCH / 'reference-check'
    module['execute'](pilot, gpu, folder, gpu.concurrency, min(7200, DEADLINE - time.time() - 600), resume=True)
    live = {}
    for case in pilot:
        paths = sorted(folder.glob(f'{case.number:05d}-attempt*.json'))
        assert paths
        path = paths[-1]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == path.with_suffix('.sha256').read_text().strip()
        live[str(case.number)] = signature(json.loads(path.read_text())['result'])
    assert set(live) == set(reference['serial_signatures'])
    differences = [int(n) for n in live if live[n] != reference['serial_signatures'][n]]
    qualification = {**plan, 'gpu_identity': module['gpu_identity'](), 'sample_parity_passed': not differences,
                     'different_cases': differences, 'reference_gpu_identity': reference['gpu_identity'],
                     'reference_sha256': hashlib.sha256(Path('/workspace/gpu-reference-signatures.json.gz').read_bytes()).hexdigest(),
                     'note': 'Fresh batched reference check on replacement GPU, concurrent with provisional baseline collection. Original reference passed serial, batched and reordered checks. Server max_num_seqs remains4; each client worker pool has concurrency4.'}
    write(LAUNCH / 'qualification.json', qualification)
    if differences:
        raise RuntimeError('Replacement GPU reference mismatch')


def coordinator():
    env = dict(os.environ)
    env.pop('GUARD_RUNPOD_API_KEY', None)
    jobs = {}
    for mode, filename in (('baseline', 'baseline.log'), ('reference', 'reference-check-continued.log')):
        with (LAUNCH / filename).open('x') as output:
            jobs[mode] = subprocess.Popen([sys.executable, '-u', __file__, mode], env=env, cwd=ROOT,
                                           stdout=output, stderr=subprocess.STDOUT)
    state('baseline_running_validation_pending', baseline_pid=jobs['baseline'].pid, reference_pid=jobs['reference'].pid,
          total_cases=5250, validation='pending', server_max_num_seqs=4)
    accepted = False
    try:
        while True:
            for mode, process in jobs.items():
                if process.poll() is not None and process.returncode != 0:
                    raise RuntimeError(mode + ' worker failed')
            if jobs['reference'].poll() == 0 and not accepted:
                qualification = json.loads((LAUNCH / 'qualification.json').read_text())
                assert qualification['sample_parity_passed'] is True
                write(BASELINE / 'validation.json', {'status': 'passed', 'qualification': str(LAUNCH / 'qualification.json'),
                                                   'checked_at': datetime.now(timezone.utc).isoformat()})
                accepted = True
                state('baseline_running', total_cases=5250, validation='passed', reference_cases_matched=130,
                      baseline_pid=jobs['baseline'].pid)
            if jobs['baseline'].poll() == 0 and accepted:
                break
            # Detect a reference mismatch from completed case reports early.
            references = json.loads(gzip.decompress(Path('/workspace/gpu-reference-signatures.json.gz').read_bytes()))['serial_signatures']
            for path in (LAUNCH / 'reference-check').glob('*-attempt*.json'):
                if not path.with_suffix('.sha256').exists():
                    continue
                result = json.loads(path.read_text())['result']
                number = str(int(path.name.split('-')[0]))
                if result['status'] in ('error', 'interrupted') or signature(result) != references[number]:
                    raise RuntimeError('Fresh reference mismatch or operational error')
            time.sleep(5)
        reports = sorted((BASELINE / 'cases').glob('*-attempt*.json'))
        assert len(reports) == 5250
        statuses = {}
        checksums = {}
        for path in reports:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            assert digest == path.with_suffix('.sha256').read_text().strip()
            report = json.loads(path.read_text())
            label = report['result']['status']
            statuses[label] = statuses.get(label, 0) + 1
            checksums[path.name] = digest
        write(BASELINE / 'collection-summary.json', {'reports_saved': len(reports), 'statuses': statuses,
                                                    'sha256': checksums, 'judging_complete': False})
        assert all(s in ('complete', 'blocked') for s in statuses)
        state('complete', reports_saved=len(reports), statuses=statuses, validation='passed', judging_complete=False)
    except Exception as exc:
        for process in jobs.values():
            if process.poll() is None:
                process.terminate()
        if BASELINE.exists():
            write(BASELINE / 'validation.json', {'status': 'invalid_or_incomplete', 'error_type': type(exc).__name__})
        state('failed', error_type=type(exc).__name__)
        raise


if __name__ == '__main__':
    if len(sys.argv) == 2:
        worker(sys.argv[1])
    else:
        coordinator()
