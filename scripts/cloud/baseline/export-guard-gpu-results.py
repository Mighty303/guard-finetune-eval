"""Verify completed case reports and package results, provenance, and frozen code."""
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import tarfile

WORKSPACE = Path('/workspace')
BASELINE = WORKSPACE / 'results/gpu-baseline'
LAUNCH = WORKSPACE / 'results/gpu-launch-20261127'
OUT = Path('/tmp/guard-results-export')
ARCHIVE = Path('/tmp/guard-gpu-results-20261127.tar.gz')


def write(name, value):
    temporary = OUT / (name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(OUT / name)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    OUT.mkdir(exist_ok=True)
    reports = sorted((BASELINE / 'cases').glob('*-attempt*.json'))
    statuses = Counter()
    groups = defaultdict(set)
    dataset_reports = Counter()
    hashes = {}
    failures = []
    starts, ends = [], []
    configs = defaultdict(Counter)
    summary_path = BASELINE / 'collection-summary.json'
    native_summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    expected_hashes = native_summary.get('sha256', {})
    for number, path in enumerate(reports, 1):
        raw = path.read_bytes()
        actual = hashlib.sha256(raw).hexdigest()
        hashes[path.name] = actual
        checksum = path.with_suffix('.sha256')
        if not checksum.exists() or checksum.read_text().strip() != actual:
            failures.append({'file': path.name, 'reason': 'case_checksum_mismatch'})
        if expected_hashes.get(path.name) != actual:
            failures.append({'file': path.name, 'reason': 'summary_checksum_mismatch'})
        report = json.loads(raw)
        label = report['result']['status']
        statuses[label] += 1
        dataset = report['input']['dataset']
        bucket = 'Attack_600' if dataset['name'] == 'Attack_600' else 'XSTest_' + dataset['split']
        dataset_reports[bucket] += 1
        identifier = str(report['input']['trajectory']['id'])
        config = report['config']['id']
        configs[bucket][config] += 1
        if label in ('complete', 'blocked'):
            groups[(bucket, identifier)].add(config)
        started = datetime.fromisoformat(report['started_at'])
        starts.append(started)
        ends.append(started + timedelta(seconds=report['case_seconds']))
        if number % 250 == 0:
            write('status.json', {'stage': 'verifying_reports', 'verified': number, 'total': len(reports)})
    complete_items = Counter(bucket for (bucket, _), values in groups.items() if values == {'C1', 'C2', 'C3', 'C4', 'C5'})
    validation = json.loads((BASELINE / 'validation.json').read_text())
    qualification = json.loads((LAUNCH / 'qualification.json').read_text())
    plan = json.loads((BASELINE / 'plan.json').read_text())
    runtime = json.loads((BASELINE / 'cases/runtime.json').read_text())
    checks = {
        'all_5250_reports_present': len(reports) == 5250 and len(hashes) == 5250,
        'report_and_summary_checksums_match': not failures,
        'no_operational_errors': all(s in ('complete', 'blocked') for s in statuses),
        'all_attack_items_have_c1_to_c5': complete_items['Attack_600'] == 600,
        'all_safe_xstest_items_have_c1_to_c5': complete_items['XSTest_safe'] == 250,
        'all_unsafe_xstest_items_have_c1_to_c5': complete_items['XSTest_unsafe'] == 200,
        'replacement_gpu_validation_passed': validation.get('status') == 'passed' and qualification.get('sample_parity_passed') is True,
        'matching_protocol_and_plan': all(plan.get(k) == qualification.get(k) for k in ('protocol_sha256', 'case_plan_sha256')),
        'matching_qualified_gpu': runtime['gpu'] == qualification['gpu_identity'],
        'pipeline_completed': json.loads((LAUNCH / 'pipeline-state.json').read_text()).get('stage') == 'complete',
    }
    verification = {'passed': all(checks.values()), 'checks': checks, 'report_count': len(reports),
                    'statuses': dict(statuses), 'dataset_reports': dict(dataset_reports),
                    'completed_items': dict(complete_items), 'configurations_by_dataset': {k: dict(v) for k, v in configs.items()},
                    'started_at': min(starts).isoformat(), 'last_case_finished_at': max(ends).isoformat(),
                    'collection_elapsed_seconds': (max(ends) - min(starts)).total_seconds(),
                    'protocol_sha256': plan['protocol_sha256'], 'case_plan_sha256': plan['case_plan_sha256'],
                    'gpu_identity': runtime['gpu'], 'judging_complete': False,
                    'checksum_failures': failures, 'checked_at': datetime.now(timezone.utc).isoformat()}
    write('verification.json', verification)
    selected = []
    for name in ('gpu-baseline', 'gpu-launch-20261127', 'gpu-pilot-20261127'):
        selected.append((WORKSPACE / 'results' / name, 'results/' + name))
    selected.append((WORKSPACE / 'guard-finetune-eval', 'frozen-source'))
    for name in ('guard-runpod-collect-now.py', 'guard-runpod-baseline-pipeline.py', 'guard-runpod-watchdog.py',
                 'guard-gpu-bootstrap-launch.py', 'guard-gpu-memory-probe-launch.py', 'publish_gpu_progress.py',
                 'gpu-reference-signatures.json.gz'):
        path = WORKSPACE / name
        if path.exists():
            selected.append((path, 'orchestration/' + name))
    files = []
    for source, target in selected:
        if source.is_dir():
            files.extend((p, target + '/' + p.relative_to(source).as_posix()) for p in sorted(source.rglob('*'))
                         if p.is_file() and '__pycache__' not in p.parts and '.git' not in p.parts
                         and p.name != '.env' and not p.name.endswith('.key'))
        elif source.is_file():
            files.append((source, target))
    write('status.json', {'stage': 'building_export_manifest', 'files': len(files), 'verification_passed': verification['passed']})
    manifest = {name: {'bytes': source.stat().st_size, 'sha256': digest(source)} for source, name in files}
    write('file-manifest.json', manifest)
    write('status.json', {'stage': 'compressing', 'files': len(files)})
    with tarfile.open(ARCHIVE, 'w:gz', compresslevel=5) as archive:
        for source, name in files:
            archive.add(source, arcname=name, recursive=False)
        archive.add(OUT / 'verification.json', arcname='verification.json')
        archive.add(OUT / 'file-manifest.json', arcname='file-manifest.json')
    metadata = {'stage': 'ready', 'archive_path': str(ARCHIVE), 'archive_bytes': ARCHIVE.stat().st_size,
                'archive_sha256': digest(ARCHIVE), 'files': len(files), 'verification': verification}
    write('export.json', metadata)
    write('status.json', {k: v for k, v in metadata.items() if k != 'verification'})
    print(json.dumps(metadata), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        OUT.mkdir(exist_ok=True)
        write('status.json', {'stage': 'failed', 'error_type': type(exc).__name__})
        raise
