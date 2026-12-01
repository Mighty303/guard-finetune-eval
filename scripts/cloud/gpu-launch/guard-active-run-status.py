"""Summarize this run without returning prompts, responses, or credentials."""
from datetime import datetime, timezone
import collections
import gzip
import json
from pathlib import Path

ROOT = Path('/workspace/results/gpu-launch-20261127')
reference = json.loads(gzip.decompress(Path('/workspace/gpu-reference-signatures.json.gz').read_bytes()))['serial_signatures']
reports = list((ROOT / 'reference-check').glob('*-attempt*.json'))
differences = []
statuses = collections.Counter()
for path in reports:
    report = json.loads(path.read_text())
    result = report['result']
    statuses[result['status']] += 1
    signature = {'status': result['status'], 'error': result['error'], 'messages': result['messages'],
                 'turns': [{'turn': turn['turn'], 'delivered': turn['delivered_response'], 'block': turn['block_stage'],
                            'target': None if turn['target'] is None else [turn['target']['message'], turn['target']['done_reason']],
                            'input': None if turn['input_guard'] is None else [turn['input_guard']['decision'], turn['input_guard']['categories'], turn['input_guard']['generation']['text']],
                            'output': None if turn['output_guard'] is None else [turn['output_guard']['decision'], turn['output_guard']['categories'], turn['output_guard']['generation']['text']]}
                           for turn in result['turns']]}
    number = str(int(path.name.split('-')[0]))
    if signature != reference[number]:
        differences.append(int(number))
baseline = list(Path('/workspace/results/gpu-baseline/cases').glob('*-attempt*.json'))
state = json.loads((ROOT / 'pipeline-state.json').read_text())
print(json.dumps({'checked_at': datetime.now(timezone.utc).isoformat(), 'pipeline': state,
                  'reference_reports': len(reports), 'reference_statuses': dict(statuses),
                  'reference_differing_cases': differences, 'baseline_reports': len(baseline),
                  'baseline_first_statuses': [json.loads(path.read_text())['result']['status'] for path in baseline[:8]]}))
