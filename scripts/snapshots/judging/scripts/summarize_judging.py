#!/usr/bin/env python3
"""Join standard/batch response envelopes to a prepared plan and export scored metrics."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from guard_eval.judging.results import decode_results, summarize  # noqa: E402
from guard_eval.judging.planning import plan_fingerprint  # noqa: E402


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan-dir', type=Path, required=True)
    parser.add_argument('--judgments', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    requests, cases = read_rows(args.plan_dir / 'requests.jsonl'), read_rows(args.plan_dir / 'cases.jsonl')
    plan = json.loads((args.plan_dir / 'plan.json').read_text())
    if plan['plan_sha256'] != plan_fingerprint(requests, cases):
        raise ValueError('The saved judging plan or requests changed.')
    labels, errors = decode_results(requests, read_rows(args.judgments))
    summary, scored = summarize(cases, labels)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for name, value in [('summary.json', summary), ('judgment-errors.json', errors), ('scored-cases.json', scored)]:
        (args.output_dir / name).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'unique_judgments': len(labels), 'judgment_errors_or_missing': len(errors),
                      'all_reports_judged': all(s['judging_complete'] for s in summary)}))
    return 1 if errors else 0


if __name__ == '__main__':
    raise SystemExit(main())
