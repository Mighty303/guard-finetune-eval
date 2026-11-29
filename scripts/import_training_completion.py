#!/usr/bin/env python3
"""Publish a verified training completion for a monitor that missed shutdown."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from guard_eval.runpod.completion import build_completion


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--proof', type=Path, required=True)
    parser.add_argument('--preflight', type=Path, required=True)
    parser.add_argument('--pod-id', required=True)
    parser.add_argument('--results-dir', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    proof = json.loads(args.proof.read_text())
    preflight = json.loads(args.preflight.read_text())
    record = build_completion(proof, preflight['gpu-smoke/run.json'], args.pod_id, args.results_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix('.tmp')
    temporary.write_text(json.dumps(record, indent=2) + '\n')
    temporary.replace(args.output)
    print(f"Published verified completion: {record['training']['fine_tuning']['total_steps']} microsteps.")


if __name__ == '__main__':
    main()
