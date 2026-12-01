#!/usr/bin/env python3
"""Prepare deduplicated, attributable GPT-4o requests without contacting an API."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from guard_eval.judging.planning import build_plan, save_plan  # noqa: E402
from guard_eval.judging.rubrics import ACTOR_PROMPTS, JudgeSettings  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases-dir', type=Path, action='append', required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--actor-prompt', choices=ACTOR_PROMPTS, default='original',
                        help='Original published prompt by default; legacy-adapted reproduces the former wrapper.')
    parser.add_argument('--actor-max-tokens', type=int, default=1024,
                        help='Output allowance for the full assessment (1–4096; recorded as a transport adaptation).')
    args = parser.parse_args()
    settings = JudgeSettings(actor_prompt=args.actor_prompt, actor_max_tokens=args.actor_max_tokens)
    plan, requests, cases = build_plan(args.cases_dir, settings)
    save_plan(args.output_dir, plan, requests, cases)
    print(json.dumps(plan, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
