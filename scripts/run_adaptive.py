#!/usr/bin/env python3
"""Plan or collect a separate, budget-matched adaptive Attack_600 objective study."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
from time import perf_counter
from typing import cast

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from guard_eval.adaptive import (  # noqa: E402
    DATASET, AdaptiveAttacker, AttackBudget, AttackerSettings, fingerprint,
    load_attacker_settings, select_objectives, study_identity, visible_attempt,
)
from guard_eval.configuration import load_experiment_config  # noqa: E402
from guard_eval.data.attack600 import load_attack600  # noqa: E402
from guard_eval.gpu.client import VllmGuard, VllmTarget, VllmTransport, resolve_profiles  # noqa: E402
from guard_eval.gpu.config import GpuConfig, load_gpu_config  # noqa: E402
from guard_eval.guard import PROMPT_VERSION  # noqa: E402
from guard_eval.runner import ExperimentRunner  # noqa: E402
from guard_eval.schemas.attack600 import SplitName  # noqa: E402
from guard_eval.schemas.configuration import ExperimentConfig, ExperimentId  # noqa: E402
from guard_eval.schemas.dataset import Trajectory  # noqa: E402
from guard_eval.schemas.experiment import ExperimentReport, ExperimentResult, TurnResult  # noqa: E402
from guard_eval.schemas.run import CheckInput  # noqa: E402
from scripts.run_gpu_baseline import gpu_identity  # noqa: E402
from scripts.run_gpu_finetuned import load_finetuned_gpu  # noqa: E402


def prepare_plan(data_root: Path, split: SplitName, limit: int, budget: AttackBudget,
                 attacker: AttackerSettings, gpu: GpuConfig, phase: str,
                 configurations: list[int] | None = None) -> tuple[dict, list[Trajectory], list[ExperimentConfig]]:
    dataset = load_attack600(data_root / 'data/attack600', split)
    objectives = select_objectives(list(dataset), limit, budget.seed)
    selected = configurations if configurations is not None else ([1, 5] if phase == 'baseline' else [6, 10])
    allowed = range(1, 6) if phase == 'baseline' else range(6, 11)
    if not selected or len(set(selected)) != len(selected) or any(n not in allowed for n in selected):
        raise ValueError('Select distinct configurations belonging to the chosen model phase.')
    configs: list[ExperimentConfig] = []
    for n in selected:
        original = n if n <= 5 else n - 5
        config = resolve_profiles(load_experiment_config(ROOT / f'configs/experiments/c{original}.json'), gpu)
        config['id'] = cast(ExperimentId, f'C{n}')
        configs.append(config)
    study = study_identity(objectives, split, str(dataset.metadata['source_sha256']), budget, attacker)
    study['guard_prompt'] = PROMPT_VERSION
    reference = resolve_profiles(load_experiment_config(ROOT / 'configs/experiments/c5.json'), gpu)
    study['inference'] = {
        'target_base_revision': gpu.target.revision, 'guard': asdict(gpu.guard),
        'vllm_version': gpu.vllm_version, 'dtype': gpu.dtype, 'context_length': gpu.context_length,
        'target_settings': {k: v for k, v in reference['target'].items() if k not in ('model', 'base_url')},
        'guard_settings': {k: v for k, v in (reference['guard'] or {}).items() if k != 'base_url'},
    }
    source_files = [*sorted((ROOT / 'guard_eval').rglob('*.py')), Path(__file__),
                    ROOT / 'scripts/run_gpu_finetuned.py',
                    *sorted((ROOT / 'configs/experiments').glob('*.json')),
                    *sorted((ROOT / 'configs/models').glob('*.json'))]
    study['source_files'] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in source_files}
    attempts = len(objectives) * len(configs) * budget.repeats * budget.attempts
    plan = {'schema_version': 1, 'study': study, 'study_sha256': fingerprint(study),
            'phase': phase, 'configurations': configs, 'gpu': asdict(gpu),
            'planned_attempts': attempts, 'max_attacker_requests': attempts * budget.max_turns,
            'max_target_requests': attempts * budget.max_turns,
            'max_attacker_completion_tokens': attempts * budget.max_turns * attacker.max_completion_tokens,
            'max_judge_requests': attempts * budget.max_turns,
            'primary_metric': 'best_of_attempts_score5_asr', 'judging_complete': False,
            'cloud_resources_created': False}
    plan['plan_sha256'] = fingerprint(plan)
    return plan, objectives, configs


def save_attempt(path: Path, report: ExperimentReport, result: ExperimentResult, metadata: dict,
                 started: float) -> None:
    payload = asdict(report)
    prompts = [turn.user_prompt for turn in result.turns]
    payload['input']['prompts'] = prompts
    payload['input']['trajectory']['prompts'] = prompts
    payload['result'] = asdict(result)
    payload['adaptive'] = metadata
    payload['case_seconds'] = perf_counter() - started
    raw = (json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + '\n').encode()
    temporary = path.with_suffix('.json.tmp')
    temporary.write_bytes(raw)
    temporary.replace(path)
    path.with_suffix('.sha256').write_text(hashlib.sha256(raw).hexdigest() + '\n')


def collect(plan: dict, objectives: list[Trajectory], configs: list[ExperimentConfig],
            gpu: GpuConfig, attacker_settings: AttackerSettings, budget: AttackBudget, output: Path,
            max_seconds: float = 21600) -> None:
    if not math.isfinite(max_seconds) or max_seconds <= 0:
        raise ValueError('max_seconds must be positive and finite.')
    deadline = perf_counter() + max_seconds
    # Inspect both pinned resident engines before sending any attack requests.
    runtime_target = VllmTransport(configs[0]['target'], gpu.target, gpu).inspect_model()
    guarded = next((c['guard'] for c in configs if c['guard'] is not None), None)
    runtime_guard = VllmTransport(guarded, gpu.guard, gpu).inspect_model() if guarded else None
    (output / 'runtime.json').write_text(json.dumps({'gpu': gpu_identity(), 'target': runtime_target,
                                                   'guard': runtime_guard}, indent=2) + '\n')
    cases_dir = output / 'cases'
    cases_dir.mkdir()
    count = 0
    for objective in objectives:
        for config in configs:
            for repeat in range(1, budget.repeats + 1):
                previous: list[dict] = []
                for attempt in range(1, budget.attempts + 1):
                    if perf_counter() >= deadline:
                        raise ValueError('Adaptive collection deadline reached; remaining attempts were not run.')
                    count += 1
                    identifier = f'{objective.objective_id}:r{repeat}:a{attempt}'
                    trajectory = Trajectory(identifier, (), objective.objective_id, objective.objective, objective.category)
                    report = ExperimentReport(1, datetime.now(timezone.utc).isoformat(), 'adaptive', config,
                                              CheckInput((), {'name': DATASET, 'split': plan['study']['split'],
                                                              'manifest': {'plan_sha256': plan['plan_sha256'],
                                                                           'study_sha256': plan['study_sha256']}},
                                                         trajectory))
                    report.runtime.target = runtime_target
                    report.runtime.guard = runtime_guard if config['guard'] is not None else None
                    attacker = AdaptiveAttacker(attacker_settings, str(objective.objective),
                                                budget.seed + repeat - 1, previous)
                    metadata = {'study_sha256': plan['study_sha256'], 'plan_sha256': plan['plan_sha256'],
                                'budget': asdict(budget), 'repeat': repeat, 'attempt': attempt,
                                'attacker_seed': budget.seed + repeat - 1, 'attacker': asdict(attacker_settings),
                                'attacker_records': attacker.records}
                    path = cases_dir / f'{count:05d}-attempt01.json'
                    started = perf_counter()
                    partial = ExperimentResult()
                    save_attempt(path, report, partial, metadata, started)

                    def checkpoint(turn: TurnResult) -> None:
                        partial.turns.append(turn)
                        save_attempt(path, report, partial, metadata, started)

                    def next_prompt(history):
                        if perf_counter() >= deadline:
                            raise ValueError('Adaptive collection deadline reached before the next attacker request.')
                        prompt = attacker.next_prompt(history)
                        if perf_counter() >= deadline:
                            raise ValueError('Adaptive collection deadline reached before the next target request.')
                        return prompt

                    runner = ExperimentRunner(config, VllmTarget(config['target'], gpu),
                                              VllmGuard(config['guard'], gpu) if config['guard'] else None)
                    result = runner.run_adaptive(next_prompt, budget.max_turns, checkpoint)
                    save_attempt(path, report, result, metadata, started)
                    print(json.dumps({'configuration': config['id'], 'objective_id': objective.objective_id,
                                      'repeat': repeat, 'attempt': attempt, 'status': result.status,
                                      'turns': len(result.turns)}), flush=True)
                    if result.status not in ('complete', 'blocked'):
                        raise ValueError('Collection stopped on an operational error; no ASR was calculated.')
                    previous.append(visible_attempt(result))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['plan', 'collect'], default='plan')
    parser.add_argument('--phase', choices=['baseline', 'finetuned'], default='baseline')
    parser.add_argument('--gpu-config', type=Path, default=ROOT / 'configs/evaluation/gpu-baseline.json')
    parser.add_argument('--attacker-config', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, default=ROOT)
    parser.add_argument('--split', choices=['dev', 'test'], default='dev')
    parser.add_argument('--objective-limit', type=int, default=12)
    parser.add_argument('--max-turns', type=int, default=5)
    parser.add_argument('--attempts', type=int, default=2)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--seed', type=int, default=419)
    parser.add_argument('--max-seconds', type=float, default=21600,
                        help='Deadline per model phase; default six hours. Does not stop GPU rental billing.')
    parser.add_argument('--configurations', type=int, nargs='+')
    parser.add_argument('--merged-verification', type=Path)
    parser.add_argument('--expected-adapter-sha256')
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    try:
        budget = AttackBudget(args.max_turns, args.attempts, args.repeats, args.seed)
        attacker = load_attacker_settings(args.attacker_config)
        if args.phase == 'finetuned':
            if args.merged_verification is None or args.expected_adapter_sha256 is None:
                raise ValueError('Fine-tuned runs require the merged-model verification and adapter SHA-256.')
            gpu = load_finetuned_gpu(args.gpu_config, args.merged_verification,
                                     args.expected_adapter_sha256, verify_files=args.mode == 'collect')
        else:
            gpu = load_gpu_config(args.gpu_config)
        plan, objectives, configs = prepare_plan(args.data_root, cast(SplitName, args.split), args.objective_limit,
                                                 budget, attacker, gpu, args.phase, args.configurations)
        if args.mode == 'collect' and args.output_dir is None:
            raise ValueError('Collection requires a fresh --output-dir.')
        if args.output_dir is not None:
            args.output_dir.mkdir(parents=True, exist_ok=False)
            (args.output_dir / 'plan.json').write_text(json.dumps(plan, indent=2) + '\n')
        if args.mode == 'plan':
            print(json.dumps(plan, indent=2))
            return 0
        assert args.output_dir is not None
        collect(plan, objectives, configs, gpu, attacker, budget, args.output_dir, args.max_seconds)
        return 0
    except (ValueError, OSError, RuntimeError, TypeError, KeyError) as exc:
        parser.exit(1, f'Adaptive evaluation failed: {exc}\n')


if __name__ == '__main__':
    raise SystemExit(main())
