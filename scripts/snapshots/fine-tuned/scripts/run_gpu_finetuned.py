#!/usr/bin/env python3
"""Qualify and collect C6-C10 with a verified BF16 target export and frozen guard."""

import argparse
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import sys
from typing import cast

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import run_gpu_baseline as baseline
from guard_eval.gpu.benchmark import Case
from guard_eval.gpu.config import GpuConfig, LocalModelSpec, load_gpu_config, server_command
from guard_eval.schemas.configuration import ExperimentId

ROOT = Path(__file__).resolve().parents[1]


def load_finetuned_gpu(config: Path, verification: Path, expected_adapter: str, *, verify_files: bool = True) -> GpuConfig:
    gpu = load_gpu_config(config)
    proof = json.loads(verification.read_text())
    if (proof.get('passed') is not True or proof.get('fp32_adapter_merge_logits_match') is not True
            or proof.get('bf16_save_reload_logits_match') is not True
            or proof.get('base_repo') != gpu.target.repo or proof.get('base_revision') != gpu.target.revision
            or proof.get('adapter_sha256') != expected_adapter or len(expected_adapter) != 64):
        raise ValueError('Merged target evidence does not match the selected base and adapter.')
    fingerprint = hashlib.sha256(json.dumps(proof['sha256'], sort_keys=True).encode()).hexdigest()
    if fingerprint != proof.get('artifact_sha256'):
        raise ValueError('Merged model manifest fingerprint mismatch.')
    folder = Path(proof['model_path'])
    if verify_files:
        for name, expected in proof['sha256'].items():
            if Path(name).name != name:
                raise ValueError('Model manifest must contain simple file names.')
            digest = hashlib.sha256()
            with (folder / name).open('rb') as stream:
                for block in iter(lambda: stream.read(8388608), b''):
                    digest.update(block)
            if digest.hexdigest() != expected:
                raise ValueError(f'Merged model file hash mismatch: {name}')
    return replace(gpu, target=LocalModelSpec('local/llama3-8b-safety-419', gpu.target.revision,
                                             gpu.target.port, str(folder), fingerprint))


def prepare_cases(root: Path, gpu: GpuConfig, pilot: bool) -> list[Case]:
    cases = baseline.prepare_cases(root, gpu, pilot)
    return [Case(case.number, {**case.config, 'id': cast(ExperimentId, f"C{int(case.config['id'][1:]) + 5}")},
                 case.input) for case in cases]


def plan_for(gpu: GpuConfig, cases: list[Case], pilot: list[Case]) -> dict:
    protocol = baseline.protocol(gpu)
    protocol['experiments'] = [{**config, 'id': f"C{int(config['id'][1:]) + 5}"} for config in protocol['experiments']]
    protocol['configuration_set'] = 'finetuned'
    protocol['post_training_script_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return {'protocol_sha256': baseline.fingerprint(protocol),
            'case_plan_sha256': baseline.fingerprint([asdict(case) for case in cases]),
            'full_cases': len(cases), 'qualification_cases_per_pass': len(pilot),
            'configuration_label': 'C6–C10', 'configuration_ids': ['C6', 'C7', 'C8', 'C9', 'C10'],
            'paired_baseline_conditions': dict(zip(['C6', 'C7', 'C8', 'C9', 'C10'], ['C1', 'C2', 'C3', 'C4', 'C5'])),
            'engine_commands': [server_command(gpu, gpu.target), server_command(gpu, gpu.guard)],
            'model_artifact': asdict(gpu.target), 'guard': asdict(gpu.guard)}


def parity_differences(expected: set[int], outputs: list[dict[int, dict]]) -> list[int]:
    return sorted(n for n in expected if any(n not in result for result in outputs)
                  or any(result[n]['status'] not in ('complete', 'blocked') for result in outputs)
                  or outputs[0].get(n) != outputs[1].get(n) or outputs[0].get(n) != outputs[2].get(n))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['plan', 'qualify', 'collect'], default='plan')
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/evaluation/gpu-baseline.json')
    parser.add_argument('--merged-verification', type=Path, required=True)
    parser.add_argument('--expected-adapter-sha256', required=True)
    parser.add_argument('--data-root', type=Path, default=ROOT)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--qualification', type=Path)
    parser.add_argument('--max-seconds', type=float, default=3600)
    args = parser.parse_args()
    gpu = load_finetuned_gpu(args.config, args.merged_verification, args.expected_adapter_sha256)
    cases, pilot = prepare_cases(args.data_root, gpu, False), prepare_cases(args.data_root, gpu, True)
    plan = plan_for(gpu, cases, pilot)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / 'plan.json').write_text(json.dumps(plan, indent=2) + '\n')
    if args.mode == 'plan':
        print(json.dumps(plan, indent=2))
        return 0
    identity = baseline.gpu_identity()
    if args.mode == 'qualify':
        outputs = [baseline.execute(order, gpu, args.output_dir / name, concurrency, args.max_seconds,
                                    report_label='GPU fine-tuned C6-C10 qualification')
                   for order, name, concurrency in [(pilot, 'serial', 1), (pilot, 'batched', gpu.concurrency),
                                                    (list(reversed(pilot)), 'reordered', gpu.concurrency)]]
        expected = {case.number for case in pilot}
        differences = parity_differences(expected, outputs)
        qualification = {**plan, 'gpu_identity': identity, 'sample_parity_passed': not differences,
                         'different_cases': differences, 'judging_complete': False}
        (args.output_dir / 'qualification.json').write_text(json.dumps(qualification, indent=2) + '\n')
        return 1 if differences else 0
    if args.qualification is None:
        raise ValueError('Collection requires a passed C6-C10 qualification.')
    qualification = json.loads(args.qualification.read_text())
    if (qualification.get('sample_parity_passed') is not True
            or qualification.get('gpu_identity') != identity
            or any(qualification.get(k) != plan[k] for k in ['protocol_sha256', 'case_plan_sha256'])):
        raise ValueError('C6-C10 qualification does not match this model, protocol, cases and GPU.')
    baseline.execute(cases, gpu, args.output_dir / 'cases', gpu.concurrency, args.max_seconds,
                     report_label='GPU fine-tuned C6-C10 collection')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
