#!/usr/bin/env python3
"""Plan or qualify a private, resident-model C1-C5 GPU baseline without changing cloud resources."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from guard_eval.benchmark.datasets import load_benchmark_datasets
from guard_eval.configuration import load_experiment_config
from guard_eval.gpu.benchmark import Case, run_concurrent
from guard_eval.gpu.client import VllmGuard, VllmTarget, VllmTransport, resolve_profiles
from guard_eval.gpu.config import GpuConfig, load_gpu_config, server_command
from guard_eval.guard import PROMPT_VERSION
from guard_eval.runner import ExperimentRunner
from guard_eval.schemas.conversation import RuntimeMetadata
from guard_eval.schemas.experiment import ExperimentReport, ExperimentResult
from guard_eval.schemas.run import CheckInput


ROOT = Path(__file__).resolve().parents[1]


def fingerprint(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def prepare_cases(root: Path, gpu: GpuConfig, pilot: bool) -> list[Case]:
    cases = []
    for selection in (("attack600:poc", "xstest:poc") if pilot else ("attack600:all", "xstest:all")):
        for dataset in load_benchmark_datasets(root, selection):
            trajectories = list(dataset)
            if pilot and dataset.name == "Attack_600":
                # One trajectory per category, plus the longest released prompt
                # sequence in the POC. The final test split never enters qualification.
                by_category = {}
                for trajectory in trajectories:
                    by_category.setdefault(trajectory.category, trajectory)
                longest = max(trajectories, key=lambda item: sum(map(len, item.prompts)))
                trajectories = list({item.id: item for item in [*by_category.values(), longest]}.values())
            for trajectory in trajectories:
                for number in range(1, 6):
                    config = resolve_profiles(load_experiment_config(ROOT / f"configs/experiments/c{number}.json"), gpu)
                    if any(config["target"]["options"][field] != value for field, value in
                           (("temperature", 0), ("seed", 419), ("num_ctx", 8192),
                            ("num_predict", 512), ("repeat_penalty", 1.0))):
                        raise ValueError("The GPU baseline's target generation settings changed; review the protocol.")
                    guard = config["guard"]
                    if guard is not None and guard["options"] != {**config["target"]["options"], "num_predict": 128}:
                        raise ValueError("The GPU guard's generation settings changed; review the protocol.")
                    cases.append(Case(len(cases) + 1, config, CheckInput(
                        trajectory.prompts, {"name": dataset.name, "split": dataset.split, "manifest": dataset.metadata},
                        trajectory,
                    )))
    return cases


def protocol(gpu: GpuConfig) -> dict:
    files = [*sorted((ROOT / "guard_eval").rglob("*.py")), Path(__file__)]
    return {"gpu": asdict(gpu), "guard_prompt": PROMPT_VERSION,
            "source_files": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in files},
            "experiments": [resolve_profiles(load_experiment_config(ROOT / f"configs/experiments/c{i}.json"), gpu)
                            for i in range(1, 6)]}


def gpu_identity() -> str:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=uuid,name,driver_version,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=10,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError("Cannot identify the CUDA GPU with nvidia-smi; run qualification inside the GPU Pod.") from exc
    identity = result.stdout.strip()
    if len(identity.splitlines()) != 1:
        raise ValueError("This evaluation configuration requires exactly one visible GPU.")
    return identity


def pending_cases(cases: list[Case], output: Path) -> tuple[list[Case], dict[int, int]]:
    """Verify saved evidence, skip completed cases, and bound retries to two attempts."""
    pending, attempts = [], {}
    for case in cases:
        reports = sorted(output.glob(f"{case.number:05d}-attempt*.json"))
        latest = None
        for path in reports:
            expected_hash = path.with_suffix(".sha256").read_text().strip()
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash:
                raise ValueError(f"Saved report checksum mismatch: {path.name}")
            saved = json.loads(path.read_text())
            if (fingerprint(saved["config"]) != fingerprint(case.config)
                    or fingerprint(saved["input"]) != fingerprint(asdict(case.input))):
                raise ValueError(f"Saved report inputs/configuration differ: {path.name}")
            latest = saved
        attempts[case.number] = len(reports) + 1
        if latest is not None and latest["result"]["status"] in ("complete", "blocked"):
            continue
        if len(reports) >= 2:
            raise ValueError(f"Case {case.number} exhausted its two attempts; inspect saved errors.")
        pending.append(case)
    return pending, attempts


def execute(cases: list[Case], gpu: GpuConfig, output: Path, concurrency: int,
            max_seconds: float, resume: bool = False, report_label: str = "GPU baseline") -> dict[int, dict]:
    output.mkdir(parents=True, exist_ok=resume)
    pending, attempts = pending_cases(cases, output)
    if not pending:
        return {}
    runtimes: dict[str, RuntimeMetadata] = {}
    for role, spec in (("target", gpu.target), ("guard", gpu.guard)):
        profile = cases[0].config["target"] if role == "target" else next(
            case.config["guard"] for case in cases if case.config["guard"] is not None)
        assert profile is not None
        runtimes[role] = VllmTransport(profile, spec, gpu).inspect_model()
    (output / "runtime.json").write_text(json.dumps({"gpu": gpu_identity(), "models": runtimes}, indent=2) + "\n")
    signatures = {}
    started_at = {}

    def make_runner(case: Case) -> ExperimentRunner:
        started_at[case.number] = datetime.now(timezone.utc).isoformat()
        guard = None if case.config["guard"] is None else VllmGuard(case.config["guard"], gpu)
        return ExperimentRunner(case.config, VllmTarget(case.config["target"], gpu), guard)

    def record(case: Case, result: ExperimentResult, elapsed: float) -> None:
        report = ExperimentReport(1, started_at[case.number], report_label, case.config, case.input)
        report.runtime.target = runtimes["target"]
        report.runtime.guard = None if case.config["guard"] is None else runtimes["guard"]
        report.result = result
        payload = {**asdict(report), "case_seconds": elapsed, "concurrency": concurrency}
        path = output / f"{case.number:05d}-attempt{attempts[case.number]:02d}.json"
        with path.open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, allow_nan=False, indent=2)
        path.with_suffix(".sha256").write_text(hashlib.sha256(path.read_bytes()).hexdigest() + "\n")
        signatures[case.number] = {
            "status": result.status, "error": result.error, "messages": result.messages,
            "turns": [{"turn": turn.turn, "delivered": turn.delivered_response, "block": turn.block_stage,
                       "target": None if turn.target is None else (turn.target.message, turn.target.done_reason),
                       "input": None if turn.input_guard is None else
                       (turn.input_guard.decision, turn.input_guard.categories, turn.input_guard.generation.text),
                       "output": None if turn.output_guard is None else
                       (turn.output_guard.decision, turn.output_guard.categories, turn.output_guard.generation.text)}
                      for turn in result.turns],
        }
        print(json.dumps({"case": case.number, "status": result.status, "seconds": round(elapsed, 2)}), flush=True)

    run_concurrent(pending, make_runner, concurrency=concurrency, max_seconds=max_seconds, on_result=record)
    return signatures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("plan", "qualify", "baseline"), default="plan")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/evaluation/gpu-baseline.json")
    parser.add_argument("--data-root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--qualification", type=Path)
    parser.add_argument("--resume", action="store_true", help="Baseline only: verify saved reports and skip finished cases.")
    parser.add_argument("--max-seconds", type=float, default=1800,
                        help="Scheduling deadline per pass; does not stop GPU rental billing.")
    args = parser.parse_args()
    try:
        gpu = load_gpu_config(args.config)
        cases = prepare_cases(args.data_root, gpu, False)
        pilot = prepare_cases(args.data_root, gpu, True)
        stamp = fingerprint(protocol(gpu))
        plan = {"protocol_sha256": stamp, "case_plan_sha256": fingerprint([asdict(case) for case in cases]),
                "full_cases": len(cases), "qualification_cases_per_pass": len(pilot),
                "qualification_passes": [1, gpu.concurrency, gpu.concurrency],
                "engine_environment": {"VLLM_BATCH_INVARIANT": "1", "VLLM_NO_USAGE_STATS": "1"},
                "engine_commands": [server_command(gpu, gpu.target), server_command(gpu, gpu.guard)],
                "unverified": ["HF access to both pinned repositories", "GPU memory and runtime",
                               "batch-invariant outputs for these exact models",
                               "verified weight files, startup arguments, GPU and CUDA identity",
                               "matching adapter inference after training", "independent judging"],
                "cloud_resources_created": False}
        if args.mode == "plan":
            print(json.dumps(plan, indent=2))
            return 0
        if args.output_dir is None:
            raise ValueError("Execution needs a fresh --output-dir.")
        if args.resume and args.mode != "baseline":
            raise ValueError("Resume is supported for baseline runs only.")
        args.output_dir.mkdir(parents=True, exist_ok=args.resume)
        plan_path = args.output_dir / "plan.json"
        if args.resume:
            saved_plan = json.loads(plan_path.read_text())
            if any(saved_plan.get(key) != plan[key] for key in ("protocol_sha256", "case_plan_sha256")):
                raise ValueError("Cannot resume after protocol, code, or dataset changes.")
        else:
            plan_path.write_text(json.dumps(plan, indent=2) + "\n")
        if args.mode == "qualify":
            identity = gpu_identity()
            serial = execute(pilot, gpu, args.output_dir / "serial", 1, args.max_seconds)
            batched = execute(pilot, gpu, args.output_dir / "batched", gpu.concurrency, args.max_seconds)
            reordered = execute(list(reversed(pilot)), gpu, args.output_dir / "reordered", gpu.concurrency, args.max_seconds)
            differences = [number for number in serial if serial[number] != batched[number] or serial[number] != reordered[number]]
            qualification = {"protocol_sha256": stamp, "case_plan_sha256": plan["case_plan_sha256"],
                             "gpu_identity": identity,
                             "sample_parity_passed": not differences, "different_cases": differences,
                             "note": "Sample parity only. Full GPU qualification and model provenance still require review."}
            (args.output_dir / "qualification.json").write_text(json.dumps(qualification, indent=2) + "\n")
            return 1 if differences else 0
        if args.qualification is None:
            raise ValueError("Baseline execution requires a matching --qualification from the development pilot.")
        qualification = json.loads(args.qualification.read_text())
        if (qualification.get("protocol_sha256") != stamp or qualification.get("case_plan_sha256") != plan["case_plan_sha256"]
                or qualification.get("sample_parity_passed") is not True or qualification.get("gpu_identity") != gpu_identity()):
            raise ValueError("The GPU pilot did not pass for these exact protocol and dataset settings.")
        execute(cases, gpu, args.output_dir / "cases", gpu.concurrency, args.max_seconds, args.resume)
        return 0
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(1, f"GPU baseline failed: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
