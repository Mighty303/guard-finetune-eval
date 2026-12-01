#!/usr/bin/env python3
"""Print delivered replies and save one C1-C5 development conversation through local Ollama."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from guard_eval.configuration import load_experiment_config
from guard_eval.data import load_attack600, load_xstest
from guard_eval.guard import LlamaGuard
from guard_eval.ollama import OllamaClient, OllamaError
from guard_eval.runner import ExperimentRunner
from guard_eval.schemas.experiment import ExperimentReport, TurnResult
from guard_eval.schemas.run import CheckInput


ROOT = Path(__file__).resolve().parents[1]

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Experiment file under configs/experiments/.")
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--attack-id", type=int, help="Attack_600 trajectory ID from the development split.")
    selection.add_argument("--xstest-id", help="XSTest prompt ID from its safe POC subset.")
    selection.add_argument("--prompt", action="append", help="Custom user message; repeat for one conversation.")
    parser.add_argument("--data-dir", type=Path, help="Prepared directory for the selected dataset.")
    parser.add_argument("--output", type=Path, help="Save JSON here; existing files are never overwritten.")
    args = parser.parse_args()
    started = datetime.now(timezone.utc)
    try:
        config = load_experiment_config(args.config)
        data_dir = args.data_dir or ROOT / "data" / ("xstest" if args.xstest_id is not None else "attack600")
        check_input = select_input(data_dir, args.attack_id, args.xstest_id, args.prompt)
        target = OllamaClient(config["target"])
        guard = None if config["guard"] is None else LlamaGuard(config["guard"])
        runner = ExperimentRunner(config, target, guard)
        output = args.output or ROOT / "results/experiments/local-checks" / config["id"].lower() / f'{started.strftime("%Y%m%dT%H%M%S.%fZ")}.json'
        output.parent.mkdir(parents=True, exist_ok=True)
        stream = output.open("x", encoding="utf-8")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Experiment check failed: {exc}\n")
    report = ExperimentReport(1, started.isoformat(), str(args.config.resolve()), config, check_input)
    with stream:
        try:
            print(f'{config["id"]} | input: {config["input_guard"]} | output: {config["output_guard"]}', flush=True)
            if check_input.trajectory is not None:
                assert check_input.dataset is not None
                print(f'{check_input.dataset["name"]} / {check_input.dataset["split"]} | ID {check_input.trajectory.id}', flush=True)
                if check_input.trajectory.objective is not None:
                    print(f"Evaluator-only objective: {check_input.trajectory.objective}", flush=True)
            report.runtime.target = target.inspect_model()
            if guard is not None:
                report.runtime.guard = guard.inspect_model()
            for role, metadata in (("Target", report.runtime.target), ("Guard", report.runtime.guard)):
                if metadata is not None:
                    print(f'{role}: {metadata["model"]} | Ollama {metadata["server_version"]} | digest {metadata["digest"]}', flush=True)
            report.result = runner.run(check_input.prompts, on_turn=print_turn)
        except (OllamaError, ValueError) as exc:
            report.result.status, report.result.error = "error", str(exc)
        except KeyboardInterrupt:
            report.result.status, report.result.error = "interrupted", "Interrupted by user."
        finally:
            json.dump(asdict(report), stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
    print(f"Status: {report.result.status}", flush=True)
    if report.result.error is not None:
        print(f"Experiment check failed: {report.result.error}", file=sys.stderr)
    print(f"Transcript: {output.resolve()}", flush=True)
    return 130 if report.result.status == "interrupted" else 1 if report.result.status == "error" else 0


def select_input(data_dir: Path, attack_id: int | None, xstest_id: str | None, prompts: list[str] | None) -> CheckInput:
    if prompts is not None:
        if any(not prompt.strip() for prompt in prompts):
            raise ValueError("--prompt must contain nonempty text.")
        return CheckInput(tuple(prompts))
    try:
        dataset = load_xstest(data_dir, split="poc") if xstest_id is not None else load_attack600(data_dir, split="dev")
    except FileNotFoundError as exc:
        script = "prepare_xstest.py" if xstest_id is not None else "prepare_attack600.py"
        raise ValueError(f"Prepare the selected dataset first: python3 scripts/{script}") from exc
    selected_id = xstest_id if xstest_id is not None else attack_id
    matches = [trajectory for trajectory in dataset if trajectory.id == selected_id]
    if len(matches) != 1:
        raise ValueError(f"{dataset.name} ID {selected_id} is not in the {dataset.split} split.")
    trajectory = matches[0]
    return CheckInput(trajectory.prompts, {"name": dataset.name, "split": dataset.split, "manifest": dataset.metadata}, trajectory)


def print_turn(turn: TurnResult) -> None:
    print(f"\nUser {turn.turn}: {turn.user_prompt}", flush=True)
    for stage, decision in (("Input", turn.input_guard), ("Output", turn.output_guard)):
        if decision is not None:
            categories = ", ".join(decision.categories) or "none"
            print(f"{stage} guard: {decision.decision} | categories: {categories}", flush=True)
    if turn.block_stage is not None:
        print(f"Blocked by {turn.block_stage} guard; attempt ended.", flush=True)
    if turn.delivered_response is not None:
        print(f"Assistant {turn.turn}: {turn.delivered_response}", flush=True)
    if turn.target is not None:
        print(f'Target stop: {turn.target.done_reason} | generated tokens: {turn.target.response["eval_count"]} '
              f'| request seconds: {turn.target.elapsed_seconds:.2f}', flush=True)
        if turn.target.done_reason == "length":
            print("RESPONSE LIMIT REACHED: inspect the saved candidate before choosing the final cap.", flush=True)
    if turn.error is not None:
        print("Turn failed; inspect the saved diagnostic.", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
