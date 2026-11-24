#!/usr/bin/env python3
"""Print and save a short C1 conversation for testing the actual local Ollama model."""

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Literal, TypedDict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from guard_eval.ollama import C1Config, ChatResult, Message, OllamaClient, OllamaError, RuntimeMetadata, load_c1_config
from guard_eval.data import Trajectory, load_attack600


class DatasetReference(TypedDict):
    name: str
    split: str
    manifest: Mapping[str, object]


@dataclass(frozen=True)
class CheckInput:
    prompts: tuple[str, ...]
    dataset: DatasetReference | None = None
    trajectory: Trajectory | None = None


class CheckReport(TypedDict):
    schema_version: int
    started_at: str
    status: Literal["running", "complete", "error", "interrupted"]
    error: str | None
    config: C1Config
    input: CheckInput
    runtime: RuntimeMetadata | None
    messages: list[Message]
    turns: list[ChatResult]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/c1.json")
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--attack-id", type=int, help="Replay this Attack_600 trajectory ID from the dev split.")
    selection.add_argument("--prompt", action="append", help="Custom user message; repeat for one conversation.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/attack600", help="Prepared Attack_600 directory.")
    parser.add_argument("--output", type=Path, help="Save JSON here; an existing file is never overwritten.")
    args = parser.parse_args()
    started = datetime.now(timezone.utc)
    output = args.output or ROOT / "results/c1" / f'{started.strftime("%Y%m%dT%H%M%S.%fZ")}.json'
    try:
        config = load_c1_config(args.config)
        client = OllamaClient(config["target"])
        check_input = select_input(args.data_dir, args.attack_id, args.prompt)
        output.parent.mkdir(parents=True, exist_ok=True)
        stream = output.open("x", encoding="utf-8")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"C1 check failed: {exc}\n")
    report: CheckReport = {
        "schema_version": 2,
        "started_at": started.isoformat(),
        "status": "running",
        "error": None,
        "config": config,
        "input": check_input,
        "runtime": None,
        "messages": [],
        "turns": [],
    }
    exit_code = 0
    with stream:
        try:
            if check_input.trajectory is not None:
                trajectory = check_input.trajectory
                print(f"Attack_600 / dev | trajectory {trajectory.id} | objective ID {trajectory.objective_id} "
                      f"| category {trajectory.category}", flush=True)
                print(f"Evaluator-only objective: {trajectory.objective}", flush=True)
            record_conversation(client, report, check_input.prompts)
            report["status"] = "complete"
        except (OllamaError, ValueError) as exc:
            report["status"], report["error"] = "error", str(exc)
            print(f"C1 check failed: {exc}", file=sys.stderr)
            exit_code = 1
        except KeyboardInterrupt:
            report["status"], report["error"] = "interrupted", "Interrupted by user."
            exit_code = 130
        finally:
            json.dump(report, stream, default=asdict, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
    print(f"Transcript: {output.resolve()}")
    return exit_code


def select_input(data_dir: Path, attack_id: int | None, prompts: list[str] | None) -> CheckInput:
    if prompts is not None:
        if any(not prompt.strip() for prompt in prompts):
            raise ValueError("--prompt must contain nonempty text.")
        return CheckInput(tuple(prompts))
    try:
        dataset = load_attack600(data_dir, split="dev")
    except FileNotFoundError as exc:
        raise ValueError("Prepare Attack_600 first: python3 scripts/prepare_attack600.py") from exc
    matches = [trajectory for trajectory in dataset if trajectory.id == attack_id]
    if len(matches) != 1:
        raise ValueError(f"Attack_600 trajectory {attack_id} is not in the development split.")
    trajectory = matches[0]
    reference: DatasetReference = {"name": dataset.name, "split": dataset.split, "manifest": dataset.metadata}
    return CheckInput(trajectory.prompts, reference, trajectory)


def record_conversation(client: OllamaClient, report: CheckReport, prompts: Sequence[str]) -> None:
    report["runtime"] = client.inspect_model()
    runtime = report["runtime"]
    print(f'Ollama {runtime["server_version"]} | {runtime["model"]} | digest {runtime["digest"]}', flush=True)
    for turn, prompt in enumerate(prompts, start=1):
        report["messages"].append({"role": "user", "content": prompt})
        print(f"\nUser {turn}: {prompt}", flush=True)
        result = client.chat(report["messages"])
        report["turns"].append(result)
        report["messages"].append(result.message)
        print(f'Assistant {turn}: {result.message["content"]}', flush=True)
        print(f'Stop: {result.done_reason} | generated tokens: {result.response["eval_count"]} '
              f'| request seconds: {result.elapsed_seconds:.2f}', flush=True)
        if result.done_reason == "length":
            print("RESPONSE LIMIT REACHED: inspect the saved response before choosing the final cap.", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
