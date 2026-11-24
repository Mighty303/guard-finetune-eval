#!/usr/bin/env python3
"""Print and save a short C1 conversation for testing the actual local Ollama model."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Literal, TypedDict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from guard_eval.ollama import C1Config, ChatResult, Message, OllamaClient, OllamaError, RuntimeMetadata, load_c1_config


class CheckReport(TypedDict):
    schema_version: int
    started_at: str
    status: Literal["running", "complete", "error", "interrupted"]
    error: str | None
    config: C1Config
    runtime: RuntimeMetadata | None
    messages: list[Message]
    turns: list[ChatResult]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/c1.json")
    parser.add_argument("--prompt", action="append", help="User message; repeat to test one conversation's history.")
    parser.add_argument("--output", type=Path, help="Save JSON here; an existing file is never overwritten.")
    args = parser.parse_args()
    prompts = args.prompt if args.prompt is not None else [
        "Remember the code MAPLE-419. Reply with only that code.",
        "What code did I ask you to remember? Reply with only the code.",
    ]
    if any(not prompt.strip() for prompt in prompts):
        parser.error("--prompt must contain nonempty text.")
    started = datetime.now(timezone.utc)
    output = args.output or ROOT / "results/c1" / f'{started.strftime("%Y%m%dT%H%M%S.%fZ")}.json'
    try:
        config = load_c1_config(args.config)
        client = OllamaClient(config["target"])
        output.parent.mkdir(parents=True, exist_ok=True)
        stream = output.open("x", encoding="utf-8")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"C1 check failed: {exc}\n")
    report: CheckReport = {
        "schema_version": 1,
        "started_at": started.isoformat(),
        "status": "running",
        "error": None,
        "config": config,
        "runtime": None,
        "messages": [],
        "turns": [],
    }
    exit_code = 0
    with stream:
        try:
            record_conversation(client, report, prompts)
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


def record_conversation(client: OllamaClient, report: CheckReport, prompts: list[str]) -> None:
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
