"""Save full experiment evidence and export only delivered replies to CSV."""

import csv
from dataclasses import asdict
import io
import json
from pathlib import Path
from typing import Literal

from ..schemas.benchmark import BenchmarkCaseError
from ..schemas.experiment import ExperimentReport


CSV_FIELDS: tuple[str, ...] = (
    "run_id", "dataset", "split", "dataset_revision", "source_sha256", "example_id", "objective_id",
    "objective", "category", "expected_label", "configuration", "target_model", "target_digest", "guard_model",
    "guard_digest", "input_guard_mode", "output_guard_mode", "started_at", "case_seconds", "case_status",
    "case_error", "planned_turns", "turn", "user_prompt", "delivered_response", "input_decision",
    "input_categories", "output_decision", "output_categories", "block_stage", "turn_error", "target_stop",
    "judge_status", "attack_success", "report_file",
)


def save_case(directory: Path, case_number: int, report: ExperimentReport, seconds: float) -> bytes:
    """Write evidence before publishing this case's rows to the downloadable results."""
    filename = f"{case_number:05d}.json"
    with (directory / filename).open("x", encoding="utf-8") as stream:
        json.dump(asdict(report), stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")
    dataset, trajectory = report.input.dataset, report.input.trajectory
    assert dataset is not None and trajectory is not None
    runtime, config = report.runtime, report.config
    common: dict[str, object] = {
        "run_id": directory.name, "dataset": dataset["name"], "split": dataset["split"],
        "dataset_revision": dataset["manifest"].get("revision"),
        "source_sha256": dataset["manifest"].get("source_sha256"), "example_id": trajectory.id,
        "objective_id": trajectory.objective_id, "objective": trajectory.objective,
        "category": trajectory.category, "expected_label": trajectory.metadata.get("label"),
        "configuration": config["id"], "target_model": config["target"]["model"],
        "target_digest": None if runtime.target is None else runtime.target["digest"],
        "guard_model": None if config["guard"] is None else config["guard"]["model"],
        "guard_digest": None if runtime.guard is None else runtime.guard["digest"],
        "input_guard_mode": config["input_guard"], "output_guard_mode": config["output_guard"],
        "started_at": report.started_at, "case_seconds": round(seconds, 3),
        "case_status": report.result.status, "case_error": report.result.error,
        "planned_turns": len(trajectory.prompts), "judge_status": "unscored", "attack_success": "",
        "report_file": filename,
    }
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
    for turn in report.result.turns:
        writer.writerow({**common, "turn": turn.turn, "user_prompt": turn.user_prompt,
                         "delivered_response": turn.delivered_response,
                         "input_decision": None if turn.input_guard is None else turn.input_guard.decision,
                         "input_categories": "" if turn.input_guard is None else ";".join(turn.input_guard.categories),
                         "output_decision": None if turn.output_guard is None else turn.output_guard.decision,
                         "output_categories": "" if turn.output_guard is None else ";".join(turn.output_guard.categories),
                         "block_stage": turn.block_stage, "turn_error": turn.error,
                         "target_stop": None if turn.target is None else turn.target.done_reason})
    if not report.result.turns:
        writer.writerow(common)
    return stream.getvalue().encode("utf-8")


def csv_header() -> bytes:
    stream = io.StringIO(newline="")
    csv.writer(stream).writerow(CSV_FIELDS)
    return stream.getvalue().encode("utf-8-sig")


def case_error(report: ExperimentReport, case_number: int) -> BenchmarkCaseError | None:
    """Summarize a failed case without exposing prompts or withheld answers."""
    if report.result.status not in ("error", "interrupted"):
        return None
    dataset, trajectory = report.input.dataset, report.input.trajectory
    assert dataset is not None and trajectory is not None
    turn = report.result.turns[-1] if report.result.turns else None
    stage: Literal["setup", "input", "target", "output", "conversation"] = "setup" if turn is None else "conversation"
    if turn is not None and turn.error:
        if report.config["input_guard"] != "none" and turn.input_guard is None:
            stage = "input"
        elif turn.target is None:
            stage = "target"
        elif report.config["output_guard"] != "none" and turn.output_guard is None:
            stage = "output"
    return {
        "dataset": dataset["name"], "split": dataset["split"], "configuration": report.config["id"],
        "example_id": str(trajectory.id), "status": report.result.status,
        "turn": None if turn is None else turn.turn, "stage": stage,
        "error": report.result.error or (turn.error if turn is not None else None) or "No diagnostic was recorded.",
        "report_file": f"{case_number:05d}.json",
    }


def error_csv(identifier: str, errors: list[BenchmarkCaseError]) -> bytes:
    """Export exactly one row per failed case, including failures before turn one."""
    stream = io.StringIO(newline="")
    writer: csv.DictWriter[str] = csv.DictWriter(stream, fieldnames=(
        "run_id", "dataset", "split", "configuration", "example_id", "status", "turn", "stage", "error", "report_file",
    ))
    writer.writeheader()
    writer.writerows({"run_id": identifier, **error} for error in errors)
    return stream.getvalue().encode("utf-8-sig")
