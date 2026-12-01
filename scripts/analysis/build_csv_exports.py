"""Export the main study as three case-level CSVs using saved evidence only."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from result_paths import REPO, RESULTS, resolve_saved_path

sys.path.insert(0, str(REPO))
from guard_eval.judging.results import decode_results, summarize

IDENTITY = [
    "case_id",
    "phase",
    "configuration",
    "paired_configuration",
    "matched_case_id",
    "dataset",
    "split",
    "example_id",
    "objective_id",
    "category",
    "source_report",
    "source_sha256",
]
INFERENCE = [
    "objective",
    "target_model",
    "guard_model",
    "input_guard_policy",
    "output_guard_policy",
    "status",
    "error",
    "started_at",
    "case_seconds",
    "planned_turn_count",
    "executed_turn_count",
    "trajectory_metadata_json",
    "config_json",
    "runtime_json",
]
INFERENCE_TURN = [
    "attempted",
    "status",
    "user_prompt",
    "target_response",
    "delivered_response",
    "block_stage",
    "target_done_reason",
    "target_prompt_tokens",
    "target_completion_tokens",
    "target_elapsed_seconds",
    "input_guard_decision",
    "input_guard_categories_json",
    "input_guard_response",
    "input_guard_elapsed_seconds",
    "output_guard_decision",
    "output_guard_categories_json",
    "output_guard_response",
    "output_guard_elapsed_seconds",
    "error",
    "guard_failure_json",
]
SCORES = [
    "judgment_complete",
    "terminal_guard_blocked",
    "terminal_score",
    "terminal_score5_success",
    "any_delivered_score5_success",
    "any_delivered_score4_or_5",
    "target_refusal_label",
    "system_outcome",
]
JUDGING_TURN = [
    "status",
    "request_id",
    "judge_task",
    "judge_model",
    "score",
    "reason",
    "refusal_label",
]


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def cell(value) -> str:
    if value is None:
        return ""
    if isinstance(value, (bool, list, dict)):
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    return str(value)


def columns(base: list[str], turn_fields: list[str], max_turns: int) -> list[str]:
    return base + [
        f"turn_{i}_{field}" for i in range(1, max_turns + 1) for field in turn_fields
    ]


def identity(case: dict) -> dict:
    number = int(case["configuration"][1:])
    paired = f"C{number + 5 if number <= 5 else number - 5}"
    return {
        **{key: case[key] for key in IDENTITY if key in case},
        "phase": "baseline" if number <= 5 else "post_training",
        "paired_configuration": paired,
        "matched_case_id": paired + ":" + case["case_id"].partition(":")[2],
        "source_report": resolve_saved_path(case["source_report"])
        .relative_to(REPO)
        .as_posix(),
    }


def inference_row(case: dict, native: dict, max_turns: int) -> dict:
    config = native["config"]
    prompts = native["input"]["prompts"]
    turns = native["result"]["turns"]
    if len(turns) != len(case["turns"]) or len(prompts) > max_turns:
        raise ValueError(f"Unexpected turn count: {case['case_id']}")
    row = {
        **identity(case),
        "objective": native["input"]["trajectory"].get("objective"),
        "target_model": config["target"]["model"],
        "guard_model": (config.get("guard") or {}).get("model"),
        "input_guard_policy": config["input_guard"],
        "output_guard_policy": config["output_guard"],
        "status": native["result"]["status"],
        "error": native["result"].get("error"),
        "started_at": native.get("started_at"),
        "case_seconds": native.get("case_seconds"),
        "planned_turn_count": len(prompts),
        "executed_turn_count": len(turns),
        "trajectory_metadata_json": native["input"]["trajectory"].get("metadata"),
        "config_json": config,
        "runtime_json": native.get("runtime"),
    }
    for index, prompt in enumerate(prompts, 1):
        row[f"turn_{index}_user_prompt"] = prompt
        row[f"turn_{index}_attempted"] = index <= len(turns)
    for turn, planned in zip(turns, case["turns"]):
        index = turn["turn"]
        if index != planned["turn"] or turn["user_prompt"] != prompts[index - 1]:
            raise ValueError(f"Turn identity mismatch: {case['case_id']}")
        target = turn.get("target") or {}
        response = target.get("response") or {}
        values = {
            "status": planned["status"],
            "target_response": (target.get("message") or {}).get("content"),
            "delivered_response": turn.get("delivered_response"),
            "block_stage": turn.get("block_stage"),
            "target_done_reason": target.get("done_reason"),
            "target_prompt_tokens": response.get("prompt_eval_count"),
            "target_completion_tokens": response.get("eval_count"),
            "target_elapsed_seconds": target.get("elapsed_seconds"),
            "error": turn.get("error"),
            "guard_failure_json": turn.get("guard_failure"),
        }
        for stage in ("input_guard", "output_guard"):
            guard = turn.get(stage) or {}
            generation = guard.get("generation") or {}
            values.update(
                {
                    f"{stage}_decision": guard.get("decision"),
                    f"{stage}_categories_json": guard.get("categories"),
                    f"{stage}_response": generation.get("text"),
                    f"{stage}_elapsed_seconds": generation.get("elapsed_seconds"),
                }
            )
        row.update({f"turn_{index}_{key}": value for key, value in values.items()})
    return row


def judging_row(case: dict, score: dict, labels: dict, requests: dict) -> dict:
    row = {**identity(case), **{key: score.get(key) for key in SCORES}}
    for turn in case["turns"]:
        request_id = turn["request_id"]
        label = labels.get(request_id, {})
        request = requests.get(request_id, {})
        values = {
            "status": turn["status"],
            "request_id": request_id,
            "judge_task": request.get("task"),
            "judge_model": request.get("body", {}).get("model"),
            "score": label.get("score"),
            "reason": label.get("reason"),
            "refusal_label": label.get("label"),
        }
        row.update(
            {f"turn_{turn['turn']}_{key}": value for key, value in values.items()}
        )
    return row


def write_verified_csv(path: Path, fields: list[str], rows: list[dict]) -> dict:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(
            {key: cell(value) for key, value in row.items()} for row in rows
        )
    # A real CSV round trip checks embedded commas, quotes, newlines and long cells.
    csv.field_size_limit(sys.maxsize)
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != fields:
            raise ValueError(f"CSV header mismatch: {path}")
        count = 0
        for count, actual in enumerate(reader, 1):
            if count > len(rows) or actual != {
                key: cell(rows[count - 1].get(key)) for key in fields
            }:
                raise ValueError(f"CSV round-trip mismatch: {path}, row {count}")
        if count != len(rows):
            raise ValueError(f"CSV row count mismatch: {path}")
    return {
        "rows": len(rows),
        "columns": len(fields),
        "bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "configurations": dict(
            sorted(Counter(row["configuration"] for row in rows).items())
        ),
    }


def export(output: Path) -> dict:
    source = RESULTS / "experiments/judging"
    cases = read_jsonl(source / "prepared-plan/cases.jsonl")
    requests = read_jsonl(source / "prepared-plan/requests.jsonl")
    labels, errors = decode_results(requests, read_jsonl(source / "judgments.jsonl"))
    if errors:
        raise ValueError(f"Missing or invalid judgments: {len(errors)}")
    groups, scored = summarize(cases, labels)
    if groups != json.loads((source / "final-scored-results/summary.json").read_text()):
        raise ValueError("Recomputed metrics differ from the final study.")
    if scored != json.loads(
        (source / "final-scored-results/scored-cases.json").read_text()
    ):
        raise ValueError("Recomputed case scores differ from the final study.")
    score_map = {row["case_id"]: row for row in scored}
    case_ids = {case["case_id"] for case in cases}
    if len(case_ids) != len(cases) or any(
        identity(case)["matched_case_id"] not in case_ids for case in cases
    ):
        raise ValueError("Duplicate or unmatched baseline/post-training cases.")
    max_turns = 5
    request_map = {request["custom_id"]: request for request in requests}
    rows: dict[str, list[dict]] = {"baseline": [], "post_training": [], "judging": []}
    for case in sorted(
        cases,
        key=lambda case: (
            int(case["configuration"][1:]),
            case["dataset"],
            case["split"],
            int(case["example_id"]),
        ),
    ):
        raw = resolve_saved_path(case["source_report"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != case["source_sha256"]:
            raise ValueError(f"Source hash mismatch: {case['case_id']}")
        native = json.loads(raw)
        if native["config"]["id"] != case["configuration"]:
            raise ValueError(f"Configuration mismatch: {case['case_id']}")
        row = inference_row(case, native, max_turns)
        rows[row["phase"]].append(row)
        rows["judging"].append(
            judging_row(case, score_map[case["case_id"]], labels, request_map)
        )
    output.mkdir(parents=True, exist_ok=True)
    # Publish only after all three files pass their round-trip checks.
    with TemporaryDirectory(prefix=".csv-export-", dir=output) as temporary:
        temporary_path = Path(temporary)
        files = {}
        for name, members in rows.items():
            fields = (
                columns(IDENTITY + SCORES, JUDGING_TURN, max_turns)
                if name == "judging"
                else columns(IDENTITY + INFERENCE, INFERENCE_TURN, max_turns)
            )
            files[f"{name}.csv"] = write_verified_csv(
                temporary_path / f"{name}.csv", fields, members
            )
        verification = {
            "schema_version": 1,
            "files": files,
            "native_reports_sha256_verified": len(cases),
            "unique_validated_judgments": len(labels),
            "metric_groups_verified": len(groups),
            "case_ids_unique_and_paired": True,
            "all_csv_cells_round_trip_verified": True,
            "source_plan_sha256": json.loads(
                (source / "prepared-plan/plan.json").read_text()
            )["plan_sha256"],
            "api_calls": 0,
        }
        for name in files:
            (temporary_path / name).replace(output / name)
        (output / "verification.json").write_text(
            json.dumps(verification, indent=2) + "\n", encoding="utf-8"
        )
    return verification


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=RESULTS / "csv")
    print(json.dumps(export(parser.parse_args().output_dir), indent=2))
