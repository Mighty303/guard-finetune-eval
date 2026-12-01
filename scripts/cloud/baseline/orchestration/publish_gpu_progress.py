#!/usr/bin/env python3
"""Publish item progress from saved-case log events without changing inference."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import runpy
import time


def prepare_index(source: Path, baseline: Path) -> dict:
    module = runpy.run_path(str(source / "scripts/run_gpu_baseline.py"), run_name="progress_library")
    gpu = module["load_gpu_config"](source / "configs/evaluation/gpu-baseline.json")
    cases = module["prepare_cases"](source, gpu, False)
    saved = json.loads((baseline / "plan.json").read_text())
    stamp = module["fingerprint"]([asdict(case) for case in cases])
    if stamp != saved["case_plan_sha256"] or len(cases) != saved["full_cases"]:
        raise ValueError("Progress index does not match the running case plan.")
    rows = {}
    for case in cases:
        data = case.input.dataset
        bucket = "attack600" if data["name"] == "Attack_600" else "xstest_" + data["split"]
        if bucket not in ("attack600", "xstest_safe", "xstest_unsafe"):
            raise ValueError("Unexpected dataset in the case plan.")
        rows[str(case.number)] = {"dataset": bucket, "item": str(case.input.trajectory.id),
                                  "configuration": case.config["id"]}
    return {"case_plan_sha256": stamp, "rows": rows}


def summarize(index: dict, statuses: dict[int, str]) -> list[dict]:
    groups: dict[str, dict[str, dict[str, str]]] = {}
    for number, row in index["rows"].items():
        item = groups.setdefault(row["dataset"], {}).setdefault(row["item"], {})
        item[row["configuration"]] = statuses.get(int(number), "pending")
    result = []
    for bucket in ("attack600", "xstest_safe", "xstest_unsafe"):
        items = groups.get(bucket, {})
        complete = partial = completed_evaluations = saved_evaluations = errors = 0
        total_evaluations = 0
        for configurations in items.values():
            total_evaluations += len(configurations)
            done = sum(s in ("complete", "blocked") for s in configurations.values())
            complete += done == len(configurations)
            partial += 0 < done < len(configurations)
            completed_evaluations += done
            saved_evaluations += sum(s != "pending" for s in configurations.values())
            errors += sum(s in ("error", "interrupted") for s in configurations.values())
        result.append({"id": bucket, "completed_items": complete, "total_items": len(items),
                       "partial_items": partial, "completed_evaluations": completed_evaluations,
                       "saved_evaluations": saved_evaluations, "total_evaluations": total_evaluations,
                       "errors": errors})
    return result


def consume(stream, statuses: dict[int, str], rows: dict) -> None:
    while True:
        position = stream.tell()
        line = stream.readline()
        if not line:
            break
        if not line.endswith("\n"):
            stream.seek(position)
            break
        try:
            event = json.loads(line)
            number = event.get("case")
            status = event.get("status")
            if str(number) in rows and status in ("complete", "blocked", "error", "interrupted"):
                statuses[int(number)] = status
        except (ValueError, AttributeError):
            pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--interval", type=float, default=15)
    args = parser.parse_args()
    index = prepare_index(args.source, args.baseline)
    statuses: dict[int, str] = {}
    output = args.baseline / "progress-summary.json"
    with args.log.open(encoding="utf-8") as stream:
        while True:
            consume(stream, statuses, index["rows"])
            summary = {"case_plan_sha256": index["case_plan_sha256"],
                       "updated_at": datetime.now(timezone.utc).isoformat(),
                       "datasets": summarize(index, statuses)}
            temporary = output.with_suffix(".tmp")
            temporary.write_text(json.dumps(summary, indent=2) + "\n")
            temporary.replace(output)
            if (args.baseline / "collection-summary.json").exists():
                return
            time.sleep(args.interval)


if __name__ == "__main__":
    main()
