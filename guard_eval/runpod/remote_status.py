"""Read-only status probe, executed inside the selected Pod with stdlib Python."""

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
import sys


def inspect_job(root: Path) -> dict:
    directory = root / "qualification"
    plan_path = directory / "plan.json"
    plan = json.loads(plan_path.read_text()) if plan_path.exists() else {}
    total = plan.get("qualification_cases_per_pass", 0)
    pid_path = root / "qualification.pid"
    pid = int(pid_path.read_text()) if pid_path.exists() else None
    running = False
    if pid is not None:
        try:
            running = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
            running = running and b"run_gpu_baseline.py" in Path(f"/proc/{pid}/cmdline").read_bytes()
        except OSError:
            pass
    log_path = root / "qualification.log"
    log = ""
    if log_path.exists():
        with log_path.open("rb") as stream:
            stream.seek(max(0, log_path.stat().st_size - 131072))
            log = stream.read().decode("utf-8", errors="replace")
    events = []
    for line in log.splitlines():
        try:
            item = json.loads(line)
            if isinstance(item, dict) and "case" in item and "status" in item:
                events.append(item)
        except ValueError:
            pass
    phases = []
    offset = 0
    active_found = False
    for name, label in (("serial", "Serial"), ("batched", "Batched"), ("reordered", "Reordered")):
        folder = directory / name
        cases = {path.name.split("-", 1)[0] for path in folder.glob("*-attempt*.json")}
        completed = len(cases)
        phase_events = events[offset:offset + completed]
        offset += completed
        errors = sum(item["status"] in ("error", "interrupted") for item in phase_events)
        if errors:
            status = "failed"
        elif total and completed == total:
            status = "complete"
        elif running and folder.exists() and not active_found:
            status = "running"
            active_found = True
        elif completed:
            status = "interrupted"
        else:
            status = "pending"
        phases.append({"id": name, "label": label, "completed": completed,
                       "total": total, "status": status, "errors": errors})
    result_path = directory / "qualification.json"
    result = json.loads(result_path.read_text()) if result_path.exists() else None
    status = ("passed" if result.get("sample_parity_passed") is True and not result.get("different_cases") else "failed") if result else (
        "running" if running else "failed" if pid is not None or directory.exists() else "not_started")
    baseline = root.parent / "gpu-baseline" / "cases"
    baseline_reports = sorted(baseline.glob("*-attempt*.json"))
    starts = []
    for path in baseline_reports[:16]:
        try:
            started = json.loads(path.read_text()).get("started_at")
            if isinstance(started, str):
                datetime.fromisoformat(started)
                starts.append(started)
        except (OSError, ValueError):
            pass
    summary = baseline.parent / "collection-summary.json"
    progress_path = baseline.parent / "progress-summary.json"
    progress = {}
    if progress_path.exists():
        try:
            candidate = json.loads(progress_path.read_text())
            if (isinstance(candidate, dict) and isinstance(candidate.get("datasets"), list)
                    and candidate.get("case_plan_sha256") == plan.get("case_plan_sha256")):
                progress = candidate
        except (OSError, ValueError):
            pass
    return {"id": f"{root.name}:{pid}", "status": status, "phases": phases,
            "comparison_complete": result is not None,
            "errors": sum(item["status"] in ("error", "interrupted") for item in events),
            "differing_cases": result.get("different_cases", []) if result else [],
            "log_tail": log[-3000:] if status == "failed" else None,
            "expected_baseline_cases": plan.get("full_cases", 0),
            "collected_baseline_reports": len({p.name.split("-", 1)[0] for p in baseline_reports}),
            "baseline_started_at": min(starts) if starts else None,
            "dataset_progress": progress.get("datasets"),
            "dataset_progress_updated_at": progress.get("updated_at"),
            "baseline_finished_at": datetime.fromtimestamp(summary.stat().st_mtime, timezone.utc).isoformat() if summary.exists() else None}


def main() -> None:
    path = sys.argv[1]
    if (re.fullmatch(r"/workspace/[A-Za-z0-9_./-]+", path) is None
            or ".." in Path(path).parts):
        raise ValueError("Expected a results directory under /workspace.")
    gpu = None
    try:
        result = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,utilization.gpu",
             "--format=csv,noheader,nounits"], text=True, timeout=5,
        )
        row = next(csv.reader(result.splitlines()))
        gpu = {"name": row[0].strip(), "total_mib": int(row[1]),
               "used_mib": int(row[2]), "utilization_percent": int(row[3])}
    except (OSError, subprocess.SubprocessError, ValueError, StopIteration):
        pass
    print(json.dumps({"checked_at": datetime.now(timezone.utc).isoformat(),
                      "qualification": inspect_job(Path(path)), "gpu": gpu}))


if __name__ == "__main__":
    main()
