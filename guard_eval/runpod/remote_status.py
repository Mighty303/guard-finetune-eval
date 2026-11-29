"""Read-only status probe, executed inside the selected Pod with stdlib Python."""

import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from statistics import median


def read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text())
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def read_events(path: Path) -> list[dict]:
    if not path.exists():
        return []
    events = []
    with path.open('rb') as stream:
        stream.seek(max(0, path.stat().st_size - 524288))
        for line in stream:
            try:
                item = json.loads(line)
                if isinstance(item, dict):
                    events.append(item)
            except ValueError:
                pass  # A writer may still be appending the last line.
    return events


def process_alive(pid: object) -> bool:
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        return Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[0] != 'Z'
    except OSError:
        return False


def inspect_training(root: Path) -> dict | None:
    state = read_json(root / 'pipeline-state.json')
    if not state or 'selection' not in state:
        return None
    smoke = read_json(root / 'gpu-smoke/run.json')
    full = read_json(root / 'full/run.json')
    plan = read_json(root / 'training-plan.json')
    config = full.get('config', smoke.get('config', plan.get('config', {})))
    smoke_losses = read_events(root / 'gpu-smoke/loss.jsonl')
    losses_path = root / 'full/loss.jsonl'
    losses = read_events(losses_path)
    valid_losses = [row for row in losses if isinstance(row.get('iteration'), int)
                    and isinstance(row.get('loss'), (float, int)) and math.isfinite(row['loss'])]
    completed = max((row['iteration'] for row in valid_losses), default=0)
    packed = full.get('tokenization', smoke.get('tokenization', {})).get('packed_sequences', 0)
    epochs = config.get('epochs', 0)
    total = state.get('planned_micro_iterations', packed * epochs)
    checks = smoke.get('checks', {})
    finite = len(smoke_losses) >= 3 and all(isinstance(row.get('loss'), (float, int))
                                         and math.isfinite(row['loss']) for row in smoke_losses)
    conditions = [
        ('source', 'Source and dataset checksums', read_json(root / 'source-verification.json').get('passed') is True),
        ('context', 'Three updates at 8,192 tokens', smoke.get('smoke_sequence_lengths') == [8192] * 3
         and smoke.get('training_micro_iterations') == 3),
        ('loss', 'Finite training losses', finite),
        ('effect', 'Adapter changes model outputs', isinstance(checks.get('adapter_logit_max_change'), (float, int))
         and math.isfinite(checks['adapter_logit_max_change']) and checks['adapter_logit_max_change'] > 0),
        ('reload', 'Saved adapter reloads correctly', checks.get('save_reload_logits_match') is True),
    ]
    smoke_status = ('passed' if all(passed for _, _, passed in conditions) else 'failed') if smoke.get('status') == 'complete' else (
        'failed' if smoke.get('status') == 'error' else 'running' if smoke else 'pending')
    alive = process_alive(state.get('pid'))
    verified = (state.get('stage') == 'complete' and full.get('status') == 'complete'
                and full.get('checks', {}).get('save_reload_logits_match') is True
                and total > 0 and len({row['iteration'] for row in valid_losses}) == total and completed == total
                and 'adapter_model.safetensors' in read_json(root / 'adapter-manifest.json'))
    status = ('complete' if verified else 'failed' if state.get('stage') == 'failed' or full.get('status') == 'error'
              else 'interrupted' if not alive else 'running' if full.get('status') in ('running', 'complete')
              else 'preparing' if state.get('stage') == 'training' else 'not_started')
    scalars = []
    for path in (root / 'full/xtuner').glob('*/vis_data/scalars.json'):
        scalars.extend(read_events(path))
    times = [row['time'] for row in scalars if isinstance(row.get('time'), (float, int))
             and math.isfinite(row['time']) and row['time'] > 0]
    seconds_per_step = median(times[-10:]) if times else None
    finished = state.get('finished_at') if verified else None
    started = state.get('updated_at') if state.get('stage') == 'training' else None
    if verified and isinstance(full.get('elapsed_seconds'), (float, int)):
        started = datetime.fromtimestamp((root / 'full/run.json').stat().st_mtime - full['elapsed_seconds'], timezone.utc).isoformat()
    checkpoints = sorted((root / 'full/xtuner').glob('iter_*.pth'), key=lambda path: path.stat().st_mtime)
    return {
        'id': f"{root.name}:{state.get('pid')}", 'stage': state.get('stage'),
        'smoke': {'status': smoke_status, 'completed_steps': min(3, len(smoke_losses)), 'total_steps': 3,
                  'checks': [{'id': key, 'label': label, 'status': 'passed' if passed else 'failed' if smoke_status == 'failed' else 'pending'}
                             for key, label, passed in conditions],
                  'peak_reserved_gib': smoke.get('peak_reserved_bytes', 0) / 1024 ** 3 or None},
        'fine_tuning': {'status': status, 'completed_steps': min(completed, total) if total else completed,
                        'total_steps': total, 'epochs': epochs, 'steps_per_epoch': packed,
                        'gradient_accumulation': config.get('gradient_accumulation_steps'),
                        'latest_loss': valid_losses[-1]['loss'] if valid_losses else None,
                        'started_at': started, 'finished_at': finished,
                        'progress_updated_at': datetime.fromtimestamp(losses_path.stat().st_mtime, timezone.utc).isoformat() if losses_path.exists() else None,
                        'seconds_per_step': seconds_per_step,
                        'smoke_estimated_seconds': state.get('estimated_training_seconds'),
                        'latest_checkpoint': checkpoints[-1].name if checkpoints else None,
                        'adapter_verified': verified},
    }


def inspect_job(root: Path) -> dict:
    directory = root / "qualification"
    plan_path = directory / "plan.json"
    plan = json.loads(plan_path.read_text()) if plan_path.exists() else read_json(root / 'plan.json')
    post_training = plan.get('configuration_label') == 'C6–C10'
    pipeline = read_json(root / 'pipeline-state.json') if post_training else {}
    total = plan.get("qualification_cases_per_pass", 0)
    pid_path = root / "qualification.pid"
    pid = int(pid_path.read_text()) if pid_path.exists() else None
    running = False
    if pid is not None:
        try:
            running = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
            command = Path(f"/proc/{pid}/cmdline").read_bytes()
            running = running and any(name in command for name in (b'run_gpu_baseline.py', b'run_gpu_finetuned.py'))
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
    baseline = root / 'collection/cases' if post_training else root.parent / "gpu-baseline" / "cases"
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
    progress_path = root / 'progress-summary.json' if post_training else baseline.parent / "progress-summary.json"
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
            'configuration_label': 'C6–C10' if post_training else 'C1–C5',
            'pipeline_stage': pipeline.get('stage'),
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
                      "qualification": inspect_job(Path(path)), "training": inspect_training(Path(path)), "gpu": gpu}))


if __name__ == "__main__":
    main()
