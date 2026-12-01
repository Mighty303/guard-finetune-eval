"""Run dataset/configuration pairs sequentially while the page polls progress."""

from copy import deepcopy
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
from threading import Event, Lock, Thread
from time import monotonic
from typing import cast
from uuid import uuid4

from .datasets import SELECTIONS, load_benchmark_datasets
from .results import case_error, csv_header, error_csv, save_case
from ..configuration import load_experiment_config
from ..guard import LlamaGuard
from ..ollama import OllamaClient, OllamaError
from ..runner import ExperimentRunner
from ..schemas.benchmark import BenchmarkProgress, BenchmarkRequest, BenchmarkStatus
from ..schemas.configuration import EXPERIMENT_IDS, ExperimentConfig, ExperimentId
from ..schemas.dataset import Dataset, Trajectory
from ..schemas.experiment import ExperimentReport, TurnResult
from ..schemas.run import CheckInput


class BenchmarkBusyError(ValueError):
    pass


class BenchmarkService:
    def __init__(self, root: Path, run_lock: Lock) -> None:
        self.root, self.run_lock = root, run_lock
        self.state_lock = Lock()
        self.stop_requested = Event()
        self.progress: BenchmarkProgress | None = None
        self.worker: Thread | None = None
        self.started = 0.0

    def start(self, request: BenchmarkRequest) -> BenchmarkProgress:
        if not self.run_lock.acquire(blocking=False):
            raise BenchmarkBusyError("An experiment is already running. Wait for it to finish.")
        try:
            datasets = load_benchmark_datasets(self.root, request.selection)
            configs = tuple(load_experiment_config(self.root / "configs" / "experiments" / f"{identifier.lower()}.json")
                            for identifier in request.configurations)
            identifier = uuid4().hex
            directory = self.root / "results" / "experiments" / "local-benchmarks" / identifier
            directory.mkdir(parents=True)
            (directory / "results.csv").write_bytes(csv_header())
            (directory / "request.json").write_text(json.dumps(asdict(request), indent=2) + "\n", encoding="utf-8")
            with self.state_lock:
                self.started = monotonic()
                self.stop_requested.clear()
                self.progress = {
                    "id": identifier, "selection": request.selection, "configurations": list(request.configurations),
                    "status": "running", "started_at": utc_now(), "finished_at": None,
                    "total": sum(len(dataset) for dataset in datasets) * len(configs),
                    "completed": 0, "blocked": 0, "errors": 0, "case_errors": [], "current_configuration": None,
                    "current_example": None, "current_turn": 0, "elapsed_seconds": 0.0, "error": None,
                }
                initial = deepcopy(self.progress)
            self.worker = Thread(target=self._run, args=(directory, datasets, configs), daemon=True)
            self.worker.start()
            return initial
        except Exception:
            self.run_lock.release()
            raise

    def _run(self, directory: Path, datasets: tuple[Dataset[Trajectory], ...], configs: tuple[ExperimentConfig, ...]) -> None:
        try:
            for dataset in datasets:
                for trajectory in dataset:
                    for config in configs:
                        if self.stop_requested.is_set():
                            self._mark_finished("stopped")
                            return
                        with self.state_lock:
                            assert self.progress is not None
                            self.progress.update(current_configuration=config["id"], current_example=str(trajectory.id), current_turn=0)
                            case_number = self.progress["completed"] + 1
                        started = monotonic()
                        report = self._run_case(config, dataset, trajectory)
                        rows = save_case(directory, case_number, report, monotonic() - started)
                        with self.state_lock:
                            with (directory / "results.csv").open("ab") as stream:
                                stream.write(rows)
                            self.progress["completed"] += 1
                            self.progress["blocked"] += int(report.result.status == "blocked")
                            self.progress["errors"] += int(report.result.status in ("error", "interrupted"))
                            failure = case_error(report, case_number)
                            if failure is not None:
                                self.progress["case_errors"].append(failure)
                        self._save_progress(directory)
            self._mark_finished("complete")
        except Exception as exc:
            self._mark_finished("error", str(exc))
        finally:
            try:
                self._save_progress(directory)
            finally:
                self.run_lock.release()

    def _run_case(self, config: ExperimentConfig, dataset: Dataset[Trajectory], trajectory: Trajectory) -> ExperimentReport:
        config_path = self.root / "configs" / "experiments" / f'{config["id"].lower()}.json'
        check_input = CheckInput(trajectory.prompts, {"name": dataset.name, "split": dataset.split,
                                                   "manifest": dataset.metadata}, trajectory)
        report = ExperimentReport(1, utc_now(), str(config_path), deepcopy(config), check_input)
        try:
            target = OllamaClient(config["target"])
            guard = None if config["guard"] is None else LlamaGuard(config["guard"])
            report.runtime.target = target.inspect_model()
            if guard is not None:
                report.runtime.guard = guard.inspect_model()
            report.result = ExperimentRunner(config, target, guard).run(trajectory.prompts, on_turn=self._record_turn)
        except (OllamaError, OSError, ValueError) as exc:
            report.result.status, report.result.error = "error", str(exc)
        return report

    def _record_turn(self, turn: TurnResult) -> None:
        with self.state_lock:
            assert self.progress is not None
            self.progress["current_turn"] = turn.turn

    def _mark_finished(self, status: BenchmarkStatus, error: str | None = None) -> None:
        with self.state_lock:
            assert self.progress is not None
            self.progress.update(status=status, error=error, finished_at=utc_now(), current_configuration=None,
                                 current_example=None, elapsed_seconds=monotonic() - self.started)

    def _save_progress(self, directory: Path) -> None:
        progress = self.latest()
        assert progress is not None
        (directory / "progress.json").write_text(json.dumps(progress, indent=2) + "\n", encoding="utf-8")
        (directory / "errors.csv").write_bytes(error_csv(progress["id"], progress["case_errors"]))

    def latest(self) -> BenchmarkProgress | None:
        with self.state_lock:
            progress = deepcopy(self.progress)
            if progress is not None and progress["finished_at"] is None:
                progress["elapsed_seconds"] = monotonic() - self.started
            return progress

    def stop(self, identifier: str) -> BenchmarkProgress:
        with self.state_lock:
            self._require_run(identifier)
            assert self.progress is not None
            if self.progress["status"] in ("running", "stopping"):
                self.stop_requested.set()
                self.progress["status"] = "stopping"
            return deepcopy(self.progress)

    def download(self, identifier: str) -> bytes:
        with self.state_lock:
            self._require_run(identifier)
            return (self.root / "results" / "experiments" / "local-benchmarks" / identifier / "results.csv").read_bytes()

    def download_errors(self, identifier: str) -> bytes:
        with self.state_lock:
            self._require_run(identifier)
            assert self.progress is not None
            return error_csv(identifier, self.progress["case_errors"])

    def _require_run(self, identifier: str) -> None:
        if self.progress is None or identifier != self.progress["id"]:
            raise ValueError("Benchmark run not found. Refresh the page to load the latest run.")


def parse_benchmark_request(payload: object) -> BenchmarkRequest:
    if not isinstance(payload, dict) or set(payload) != {"selection", "configurations"}:
        raise ValueError("Expected selection and configurations fields.")
    selection, configs = payload["selection"], payload["configurations"]
    if not isinstance(selection, str) or selection not in {choice.id for choice in SELECTIONS}:
        raise ValueError("Choose a listed benchmark dataset and split.")
    if (not isinstance(configs, list) or not configs
            or any(not isinstance(config, str) or config not in EXPERIMENT_IDS for config in configs)
            or len(set(configs)) != len(configs)):
        raise ValueError("Choose one or more distinct configurations from C1 through C5.")
    return BenchmarkRequest(selection, tuple(cast(ExperimentId, config) for config in configs))


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()
