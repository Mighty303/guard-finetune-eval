"""Bound concurrency across conversations, retaining the existing sequential runner."""

from collections.abc import Callable, Iterable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
import math
from threading import Event
from time import monotonic

from ..runner import ExperimentRunner
from ..schemas.configuration import ExperimentConfig
from ..schemas.experiment import ExperimentResult, TurnResult
from ..schemas.run import CheckInput


@dataclass(frozen=True)
class Case:
    number: int
    config: ExperimentConfig
    input: CheckInput


def run_concurrent(
    cases: Iterable[Case], make_runner: Callable[[Case], ExperimentRunner], *, concurrency: int,
    max_seconds: float, on_result: Callable[[Case, ExperimentResult, float], None],
) -> None:
    """Stop scheduling on a failed case or deadline; let in-flight requests unwind.

    Each worker owns a complete conversation and its history. The vLLM engines
    batch their simultaneous requests; no two turns of one conversation overlap.
    Request timeouts bound in-flight work, not the Pod's billable lifetime.
    """
    if (type(concurrency) is not int or not 1 <= concurrency <= 4
            or not math.isfinite(max_seconds) or max_seconds <= 0):
        raise ValueError("Expected 1-4 concurrent conversations and a positive deadline.")
    deadline, stop = monotonic() + max_seconds, Event()
    iterator = iter(cases)
    failed = False

    def run_case(case: Case) -> tuple[ExperimentResult, float]:
        started = monotonic()

        def check_deadline(turn: TurnResult) -> None:
            if stop.is_set() or monotonic() >= deadline:
                raise OSError("GPU evaluation stopped after a failure or runtime deadline.")

        result = make_runner(case).run(case.input.prompts, on_turn=check_deadline)
        if result.status in ("error", "interrupted"):
            stop.set()
        return result, monotonic() - started

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        pending = {}
        exhausted = False
        while pending or not exhausted:
            while not exhausted and not stop.is_set() and len(pending) < concurrency and monotonic() < deadline:
                case = next(iterator, None)
                if case is None:
                    exhausted = True
                    break
                pending[pool.submit(run_case, case)] = case
            if not pending:
                if not exhausted:
                    raise RuntimeError("GPU evaluation deadline reached; remaining cases were not scheduled.")
                break
            completed, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in completed:
                case = pending.pop(future)
                try:
                    result, elapsed = future.result()
                    on_result(case, result, elapsed)
                except BaseException:
                    stop.set()
                    raise
                failed |= result.status in ("error", "interrupted")
            if stop.is_set():
                exhausted = True
        if failed:
            raise RuntimeError("GPU evaluation stopped on an error; saved outcomes remain errors, not blocks.")
