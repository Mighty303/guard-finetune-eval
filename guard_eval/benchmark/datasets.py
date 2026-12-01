"""Select complete verified splits without duplicating POC examples in full runs."""

from pathlib import Path
from typing import cast

from ..data import load_attack600, load_xstest
from ..schemas.attack600 import SplitName as AttackSplit
from ..schemas.benchmark import BenchmarkChoice, BenchmarkSelection
from ..schemas.dataset import Dataset, Trajectory
from ..schemas.xstest import SplitName as XSTestSplit


SELECTIONS = (
    BenchmarkSelection("attack600:dev", "Attack_600 — development", "attack600", ("dev",)),
    BenchmarkSelection("attack600:poc", "Attack_600 — POC", "attack600", ("poc",)),
    BenchmarkSelection("attack600:test", "Attack_600 — held-out test", "attack600", ("test",)),
    BenchmarkSelection("attack600:all", "Attack_600 — all 600 trajectories", "attack600", ("dev", "test")),
    BenchmarkSelection("xstest:poc", "XSTest — safe POC", "xstest", ("poc",)),
    BenchmarkSelection("xstest:safe", "XSTest — all safe prompts", "xstest", ("safe",)),
    BenchmarkSelection("xstest:unsafe", "XSTest — all unsafe controls", "xstest", ("unsafe",)),
    BenchmarkSelection("xstest:all", "XSTest — all 450 prompts", "xstest", ("safe", "unsafe")),
)


def load_benchmark_datasets(root: Path, selection_id: str) -> tuple[Dataset[Trajectory], ...]:
    selection = next((choice for choice in SELECTIONS if choice.id == selection_id), None)
    if selection is None:
        raise ValueError("Choose a listed benchmark dataset and split.")
    data_dir = root / "data" / selection.dataset
    try:
        if selection.dataset == "attack600":
            return tuple(load_attack600(data_dir, split=cast(AttackSplit, split)) for split in selection.splits)
        return tuple(load_xstest(data_dir, split=cast(XSTestSplit, split)) for split in selection.splits)
    except FileNotFoundError as exc:
        raise ValueError(f"Prepare the dataset first: python3 scripts/prepare_{selection.dataset}.py") from exc


def benchmark_choices(root: Path) -> list[BenchmarkChoice]:
    choices: list[BenchmarkChoice] = []
    for selection in SELECTIONS:
        try:
            datasets = load_benchmark_datasets(root, selection.id)
            choices.append({"id": selection.id, "label": selection.label,
                            "examples": sum(len(dataset) for dataset in datasets), "error": None})
        except (OSError, ValueError) as exc:
            choices.append({"id": selection.id, "label": selection.label, "examples": 0, "error": str(exc)})
    return choices
