"""Resolve historical result locations without changing signed experiment records."""

from pathlib import Path
import json

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "scripts"
RESULTS = REPO / "results"
SNAPSHOTS = SCRIPTS / "snapshots"
CODE_LOCATIONS = json.loads((SCRIPTS / "result_code_paths.json").read_text())
ALIASES = {
    "judging-comparison-20261130": "reports/comparison",
    "final-presentation": "reports/presentation",
    "presentation-20261201": "reports/presentation",
    "finetuning": "experiments/training",
    "training-20261128": "experiments/training",
    "gpu-baseline": "experiments/baseline",
    "gpu-baseline-20261127": "experiments/baseline",
    "gpu-postft": "experiments/fine-tuned",
    "gpu-postft-20261129": "experiments/fine-tuned",
    "judging-gpt4o-20261130T224043Z": "experiments/judging",
    "response-length-pilot": "validation/response-length",
    "response-length-pilot-20261201T002917Z": "validation/response-length",
    "manual-review-c1-20261201": "validation/judge-review",
    "benchmarks": "archive/local-benchmarks",
    "c1": "archive/smoke-tests/c1",
    "c3": "archive/smoke-tests/c3",
    "c5": "archive/smoke-tests/c5",
    "manual-cli": "archive/smoke-tests/manual-cli",
    "c1-c10-interpretation": "archive/unscored-comparison",
    "judging-prepared-20261130": "archive/judging-preparation",
    "pre-judging-backup": "archive/pre-judging-backup",
    "pre-judging-backup-20261130T224043Z": "archive/pre-judging-backup",
    "runpod-run-20261127": "archive/gpu-launch",
}


def resolve_saved_path(value: str | Path) -> Path:
    """Map a saved local path to this results tree; retain unrelated paths."""
    path = Path(value)
    text = path.as_posix()
    if "/results/" in text:
        relative = text.partition("/results/")[2]
    elif not path.is_absolute():
        relative = text
    else:
        return path
    first, _, rest = relative.partition("/")
    if first in ALIASES:
        relative = (Path(ALIASES[first]) / rest).as_posix()
    elif (
        first not in ("reports", "experiments", "validation", "archive")
        and "results/" + relative not in CODE_LOCATIONS
    ):
        return path
    for old, new in sorted(CODE_LOCATIONS.items(), key=lambda pair: -len(pair[0])):
        source = old.removeprefix("results/")
        if relative == source or relative.startswith(source + "/"):
            return REPO / (new + relative[len(source) :])
    return RESULTS / relative
