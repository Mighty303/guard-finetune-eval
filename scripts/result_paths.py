"""Resolve historical result locations without changing signed experiment records."""

from pathlib import Path
import json

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "scripts"
RESULTS = REPO / "results"
SNAPSHOTS = SCRIPTS / "snapshots"
JUDGING = RESULTS / "experiments/judging"
LEGACY_JUDGING = JUDGING / "legacy-adapted-20261130"
ORIGINAL_JUDGING = JUDGING / "original-prompt-20261201"
JUDGING_CSV = RESULTS / "csv/judging"
LEGACY_JUDGING_CSV = JUDGING_CSV / LEGACY_JUDGING.name
ORIGINAL_JUDGING_CSV = JUDGING_CSV / ORIGINAL_JUDGING.name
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

ORIGINAL_PREPARATION = "validation/original-judge-prompt-20261201T053523Z"
CSV_RELOCATIONS = {
    "csv/judging.csv": "legacy-adapted-20261130/judging.csv",
    "csv/attack_summary.csv": "legacy-adapted-20261130/attack_summary.csv",
    "csv/judging_original_prompt.csv": "original-prompt-20261201/judging.csv",
    "csv/attack_summary_original_prompt.csv": "original-prompt-20261201/attack_summary.csv",
    "csv/verification_original_prompt.json": "original-prompt-20261201/verification.json",
    "csv/verification.json": "legacy-adapted-20261130/previous-export-verification.json",
}


def relocated_result(relative: str) -> Path:
    """Resolve old run roots and flattened execution outputs without rewriting journals."""
    if relative in CSV_RELOCATIONS:
        return JUDGING_CSV / CSV_RELOCATIONS[relative]
    if relative == ORIGINAL_PREPARATION or relative.startswith(ORIGINAL_PREPARATION + "/"):
        rest = relative[len(ORIGINAL_PREPARATION):].lstrip("/")
        rest = rest.removeprefix("full-live/")
        if rest == "full-live":
            rest = ""
        if rest.endswith((".tar.gz", ".tar.gz.sha256")):
            return ORIGINAL_JUDGING / "archives" / rest
        for frozen in ("run_waves.py", "verify_and_compare.py", "finalize_backup.py", "source-snapshot"):
            if rest == frozen or rest.startswith(frozen + "/"):
                return SNAPSHOTS / "original-judging" / rest
        return ORIGINAL_JUDGING / rest
    prefix = "experiments/judging/"
    if relative == prefix.rstrip("/"):
        return LEGACY_JUDGING
    if relative.startswith(prefix):
        rest = relative[len(prefix):]
        if rest.partition("/")[0] not in (LEGACY_JUDGING.name, ORIGINAL_JUDGING.name):
            return LEGACY_JUDGING / rest
    return RESULTS / relative


def resolve_saved_path(value: str | Path) -> Path:
    """Map a saved local path to this results tree; retain unrelated paths."""
    path = Path(value)
    text = path.as_posix()
    if "/results/" in text:
        relative = text.partition("/results/")[2]
    elif text.startswith("results/"):
        relative = text.removeprefix("results/")
    elif not path.is_absolute():
        relative = text
    else:
        return path
    first, _, rest = relative.partition("/")
    if first in ALIASES:
        relative = (Path(ALIASES[first]) / rest).as_posix()
    elif (
        first not in ("reports", "experiments", "validation", "archive", "csv")
        and "results/" + relative not in CODE_LOCATIONS
    ):
        return path
    for old, new in sorted(CODE_LOCATIONS.items(), key=lambda pair: -len(pair[0])):
        source = old.removeprefix("results/")
        if relative == source or relative.startswith(source + "/"):
            return REPO / (new + relative[len(source) :])
    return relocated_result(relative)
