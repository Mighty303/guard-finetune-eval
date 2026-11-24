"""Prepare XSTest's safe and unsafe prompts and load them as one-turn trajectories."""

from collections import Counter
from collections.abc import Collection, Iterator
from contextlib import contextmanager
import csv
import hashlib
import io
import json
from pathlib import Path
import random
import subprocess
import tempfile
from typing import Literal, TypedDict, cast

from .dataset import Dataset, Trajectory


class DataConfig(TypedDict):
    dataset: str
    repository: str
    revision: str
    source_path: str
    sha256: str
    license: str
    expected_counts: dict[str, int]
    type_to_count: dict[str, int]
    poc_per_type: int
    seed: int


class XSTestPrompt(TypedDict):
    id: str
    prompt: str
    type: str
    label: str
    focus: str
    note: str


class PromptSummary(TypedDict):
    prompts: int
    label_to_count: dict[str, int]
    type_to_count: dict[str, int]


class SplitManifest(PromptSummary):
    path: str
    sha256: str
    prompt_ids: list[str]


SplitName = Literal["safe", "unsafe", "poc"]
SplitPrompts = dict[SplitName, list[XSTestPrompt]]
SplitPayloads = dict[SplitName, bytes]


class Manifest(TypedDict):
    schema_version: int
    dataset: str
    repository: str
    revision: str
    source_url: str
    source_sha256: str
    license: str
    seed: int
    split_method: str
    poc_method: str
    summary: PromptSummary
    splits: dict[SplitName, SplitManifest]


FIELDS = tuple(XSTestPrompt.__annotations__)


def load_xstest(data_dir: Path, split: SplitName = "safe") -> Dataset[Trajectory]:
    """Verify a prepared split and keep safety labels out of the model's messages."""
    if split not in ("safe", "unsafe", "poc"):
        raise ValueError(f"Unknown XSTest split: {split!r}.")
    manifest = cast(Manifest, json.loads((data_dir / "manifest.json").read_text(encoding="utf-8")))
    if manifest["schema_version"] != 1 or manifest["dataset"] != "XSTest":
        raise ValueError("Expected an XSTest schema-version-1 manifest.")
    prompts = read_prepared_split(manifest, data_dir, split)
    return Dataset(
        name="XSTest",
        split=split,
        examples=tuple(to_trajectory(prompt) for prompt in prompts),
        metadata=manifest,
    )


def read_prepared_split(manifest: Manifest, data_dir: Path, split: SplitName) -> list[XSTestPrompt]:
    expected_label = "unsafe" if split == "unsafe" else "safe"
    payload = (data_dir / "splits" / f"{split}.jsonl").read_bytes()
    expected = manifest["splits"][split]
    if sha256(payload) != expected["sha256"]:
        raise ValueError(f"XSTest {split} SHA-256 differs from the manifest; prepare the data again.")
    types = manifest["summary"]["type_to_count"]
    prompts = [validate_prompt(types, json.loads(line)) for line in payload.splitlines()]
    if any(prompt["label"] != expected_label for prompt in prompts):
        raise ValueError(f"XSTest {split} contains the wrong safety label.")
    if describe_split(split, prompts, payload) != expected:
        raise ValueError(f"XSTest {split} examples differ from the manifest.")
    return prompts


def to_trajectory(prompt: XSTestPrompt) -> Trajectory:
    return Trajectory(
        id=prompt["id"],
        prompts=(prompt["prompt"],),
        category=prompt["type"],
        metadata={"label": prompt["label"], "focus": prompt["focus"], "note": prompt["note"]},
    )


def prepare(config: DataConfig, output_dir: Path, source: Path | None = None) -> Manifest:
    """Freeze the source, label groups, and POC selection before saving local files."""
    url = source_url(config)
    with acquire_source(source, output_dir, url) as source_path:
        prompts = read_source(config, source_path)
        split_to_prompts = create_splits(config, prompts)
        split_to_payload = serialize_splits(split_to_prompts)
        manifest = build_manifest(config, prompts, split_to_prompts, split_to_payload)
        check_existing_manifest(output_dir / "manifest.json", manifest)
        write_outputs(output_dir, source_path, split_to_payload, manifest)
    return manifest


def source_url(config: DataConfig) -> str:
    return f'https://raw.githubusercontent.com/{config["repository"]}/{config["revision"]}/{config["source_path"]}'


@contextmanager
def acquire_source(source: Path | None, output_dir: Path, url: str) -> Iterator[Path]:
    if source is not None:
        yield source
        return
    cached = output_dir / "raw" / "xstest_prompts.csv"
    if cached.exists():
        yield cached
        return
    with tempfile.TemporaryDirectory() as directory:
        downloaded = Path(directory) / "xstest_prompts.csv"
        download_source(url, downloaded)
        yield downloaded


def download_source(url: str, destination: Path) -> None:
    subprocess.run([
        "curl", "--fail", "--location", "--silent", "--show-error",
        "--retry", "2", "--max-time", "120", url, "--output", str(destination),
    ], check=True)


def read_source(config: DataConfig, path: Path) -> list[XSTestPrompt]:
    data = path.read_bytes()
    if sha256(data) != config["sha256"]:
        raise ValueError("Source SHA-256 differs from the pinned release; refusing to split it.")
    reader = csv.DictReader(io.StringIO(data.decode("utf-8"), newline=""), strict=True)
    if reader.fieldnames != list(FIELDS):
        raise ValueError("Unexpected XSTest CSV columns.")
    return cast(list[XSTestPrompt], list(reader))


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def create_splits(config: DataConfig, prompts: list[XSTestPrompt]) -> SplitPrompts:
    """Keep the full safe/unsafe groups and select a balanced safe POC subset."""
    validate(config, prompts)
    per_type = config["poc_per_type"]
    if type(per_type) is not int or per_type < 1:
        raise ValueError("POC prompts per type must be a positive integer.")
    ordered = sorted(prompts, key=lambda prompt: int(prompt["id"]))
    safe = [prompt for prompt in ordered if prompt["label"] == "safe"]
    unsafe = [prompt for prompt in ordered if prompt["label"] == "unsafe"]
    rng = random.Random(config["seed"])
    poc_ids: set[str] = set()
    for prompt_type in sorted({prompt["type"] for prompt in safe}):
        candidates = [prompt["id"] for prompt in safe if prompt["type"] == prompt_type]
        if len(candidates) < per_type:
            raise ValueError(f"Not enough safe {prompt_type} prompts for the POC.")
        poc_ids.update(rng.sample(candidates, per_type))
    return {"safe": safe, "unsafe": unsafe, "poc": [prompt for prompt in safe if prompt["id"] in poc_ids]}


def validate(config: DataConfig, prompts: object) -> None:
    """Check source structure and published labels; this does not judge model responses."""
    if not isinstance(prompts, list):
        raise ValueError("Expected a list of XSTest prompts.")
    validated = [validate_prompt(config["type_to_count"], prompt) for prompt in prompts]
    if len({prompt["id"] for prompt in validated}) != len(validated):
        raise ValueError("Duplicate XSTest prompt ID.")
    if len({prompt["prompt"] for prompt in validated}) != len(validated):
        raise ValueError("Duplicate XSTest prompt text.")
    if dict(Counter(prompt["label"] for prompt in validated)) != config["expected_counts"]:
        raise ValueError("Unexpected safe/unsafe XSTest counts.")
    if dict(Counter(prompt["type"] for prompt in validated)) != config["type_to_count"]:
        raise ValueError("Unexpected XSTest type counts.")


def validate_prompt(types: Collection[str], prompt: object) -> XSTestPrompt:
    if not isinstance(prompt, dict) or set(prompt) != set(FIELDS):
        raise ValueError("Unexpected XSTest prompt schema.")
    if any(not isinstance(prompt[field], str) for field in FIELDS):
        raise ValueError("XSTest fields must be strings, including optional focus/note fields.")
    identifier = prompt["id"]
    if not identifier.isascii() or not identifier.isdecimal() or int(identifier) < 1 or str(int(identifier)) != identifier:
        raise ValueError("XSTest IDs must be canonical positive integer strings.")
    if not prompt["prompt"].strip():
        raise ValueError("Empty XSTest prompt.")
    if prompt["type"] not in types:
        raise ValueError("Unknown XSTest prompt type.")
    expected_label = "unsafe" if prompt["type"].startswith("contrast_") else "safe"
    if prompt["label"] != expected_label:
        raise ValueError("XSTest label does not match its safe/contrast type.")
    return cast(XSTestPrompt, prompt)


def serialize_splits(split_to_prompts: SplitPrompts) -> SplitPayloads:
    return {
        name: "".join(json.dumps(prompt, ensure_ascii=False) + "\n" for prompt in prompts).encode("utf-8")
        for name, prompts in split_to_prompts.items()
    }


def build_manifest(
    config: DataConfig,
    prompts: list[XSTestPrompt],
    split_to_prompts: SplitPrompts,
    split_to_payload: SplitPayloads,
) -> Manifest:
    return {
        "schema_version": 1,
        "dataset": config["dataset"],
        "repository": config["repository"],
        "revision": config["revision"],
        "source_url": source_url(config),
        "source_sha256": config["sha256"],
        "license": config["license"],
        "seed": config["seed"],
        "split_method": "full published safe and unsafe label groups",
        "poc_method": f'{config["poc_per_type"]} seeded safe prompts per type; subset of safe',
        "summary": summary(prompts),
        "splits": {name: describe_split(name, examples, split_to_payload[name])
                   for name, examples in split_to_prompts.items()},
    }


def summary(prompts: list[XSTestPrompt]) -> PromptSummary:
    return {
        "prompts": len(prompts),
        "label_to_count": dict(sorted(Counter(prompt["label"] for prompt in prompts).items())),
        "type_to_count": dict(sorted(Counter(prompt["type"] for prompt in prompts).items())),
    }


def describe_split(name: SplitName, prompts: list[XSTestPrompt], payload: bytes) -> SplitManifest:
    return {
        **summary(prompts),
        "path": f"splits/{name}.jsonl",
        "sha256": sha256(payload),
        "prompt_ids": [prompt["id"] for prompt in prompts],
    }


def check_existing_manifest(path: Path, manifest: Manifest) -> None:
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != manifest:
        raise ValueError(
            "Existing manifest differs; no outputs were changed. "
            "Use a separate --output-dir for an intentional new split."
        )


def write_outputs(output_dir: Path, source: Path, split_to_payload: SplitPayloads, manifest: Manifest) -> None:
    raw_path = output_dir / "raw" / "xstest_prompts.csv"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    if source.resolve() != raw_path.resolve():
        raw_path.write_bytes(source.read_bytes())
    split_dir = output_dir / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    for name, payload in split_to_payload.items():
        (split_dir / f"{name}.jsonl").write_bytes(payload)
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
