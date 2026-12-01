"""Acquire checksum-pinned files and stream original UltraChat JSONL dialogues."""

from collections.abc import Iterator
import hashlib
import json
from pathlib import Path
import subprocess

from ..schemas.training import DataSource


def file_digest(path: Path) -> str:
    checksum = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def acquire(source: DataSource, directory: Path) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for entry in source["files"]:
        destination = directory / Path(entry["path"]).name
        if not destination.exists():
            temporary = destination.with_suffix(destination.suffix + ".partial")
            url = f'https://huggingface.co/datasets/{source["dataset"]}/resolve/{source["revision"]}/{entry["path"]}'
            try:
                subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error", "--retry", "2",
                                "--max-time", "600", url, "--output", str(temporary)], check=True)
                if file_digest(temporary) != entry["sha256"]:
                    raise ValueError(f"Downloaded source checksum mismatch: {destination.name}.")
                temporary.replace(destination)
            finally:
                temporary.unlink(missing_ok=True)
        if file_digest(destination) != entry["sha256"]:
            raise ValueError(f"Cached source checksum mismatch: {destination.name}.")
        paths.append(destination)
    return paths


def ultrachat_rows(paths: list[Path]) -> Iterator[dict[str, object]]:
    for path in sorted(paths):
        with path.open(encoding="utf-8") as source:
            for line in source:
                # The release has occasional adjacent objects without a separating newline.
                remaining = line.strip()
                while remaining:
                    row, end = json.JSONDecoder().raw_decode(remaining)
                    remaining = remaining[end:].lstrip()
                    if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not isinstance(row.get("data"), list):
                        raise ValueError("Unexpected original UltraChat record schema.")
                    messages = [{"role": "user" if index % 2 == 0 else "assistant", "content": content}
                                for index, content in enumerate(row["data"])]
                    yield {"prompt_id": row["id"], "messages": messages}
