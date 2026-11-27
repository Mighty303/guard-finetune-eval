"""Acquire checksum-pinned files and stream UltraChat without loading every dialogue."""

from collections.abc import Iterator
from pathlib import Path
import subprocess
from typing import cast

import pyarrow.parquet as parquet

from ..schemas.training import DataSource
from .data import digest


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
                if digest(temporary.read_bytes()) != entry["sha256"]:
                    raise ValueError(f"Downloaded source checksum mismatch: {destination.name}.")
                temporary.replace(destination)
            finally:
                temporary.unlink(missing_ok=True)
        if digest(destination.read_bytes()) != entry["sha256"]:
            raise ValueError(f"Cached source checksum mismatch: {destination.name}.")
        paths.append(destination)
    return paths


def parquet_rows(paths: list[Path]) -> Iterator[dict[str, object]]:
    for path in sorted(paths):
        for batch in parquet.ParquetFile(path).iter_batches(batch_size=512, columns=["prompt_id", "messages"]):
            yield from cast(list[dict[str, object]], batch.to_pylist())
