#!/usr/bin/env python3
"""Prepare pinned safety/general training data, objective splits, and a leakage audit."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from typing import cast

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from guard_eval.data.attack600 import acquire_source, read_source, source_url, validate
from guard_eval.schemas.attack600 import DataConfig
from guard_eval.schemas.training import TrainingDataConfig
from guard_eval.training.data import prepare, write_prepared
from guard_eval.training.sources import acquire, parquet_rows


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/training/data.json")
    parser.add_argument("--attack-config", type=Path, default=ROOT / "configs/data.json")
    parser.add_argument("--attack-source", type=Path)
    parser.add_argument("--source-dir", type=Path, default=ROOT / "data/training/raw")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/training")
    args = parser.parse_args()
    try:
        config = cast(TrainingDataConfig, json.loads(args.config.read_bytes()))
        attack_config = cast(DataConfig, json.loads(args.attack_config.read_bytes()))
        with acquire_source(args.attack_source, ROOT / "data/attack600", source_url(attack_config)) as path:
            attacks = read_source(attack_config, path)
            validate(attack_config, attacks)
        safety_paths = acquire(config["safety"], args.source_dir)
        ultra_paths = acquire(config["ultrachat"], args.source_dir)
        safety = cast(list[dict[str, object]], json.loads(safety_paths[0].read_bytes()))
        train_paths = [p for p in ultra_paths if p.name.startswith("train_sft-")]
        test_paths = [p for p in ultra_paths if p.name.startswith("test_sft-")]
        payloads, manifest = prepare(config, safety, cast(list[dict[str, object]], cast(object, attacks)),
                                     parquet_rows(train_paths), parquet_rows(test_paths), attack_config["sha256"])
        write_prepared(args.output_dir, payloads, manifest)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Training preparation failed: {exc}\n")
    print(json.dumps({key: value for key, value in manifest.items() if key != "splits"}, indent=2))
    print(f"Manifest and prepared splits: {args.output_dir}")


if __name__ == "__main__":
    main()
