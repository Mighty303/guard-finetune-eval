#!/usr/bin/env python3
"""Preflight data, smoke-test, or train the target with the pinned single-GPU recipe."""

import argparse
import json
from pathlib import Path
import sys
from typing import cast

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from guard_eval.schemas.training import TrainingConfig
from guard_eval.training.runtime import run


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/training/llama3-8b.json")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/training")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("preflight", "cpu-smoke", "smoke", "train"), default="preflight")
    args = parser.parse_args()
    try:
        run(cast(TrainingConfig, json.loads(args.config.read_bytes())), args.data_dir, args.output_dir, args.mode)
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        parser.exit(1, f"Training failed: {exc}\n")


if __name__ == "__main__":
    main()
