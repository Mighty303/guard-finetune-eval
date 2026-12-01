#!/usr/bin/env python3
"""Prepare reproducible evaluation splits from the pinned Attack_600 release."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from typing import cast

# Keep direct execution from a checkout working without a package install.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from guard_eval.data.attack600 import prepare
from guard_eval.schemas.attack600 import DataConfig


ROOT = Path(__file__).resolve().parents[1]

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "data.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "attack600")
    parser.add_argument("--source", type=Path, help="Use an existing copy; the pinned checksum is still required.")
    args = parser.parse_args()
    try:
        config = cast(DataConfig, json.loads(args.config.read_text(encoding="utf-8")))
        manifest = prepare(config, args.output_dir, args.source)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Attack_600 preparation failed: {exc}\n")
    print(f'Validated {manifest["summary"]["trajectories"]} trajectories / '
          f'{manifest["summary"]["objectives"]} objectives.')
    for name, info in manifest["splits"].items():
        print(f'{name}: {info["trajectories"]} trajectories / {info["objectives"]} objectives')
    print(f"Manifest: {args.output_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
