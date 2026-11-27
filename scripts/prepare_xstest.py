#!/usr/bin/env python3
"""Prepare pinned XSTest safe, unsafe, and safe-POC evaluation files."""

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
from typing import cast

# Keep direct execution from a checkout working without a package install.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from guard_eval.data.xstest import prepare
from guard_eval.schemas.xstest import DataConfig


ROOT = Path(__file__).resolve().parents[1]

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "xstest.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "xstest")
    parser.add_argument("--source", type=Path, help="Use an existing CSV; the pinned checksum is still required.")
    args = parser.parse_args()
    try:
        config = cast(DataConfig, json.loads(args.config.read_text(encoding="utf-8")))
        manifest = prepare(config, args.output_dir, args.source)
    except (OSError, ValueError, KeyError, csv.Error, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"XSTest preparation failed: {exc}\n")
    print(f'Validated {manifest["summary"]["prompts"]} XSTest prompts.')
    for name, info in manifest["splits"].items():
        print(f'{name}: {info["prompts"]} prompts')
    print(f"Manifest: {args.output_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
