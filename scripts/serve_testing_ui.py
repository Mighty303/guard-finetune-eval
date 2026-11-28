#!/usr/bin/env python3
"""Run the local C1-C5 testing page and API on http://127.0.0.1:8765."""

import argparse
import getpass
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from guard_eval.web.api import TestingServer
from guard_eval.runpod.client import RunpodClient
from guard_eval.runpod.monitor import RunpodMonitor


ROOT = Path(__file__).resolve().parents[1]

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--runpod-pod", help="Inspect this existing Pod; does not create or change it.")
    parser.add_argument("--runpod-results", default="/workspace/results/gpu-pilot-20261127")
    parser.add_argument("--runpod-cache", type=Path, default=ROOT / "results" / "runpod-monitor" / "latest.json")
    parser.add_argument("--prompt-runpod-key", action="store_true", help="Enter the API key privately if absent from RUNPOD_API_KEY.")
    parser.add_argument("--notify-runpod", action="store_true", help="Send a Mac notification on qualification or training completion, even with the page closed.")
    args = parser.parse_args()
    key = os.environ.get("RUNPOD_API_KEY")
    if args.runpod_pod and not key and args.prompt_runpod_key:
        key = getpass.getpass("RUNPOD_API_KEY (hidden): ").strip()
    try:
        client = RunpodClient(key, args.runpod_pod, args.runpod_results) if args.runpod_pod and key else None
    except ValueError as exc:
        parser.error(str(exc))
    monitor = RunpodMonitor(client, notify=args.notify_runpod,
                            cache_path=args.runpod_cache,
                            pod_id=args.runpod_pod or "", results_dir=args.runpod_results)
    with TestingServer(ROOT, args.port, monitor) as server:
        print(f"Testing page: http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
