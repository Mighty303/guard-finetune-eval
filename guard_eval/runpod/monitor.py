"""Poll independently of the page, preserving stale data during connection errors."""

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from threading import Event, Lock, Thread

from .client import RunpodClient, RunpodError
from .completion import recover_completion


class RunpodMonitor:
    def __init__(self, client: RunpodClient | None = None, *, notify: bool = False,
                 cache_path: Path | None = None, pod_id: str = "",
                 results_dir: str = "/workspace/results/gpu-pilot-20261127", completion_path: Path | None = None) -> None:
        self.client, self.notify, self.cache_path = client, notify, cache_path
        self.pod_id = client.pod_id if client else pod_id
        self.results_dir = client.results_dir if client else results_dir
        self.completion_path = completion_path or Path(__file__).resolve().parents[2] / 'frontend/public/runpod-training-completion.json'
        self.lock, self.stop, self.wakeup = Lock(), Event(), Event()
        self.revision = 0
        self.worker: Thread | None = None
        self.notified: set[str] = set()
        self.notification_failures: set[str] = set()
        self.state: dict = {"connection": "connecting" if client else "unconfigured", "updated_at": None,
                            "error": None, "pod": None, "qualification": None, "training": None, "gpu": None,
                            "balance_usd": None, "balance_error": None, "desktop_notifications": notify,
                            "notification_error": None,
                            "target": {"pod_id": self.pod_id, "results_dir": self.results_dir}}

    def start(self) -> None:
        worker = None
        with self.lock:
            if self.client is not None and self.worker is None:
                worker = Thread(target=self._run, daemon=True)
                self.worker = worker
        if worker is not None:
            worker.start()

    def connect(self, payload: object) -> dict:
        if (not isinstance(payload, dict) or set(payload) != {"pod_id", "api_key"}
                or not isinstance(payload["pod_id"], str) or not isinstance(payload["api_key"], str)):
            raise ValueError("Enter a Pod ID and Runpod API key.")
        key = payload["api_key"].strip()
        if not 8 <= len(key) <= 4096 or any(ord(char) < 33 or ord(char) > 126 for char in key):
            raise ValueError("Enter a Runpod API key without spaces or line breaks.")
        client = RunpodClient(key, payload["pod_id"].strip(), self.results_dir)
        with self.lock:
            self.client, self.pod_id = client, client.pod_id
            self.revision += 1
            self.state = {**self.state, "connection": "connecting", "error": None, "pod": None,
                          "qualification": None, "training": None, "gpu": None, "balance_usd": None, "updated_at": None,
                          "target": {"pod_id": self.pod_id, "results_dir": self.results_dir}}
        self.wakeup.set()
        self.start()
        return self.latest()

    def close(self) -> None:
        self.stop.set()
        self.wakeup.set()
        if self.worker is not None:
            self.worker.join(timeout=1)

    def latest(self) -> dict:
        with self.lock:
            return deepcopy(self.state)

    def refresh(self) -> None:
        with self.lock:
            client, revision = self.client, self.revision
        if client is None:
            return
        try:
            snapshot = client.snapshot()
            with self.lock:
                if revision != self.revision:
                    return
            snapshot.update(desktop_notifications=self.notify, notification_error=None)
            snapshot["target"] = {"pod_id": client.pod_id, "results_dir": client.results_dir}
            if snapshot.get("qualification") is None and snapshot.get("pod", {}).get("status") != "RUNNING":
                previous = self.latest().get("qualification")
                if previous is not None:
                    snapshot["qualification"] = previous
                    if previous["status"] == "running":
                        previous["status"] = "interrupted"
            job = snapshot.get("qualification")
            training = snapshot.get('training')
            if training is None and snapshot.get('pod', {}).get('status') != 'RUNNING':
                training = self.latest().get('training')
                if training is not None:
                    snapshot['training'] = training
                    if training['fine_tuning']['status'] in ('running', 'preparing'):
                        training['fine_tuning']['status'] = 'interrupted'
            snapshot = recover_completion(snapshot, self.completion_path)
            training = snapshot.get('training')
            if self.notify and training and training['fine_tuning']['status'] in ('complete', 'failed'):
                token = training['id'] + ':training'
                if token not in self.notified:
                    self.notified.add(token)
                    if not self._notify('training_complete' if training['fine_tuning']['status'] == 'complete' else 'training_failed'):
                        self.notification_failures.add(token)
                if token in self.notification_failures:
                    snapshot['notification_error'] = 'The Mac completion notification could not be delivered.'
            if self.notify and job and job["status"] in ("passed", "failed") and job["id"] not in self.notified:
                self.notified.add(job["id"])
                if not self._notify(job["status"]):
                    self.notification_failures.add(job["id"])
            if job and job["id"] in self.notification_failures:
                snapshot["notification_error"] = "The Mac completion notification could not be delivered."
            if self.cache_path is not None:
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                temporary = self.cache_path.with_suffix(".tmp")
                temporary.write_text(json.dumps(snapshot, indent=2) + "\n")
                temporary.replace(self.cache_path)
            with self.lock:
                if revision == self.revision:
                    self.state = snapshot
        except (RunpodError, OSError) as exc:
            with self.lock:
                if revision == self.revision:
                    self.state["error"] = str(exc) if isinstance(exc, RunpodError) else "Could not save the local status cache."
        except (KeyError, TypeError, ValueError):
            with self.lock:
                if revision == self.revision:
                    self.state["error"] = "The monitor received an unexpected status format; it will retry."

    def _run(self) -> None:
        while not self.stop.is_set():
            self.wakeup.clear()
            self.refresh()
            self.wakeup.wait(15)

    @staticmethod
    def _notify(status: str) -> bool:
        if sys.platform != "darwin":
            return False
        message = {'passed': 'Runpod qualification passed.', 'training_complete': 'Fine-tuning finished and the adapter was verified.',
                   'training_failed': 'Fine-tuning needs attention.'}.get(status, 'Runpod qualification needs attention.')
        try:
            result = subprocess.run(["/usr/bin/osascript", "-e",
                                     f'display notification "{message}" with title "Guard evaluation" sound name "Glass"'],
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10)
            return result.returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False
