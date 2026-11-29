"""Use Runpod REST v2 to inspect one Pod; credentials remain in this process."""

from datetime import datetime, timezone
import json
from pathlib import Path
import re
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class RunpodError(RuntimeError):
    pass


class RunpodClient:
    def __init__(self, key: str, pod_id: str, results_dir: str) -> None:
        if re.fullmatch(r"[a-zA-Z0-9_-]{5,64}", pod_id) is None:
            raise ValueError("Expected a Runpod Pod ID.")
        if (re.fullmatch(r"/workspace/[A-Za-z0-9_./-]+", results_dir) is None
                or ".." in Path(results_dir).parts):
            raise ValueError("Expected a results directory under /workspace.")
        self._key, self.pod_id, self.results_dir = key, pod_id, results_dir
        self.probe = Path(__file__).with_name("remote_status.py").read_text()

    def request(self, path: str, body: dict | None = None) -> dict:
        request = Request("https://api.runpod.io/v2" + path,
                          data=None if body is None else json.dumps(body).encode(),
                          headers={"Authorization": "Bearer " + self._key, "Content-Type": "application/json",
                                   "User-Agent": "guard-eval-runpod-monitor/1.0"})
        try:
            with urlopen(request, timeout=25) as response:
                raw = response.read(1048577)
            if len(raw) > 1048576:
                raise RunpodError("Runpod returned an oversized status response.")
            value = json.loads(raw)
            if not isinstance(value, dict):
                raise ValueError("Expected a status object.")
            return value
        except HTTPError as exc:
            operation = "running the status probe" if path.endswith("/exec") else "reading the Pod" if path.startswith("/pods/") else "reading account billing"
            forbidden = ("Pod access succeeded, but Runpod denied Terminal/exec permission (HTTP 403). "
                         "Enable Terminal access for the key's account or team role.") if path.endswith("/exec") else (
                         "Runpod denied reading this Pod (HTTP 403). Use an API key from the account or team "
                         "that owns the Pod, with Pod read access.")
            # Inspect only the response format, never return arbitrary provider
            # error bodies, headers, URLs, or credentials to the page.
            content_type = exc.headers.get("Content-Type", "") if exc.headers else ""
            if exc.code == 403 and "json" not in content_type:
                forbidden = f"Runpod rejected the request while {operation} (HTTP 403; non-JSON response). Check the key's account and access permissions."
            message = {401: "Runpod rejected the API key.", 403: forbidden,
                       409: "The Pod container is not ready.", 429: "Runpod rate limit reached; the monitor will retry."}
            raise RunpodError(message.get(exc.code, f"Runpod status request failed (HTTP {exc.code}).")) from None
        except (URLError, OSError, ValueError):
            raise RunpodError("Could not read Runpod status; the monitor will retry.") from None

    def snapshot(self) -> dict:
        pod = self.request(f"/pods/{self.pod_id}")
        status = pod.get("status")
        if not isinstance(status, str):
            raise RunpodError("Runpod returned an invalid Pod status.")
        snapshot = {"connection": "connected", "updated_at": datetime.now(timezone.utc).isoformat(),
                    "error": None, "pod": {"id": self.pod_id, "name": pod.get("name"), "status": status,
                                           "location": pod.get("dataCenterId"), "hourly_usd": pod.get("cost")},
                    "qualification": None, "training": None, "gpu": None, "balance_usd": None, "balance_error": None}
        if status == "RUNNING":
            # Only this fixed read-only program is executed. No shell, model
            # requests, job launch, stop, or user-provided command is accepted.
            chunks = [self.probe[i:i + 4000] for i in range(0, len(self.probe), 4000)]
            execution = self.request(f"/pods/{self.pod_id}/exec", {
                "command": ["python3", "-c", "import sys;code=''.join(sys.argv[2:]);sys.argv=sys.argv[:2];exec(compile(code,'runpod_status','exec'))",
                            self.results_dir, *chunks], "timeoutSeconds": 10,
            })
            if execution.get("exitCode") != 0 or execution.get("timedOut") or execution.get("truncated"):
                raise RunpodError("The read-only status probe did not finish successfully.")
            try:
                observed = json.loads(execution["stdout"])
                job = observed.get("qualification")
                if (not isinstance(job, dict) or job.get("status") not in ("running", "passed", "failed", "not_started")
                        or not isinstance(job.get("phases"), list) or not isinstance(job.get("id"), str)):
                    raise ValueError("Missing job status.")
                snapshot.update(qualification=observed["qualification"], gpu=observed.get("gpu"),
                                training=observed.get("training"), updated_at=observed["checked_at"])
            except (KeyError, TypeError, ValueError):
                raise RunpodError("The Pod returned an invalid experiment status.") from None
        try:
            snapshot["balance_usd"] = self.request("/billing/balance").get("balanceAmount")
        except RunpodError:
            snapshot["balance_error"] = "Account balance is unavailable with this connection."
        # Never forward Pod env, headers, or arbitrary provider response bodies.
        text = json.dumps(snapshot).replace(self._key, "[REDACTED]")
        text = re.sub(r"\b(?:hf_|sk-)[A-Za-z0-9_-]{12,}", "[REDACTED]", text)
        return json.loads(text)
