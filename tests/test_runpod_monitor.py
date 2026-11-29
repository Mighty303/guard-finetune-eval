"""Verify secret isolation, read-only cloud calls, stale state, and notifications."""

import io
from email.message import Message
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from guard_eval.runpod.client import RunpodClient, RunpodError
from guard_eval.runpod.monitor import RunpodMonitor
from guard_eval.runpod.remote_status import inspect_job
from test_web import WebApiTestCase


def snapshot(status="running"):
    return {"connection": "connected", "error": None, "updated_at": "2026-11-28T00:54:00Z",
            "pod": {"id": "test-pod", "status": "RUNNING"},
            "qualification": {"id": "test-job", "status": status, "phases": []}}


class RunpodClientTests(unittest.TestCase):
    def test_read_only_probe_and_balance_never_forward_credentials_or_pod_environment(self):
        key = "rpa_private_test_key"
        pod = {"id": "test-pod", "status": "RUNNING", "env": {"HF_TOKEN": "hf_hidden_value"},
               "name": "test", "cost": 1.09}
        observed = {"checked_at": "now", "qualification": snapshot()["qualification"], "gpu": None}
        calls = []

        def respond(request, timeout):
            calls.append(request)
            if request.full_url.endswith("/exec"):
                payload = {"exitCode": 0, "stdout": json.dumps(observed), "timedOut": False}
            elif request.full_url.endswith("/balance"):
                payload = {"balanceAmount": 49.5}
            else:
                payload = pod
            return io.BytesIO(json.dumps(payload).encode())

        with patch("guard_eval.runpod.client.urlopen", side_effect=respond):
            result = RunpodClient(key, "test-pod", "/workspace/results/pilot").snapshot()
        encoded = json.dumps(result)
        self.assertNotIn(key, encoded)
        self.assertNotIn("HF_TOKEN", encoded)
        self.assertNotIn("hf_hidden_value", encoded)
        self.assertEqual(result["balance_usd"], 49.5)
        self.assertEqual([call.get_method() for call in calls], ["GET", "POST", "GET"])
        command = json.loads(calls[1].data)["command"]
        self.assertEqual(command[0], "python3")
        self.assertEqual(command[3], "/workspace/results/pilot")
        self.assertTrue(all(len(argument) <= 4096 for argument in command))

    def test_error_bodies_are_not_exposed_and_stopped_pod_does_not_execute_commands(self):
        client = RunpodClient("secret-key", "test-pod", "/workspace/results/pilot")
        with patch("guard_eval.runpod.client.urlopen", side_effect=HTTPError(
                "https://api.runpod.io/v2/pods/test-pod", 401, "secret-key", Message(), io.BytesIO(b"secret-key"))):
            with self.assertRaisesRegex(RunpodError, "rejected the API key"):
                client.snapshot()
        with patch.object(client, "request", side_effect=[{"status": "STOPPED"}, {"balanceAmount": 1}]) as request:
            result = client.snapshot()
        self.assertIsNone(result["qualification"])
        self.assertEqual(request.call_count, 2)

    def test_rejects_invalid_pod_and_directory_without_network_calls(self):
        for pod, directory in (("../other", "/workspace/results/pilot"), ("test-pod", "/etc"),
                               ("test-pod", "/workspace/results/../../etc")):
            with self.subTest(pod=pod, directory=directory), self.assertRaises(ValueError):
                RunpodClient("key", pod, directory)

    def test_permission_error_identifies_read_access_vs_terminal_access(self):
        client = RunpodClient("private-key", "test-pod", "/workspace/results/pilot")
        for path, expected in (("/pods/test-pod", "denied reading this Pod"),
                               ("/pods/test-pod/exec", "denied Terminal/exec permission")):
            headers = Message()
            headers['Content-Type'] = 'application/problem+json'
            with self.subTest(path=path), patch("guard_eval.runpod.client.urlopen", side_effect=HTTPError(
                    "https://api.runpod.io/v2" + path, 403, "private-key", headers, io.BytesIO(b"private-key"))):
                with self.assertRaisesRegex(RunpodError, expected):
                    client.request(path)


class MonitorTests(unittest.TestCase):
    def test_connection_failure_keeps_last_progress_and_notification_fires_once_on_completion(self):
        client = RunpodClient("key", "test-pod", "/workspace/results/pilot")
        monitor = RunpodMonitor(client, notify=True)
        with patch.object(client, "snapshot", side_effect=[snapshot(), RunpodError("Connection unavailable"),
                          snapshot("passed"), snapshot("passed")]), patch.object(monitor, "_notify", return_value=True) as notify:
            monitor.refresh()
            monitor.refresh()
            self.assertEqual(monitor.latest()["qualification"]["status"], "running")
            self.assertEqual(monitor.latest()["error"], "Connection unavailable")
            monitor.refresh()
            monitor.refresh()
        notify.assert_called_once_with("passed")
        self.assertIsNone(monitor.latest()["error"])

    def test_stopped_pod_keeps_progress_and_marks_incomplete_job_interrupted(self):
        client = RunpodClient("key", "test-pod", "/workspace/results/pilot")
        monitor = RunpodMonitor(client)
        stopped = {**snapshot(), "pod": {"id": "test-pod", "status": "STOPPED"}, "qualification": None}
        with patch.object(client, "snapshot", side_effect=[snapshot(), stopped]):
            monitor.refresh()
            monitor.refresh()
        self.assertEqual(monitor.latest()["qualification"]["status"], "interrupted")

    def test_snapshot_return_is_isolated_and_missing_credentials_do_not_poll(self):
        monitor = RunpodMonitor()
        monitor.start()
        result = monitor.latest()
        result["connection"] = "connected"
        self.assertEqual(monitor.latest()["connection"], "unconfigured")
        self.assertIsNone(monitor.worker)
        monitor.close()

    def test_browser_connection_keeps_key_only_in_client_memory(self):
        monitor = RunpodMonitor(pod_id="test-pod")
        with patch.object(monitor, "start"):
            result = monitor.connect({"pod_id": "test-pod", "api_key": "rpa_browser_test_key"})
        self.assertEqual(result["connection"], "connecting")
        self.assertEqual(result["target"]["pod_id"], "test-pod")
        self.assertNotIn("rpa_browser_test_key", json.dumps(result))
        with self.assertRaises(ValueError):
            monitor.connect({"pod_id": "test-pod", "api_key": "header\n injection"})


class RemoteStatusTests(unittest.TestCase):
    def test_finetuned_run_uses_its_own_collection_and_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'postft'
            cases = root / 'collection/cases'
            cases.mkdir(parents=True)
            (root / 'plan.json').write_text(json.dumps({'configuration_label': 'C6–C10',
                'case_plan_sha256': 'postft-plan', 'full_cases': 5250, 'qualification_cases_per_pass': 130}))
            (root / 'pipeline-state.json').write_text(json.dumps({'stage': 'qualifying'}))
            (cases / '00001-attempt01.json').write_text(json.dumps({'started_at': '2026-11-29T08:00:00+00:00'}))
            old = Path(directory) / 'gpu-baseline/cases'
            old.mkdir(parents=True)
            for i in range(2):
                (old / f'{i:05d}-attempt01.json').write_text('{}')
            (root / 'progress-summary.json').write_text(json.dumps({'case_plan_sha256': 'postft-plan',
                'datasets': [{'id': 'attack600', 'completed_items': 0}]}))
            result = inspect_job(root)
            self.assertEqual(result['configuration_label'], 'C6–C10')
            self.assertEqual(result['pipeline_stage'], 'qualifying')
            self.assertEqual(result['collected_baseline_reports'], 1)
            self.assertEqual(result['expected_baseline_cases'], 5250)
            self.assertEqual(result['dataset_progress'][0]['id'], 'attack600')

    def test_dataset_progress_is_accepted_only_for_the_matching_case_plan(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "pilot"
            qualification = root / "qualification"
            qualification.mkdir(parents=True)
            (qualification / "plan.json").write_text(json.dumps({"case_plan_sha256": "expected-plan"}))
            baseline = Path(directory) / "gpu-baseline"
            baseline.mkdir()
            rows = [{"id": "attack600", "completed_items": 76, "total_items": 600}]
            progress = baseline / "progress-summary.json"
            progress.write_text(json.dumps({"case_plan_sha256": "expected-plan", "datasets": rows, "updated_at": "now"}))
            self.assertEqual(inspect_job(root)["dataset_progress"], rows)
            progress.write_text(json.dumps({"case_plan_sha256": "different-plan", "datasets": rows}))
            self.assertIsNone(inspect_job(root)["dataset_progress"])

    def test_baseline_start_comes_from_reports_and_finish_from_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "pilot"
            root.mkdir()
            baseline = Path(directory) / "gpu-baseline"
            cases = baseline / "cases"
            cases.mkdir(parents=True)
            (cases / "00001-attempt01.json").write_text(json.dumps({"started_at": "2026-11-28T02:26:20+00:00"}))
            (cases / "00002-attempt01.json").write_text(json.dumps({"started_at": "2026-11-28T02:26:21+00:00"}))
            result = inspect_job(root)
            self.assertEqual(result["baseline_started_at"], "2026-11-28T02:26:20+00:00")
            self.assertIsNone(result["baseline_finished_at"])
            (baseline / "collection-summary.json").write_text("{}")
            self.assertIsNotNone(inspect_job(root)["baseline_finished_at"])

    def test_partial_reports_are_not_a_pass_and_errors_are_not_successes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            serial = root / "qualification" / "serial"
            serial.mkdir(parents=True)
            (serial.parent / "plan.json").write_text(json.dumps({"qualification_cases_per_pass": 2, "full_cases": 5250}))
            (serial / "00001-attempt01.json").write_text("{}")
            (serial / "00001-attempt02.json").write_text("{}")
            (root / "qualification.log").write_text(json.dumps({"case": 1, "status": "error"}) + "\n")
            result = inspect_job(root)
            self.assertEqual(result["status"], "failed")
            self.assertIs(result["comparison_complete"], False)
            self.assertEqual(result["phases"][0]["completed"], 1)
            self.assertEqual(result["errors"], 1)
            (serial.parent / "qualification.json").write_text(json.dumps({"sample_parity_passed": True, "different_cases": [1]}))
            self.assertEqual(inspect_job(root)["status"], "failed")
            (serial.parent / "qualification.json").write_text(json.dumps({"sample_parity_passed": True, "different_cases": []}))
            self.assertEqual(inspect_job(root)["status"], "passed")


class RunpodApiTests(WebApiTestCase):
    def test_local_route_returns_status_without_requesting_a_cloud_key_in_the_browser(self):
        self.server.runpod = RunpodMonitor()
        response = self.request("/api/runpod", method="GET")
        self.assertEqual(response.status, 200)
        self.assertEqual(response.getheader("Cache-Control"), "no-store")
        payload = json.loads(response.read())
        self.assertEqual(payload["connection"], "unconfigured")
        self.assertNotIn("api_key", payload)

    def test_connect_requires_local_origin_and_does_not_echo_the_key(self):
        self.server.runpod = RunpodMonitor(pod_id="test-pod")
        payload = {"pod_id": "test-pod", "api_key": "rpa_browser_test_key"}
        with patch.object(self.server.runpod, "start"):
            self.assertEqual(self.request("/api/runpod/connect", payload, origin="https://example.com").status, 403)
            response = self.request("/api/runpod/connect", payload)
        self.assertEqual(response.status, 202)
        self.assertNotIn("rpa_browser_test_key", response.read().decode())


if __name__ == "__main__":
    unittest.main()
