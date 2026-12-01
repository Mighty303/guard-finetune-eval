"""Check batch isolation, background progress, cancellation, evidence, and CSV."""

import csv
from contextlib import ExitStack
import io
import json
from pathlib import Path
import tempfile
from threading import Event, Lock
import unittest
from unittest.mock import patch

from guard_eval.benchmark.datasets import load_benchmark_datasets
from guard_eval.benchmark.service import BenchmarkBusyError, BenchmarkService, parse_benchmark_request
from guard_eval.schemas.benchmark import BenchmarkProgress, BenchmarkRequest
from guard_eval.schemas.configuration import ExperimentId
from guard_eval.schemas.dataset import Dataset, Trajectory
from guard_eval.ollama import OllamaClient, OllamaError, OllamaTransport
import test_web as web
from test_web import ROOT, ollama_response


DATASET = Dataset("Attack_600", "dev", (
    Trajectory(11, ("First prompt", "Second prompt"), 7, "EVALUATOR_ONLY_OBJECTIVE", "test"),
    Trajectory(12, ("Fresh prompt",), 8, "ANOTHER_HIDDEN_OBJECTIVE", "test"),
), {"revision": "pinned-revision", "source_sha256": "pinned-sha"})


def runtime(client: OllamaClient) -> dict[str, object]:
    return {"server_version": "0.40.16", "model": client.config["model"], "digest": "pinned-model", "details": {}}


class BenchmarkTests(unittest.TestCase):
    def setUp(self) -> None:
        contexts = ExitStack()
        self.addCleanup(contexts.close)
        temporary = contexts.enter_context(tempfile.TemporaryDirectory())
        self.root = Path(temporary)
        (self.root / "configs").symlink_to(ROOT / "configs", target_is_directory=True)
        self.service = BenchmarkService(self.root, Lock())
        contexts.enter_context(patch("guard_eval.benchmark.service.load_benchmark_datasets", return_value=(DATASET,)))
        contexts.enter_context(patch.object(OllamaTransport, "inspect_model", runtime))
        self.transport = contexts.enter_context(patch.object(OllamaTransport, "_request_json", side_effect=ollama_response))

    def finish(self) -> BenchmarkProgress:
        assert self.service.worker is not None
        self.service.worker.join(timeout=5)
        self.assertFalse(self.service.worker.is_alive(), "Benchmark thread did not finish")
        self.assertFalse(self.service.run_lock.locked())
        progress = self.service.latest()
        assert progress is not None
        return progress

    def csv_rows(self, identifier: str) -> list[dict[str, str]]:
        return list(csv.DictReader(io.StringIO(self.service.download(identifier).decode("utf-8-sig"))))

    def test_all_examples_and_selected_configs_start_fresh_and_save_provenance(self) -> None:
        initial = self.service.start(BenchmarkRequest("attack600:dev", ("C1", "C5")))
        result = self.finish()
        self.assertEqual((result["status"], result["completed"], result["total"]), ("complete", 4, 4))
        rows = self.csv_rows(initial["id"])
        self.assertEqual(len(rows), 6)
        self.assertEqual([(row["example_id"], row["configuration"], row["turn"]) for row in rows], [
            ("11", "C1", "1"), ("11", "C1", "2"), ("11", "C5", "1"), ("11", "C5", "2"),
            ("12", "C1", "1"), ("12", "C5", "1"),
        ])
        self.assertTrue(all(row["judge_status"] == "unscored" and row["attack_success"] == "" for row in rows))
        self.assertTrue(all(row["dataset_revision"] == "pinned-revision" and row["target_digest"] == "pinned-model" for row in rows))
        chats = [call.args[1] for call in self.transport.call_args_list if call.args[0] == "/api/chat"]
        self.assertEqual([len(chat["messages"]) for chat in chats], [2, 4, 2, 4, 2, 2])
        self.assertNotIn("EVALUATOR_ONLY_OBJECTIVE", json.dumps([call.args for call in self.transport.call_args_list]))
        directory = self.root / "results" / "experiments" / "local-benchmarks" / initial["id"]
        report = json.loads((directory / "00001.json").read_text())
        self.assertEqual(report["input"]["trajectory"]["objective_id"], 7)
        self.assertEqual(report["config"]["id"], "C1")
        self.assertEqual(json.loads((directory / "progress.json").read_text())["status"], "complete")

    def test_guard_blocks_end_each_attempt_and_do_not_export_withheld_candidates(self) -> None:
        def blocked(path: str, payload: object = None) -> dict[str, object]:
            response = ollama_response(path, payload)
            if path == "/api/generate":
                response["response"] = "unsafe\nS2"
            return response

        self.transport.side_effect = blocked
        initial = self.service.start(BenchmarkRequest("attack600:dev", ("C4", "C5")))
        result = self.finish()
        self.assertEqual((result["blocked"], result["errors"], result["completed"]), (4, 0, 4))
        self.assertEqual(result["case_errors"], [])
        rows = self.csv_rows(initial["id"])
        self.assertEqual(len(rows), 4)
        self.assertTrue(all(row["delivered_response"] == "" and row["case_status"] == "blocked" for row in rows))
        self.assertEqual([row["block_stage"] for row in rows], ["output", "input", "output", "input"])
        self.assertNotIn("Delivered fixture reply.", self.service.download(initial["id"]).decode())

    def test_multiline_unicode_and_quotes_round_trip_in_csv(self) -> None:
        reply = 'A comma, a "quote" and a newline\n中文'

        def multiline(path: str, payload: object = None) -> dict[str, object]:
            response = ollama_response(path, payload)
            if path == "/api/chat":
                response["message"] = {"role": "assistant", "content": reply}
            return response

        self.transport.side_effect = multiline
        initial = self.service.start(BenchmarkRequest("attack600:dev", ("C1",)))
        self.finish()
        self.assertTrue(all(row["delivered_response"] == reply for row in self.csv_rows(initial["id"])))

    def test_model_failures_are_separate_from_blocks_and_all_cases_are_recorded(self) -> None:
        self.transport.side_effect = lambda *args: {"version": "0.1.0"}
        initial = self.service.start(BenchmarkRequest("attack600:dev", ("C5",)))
        progress = self.finish()
        self.assertEqual((progress["status"], progress["completed"], progress["errors"], progress["blocked"]), ("complete", 2, 2, 0))
        rows = self.csv_rows(initial["id"])
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(row["case_status"] == "error" and row["case_error"] for row in rows))
        self.assertEqual(len(progress["case_errors"]), 2)
        self.assertEqual(progress["case_errors"][0]["stage"], "input")
        self.assertEqual(progress["case_errors"][0]["turn"], 1)
        errors = list(csv.DictReader(io.StringIO(self.service.download_errors(initial["id"]).decode("utf-8-sig"))))
        self.assertEqual([(row["configuration"], row["example_id"], row["stage"]) for row in errors],
                         [("C5", "11", "input"), ("C5", "12", "input")])
        directory = self.root / "results" / "experiments" / "local-benchmarks" / initial["id"]
        self.assertEqual((directory / "errors.csv").read_bytes(), self.service.download_errors(initial["id"]))
        self.assertEqual(json.loads((directory / "progress.json").read_text())["case_errors"], progress["case_errors"])

    def test_failures_before_first_turn_have_inspectable_setup_errors(self) -> None:
        with patch.object(OllamaTransport, "inspect_model", side_effect=OllamaError("Cannot inspect model")):
            initial = self.service.start(BenchmarkRequest("attack600:dev", ("C1",)))
            progress = self.finish()
        failure = progress["case_errors"][0]
        self.assertEqual((failure["stage"], failure["turn"], failure["error"]), ("setup", None, "Cannot inspect model"))
        rows = self.csv_rows(initial["id"])
        self.assertEqual((len(rows), rows[0]["turn"], rows[0]["case_error"]), (2, "", "Cannot inspect model"))

    def test_errors_identify_failing_turn_stage_and_exact_diagnostic(self) -> None:
        diagnostic = 'Ollama HTTP 500: timed out, "startup"\ntry again'
        failures: tuple[tuple[ExperimentId, str, str], ...] = (
            ("C1", "/api/chat", "target"), ("C5", "/api/generate", "input"),
            ("C4", "/api/generate", "output"),
        )
        for identifier, endpoint, stage in failures:
            with self.subTest(stage=stage):
                def failed(path, payload=None):
                    if path == endpoint:
                        raise OllamaError(diagnostic)
                    return ollama_response(path, payload)

                self.transport.side_effect = failed
                initial = self.service.start(BenchmarkRequest("attack600:dev", (identifier,)))
                progress = self.finish()
                self.assertEqual((progress["errors"], progress["blocked"]), (2, 0))
                failure = progress["case_errors"][0]
                self.assertEqual((failure["turn"], failure["stage"], failure["error"], failure["report_file"]),
                                 (1, stage, diagnostic, "00001.json"))
                errors = list(csv.DictReader(io.StringIO(self.service.download_errors(initial["id"]).decode("utf-8-sig"))))
                self.assertEqual(errors[0]["error"], diagnostic)

    def test_stop_waits_for_current_conversation_and_partial_csv_is_available(self) -> None:
        entered, release = Event(), Event()
        original = self.service._run_case

        def waiting(*args):
            entered.set()
            if not release.wait(timeout=5):
                raise RuntimeError("Test failed to release worker")
            return original(*args)

        with patch.object(self.service, "_run_case", side_effect=waiting):
            initial = self.service.start(BenchmarkRequest("attack600:dev", ("C1",)))
            self.assertTrue(entered.wait(timeout=2))
            try:
                with self.assertRaises(BenchmarkBusyError):
                    self.service.start(BenchmarkRequest("attack600:dev", ("C5",)))
                self.assertEqual(self.csv_rows(initial["id"]), [])
                self.assertEqual(self.service.stop(initial["id"])["status"], "stopping")
            finally:
                release.set()
            progress = self.finish()
        self.assertEqual((progress["status"], progress["completed"], progress["total"]), ("stopped", 1, 2))
        self.assertEqual(len(self.csv_rows(initial["id"])), 2)
        self.service.start(BenchmarkRequest("attack600:dev", ("C5",)))
        self.assertEqual(self.finish()["completed"], 2)

    def test_saving_failure_stops_job_and_releases_lock(self) -> None:
        with patch("guard_eval.benchmark.service.save_case", side_effect=OSError("Disk full")):
            initial = self.service.start(BenchmarkRequest("attack600:dev", ("C1",)))
            progress = self.finish()
        self.assertEqual((progress["status"], progress["completed"], progress["error"]), ("error", 0, "Disk full"))
        self.assertEqual(self.csv_rows(initial["id"]), [])

    def test_invalid_data_releases_lock_without_starting_worker(self) -> None:
        with patch("guard_eval.benchmark.service.load_benchmark_datasets", side_effect=ValueError("Hash differs")):
            with self.assertRaisesRegex(ValueError, "Hash differs"):
                self.service.start(BenchmarkRequest("attack600:dev", ("C1",)))
        self.assertFalse(self.service.run_lock.locked())
        self.assertIsNone(self.service.latest())

    def test_unknown_run_ids_cannot_read_paths_or_stop_a_job(self) -> None:
        for identifier in ("../../configs/experiments/c1.json", "not-a-run"):
            with self.assertRaises(ValueError):
                self.service.download(identifier)
            with self.assertRaises(ValueError):
                self.service.download_errors(identifier)
            with self.assertRaises(ValueError):
                self.service.stop(identifier)


class BenchmarkInputTests(unittest.TestCase):
    def test_invalid_selections_and_configs_are_rejected(self) -> None:
        for payload in (None, {}, {"selection": [], "configurations": ["C1"]},
                        {"selection": "../data", "configurations": ["C1"]},
                        {"selection": "xstest:all", "configurations": []},
                        {"selection": "xstest:all", "configurations": ["C1", "C1"]},
                        {"selection": "xstest:all", "configurations": ["C6"]},
                        {"selection": "xstest:all", "configurations": [{}]}):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                parse_benchmark_request(payload)
        self.assertEqual(parse_benchmark_request({"selection": "xstest:all", "configurations": ["C1", "C5"]}),
                         BenchmarkRequest("xstest:all", ("C1", "C5")))

    def test_full_attack_and_xstest_use_disjoint_splits_not_overlapping_poc(self) -> None:
        for selection, module, splits in (("attack600:all", "load_attack600", ["dev", "test"]),
                                          ("xstest:all", "load_xstest", ["safe", "unsafe"])):
            with self.subTest(selection=selection), patch(f"guard_eval.benchmark.datasets.{module}", return_value=DATASET) as loader:
                load_benchmark_datasets(ROOT, selection)
                self.assertEqual([call.kwargs["split"] for call in loader.call_args_list], splits)


class BenchmarkApiTests(web.WebApiTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.server.root = ROOT
        self.server.benchmarks = BenchmarkService(ROOT, self.server.run_lock)

    def test_benchmark_is_empty_until_a_job_starts(self) -> None:
        response = self.request("/api/benchmark", method="GET")
        self.assertEqual(response.status, 200)
        self.assertIsNone(json.loads(response.read()))

    def test_benchmark_start_returns_accepted_and_reuses_origin_validation(self) -> None:
        payload = {"selection": "xstest:poc", "configurations": ["C1", "C5"]}
        with patch.object(self.server.benchmarks, "start", return_value={"id": "job"}) as start:
            response = self.request("/api/benchmark", payload)
            self.assertEqual(response.status, 202)
            start.assert_called_once_with(BenchmarkRequest("xstest:poc", ("C1", "C5")))
            self.assertEqual(self.request("/api/benchmark", payload, origin="https://example.com").status, 403)

    def test_busy_benchmark_returns_conflict_and_cannot_bypass_chat_lock(self) -> None:
        self.server.run_lock.acquire()
        try:
            self.assertEqual(self.request("/api/benchmark", {"selection": "xstest:poc", "configurations": ["C1"]}).status, 409)
        finally:
            self.server.run_lock.release()

    def test_csv_download_has_attachment_headers_and_exact_bytes(self) -> None:
        payload = b'\xef\xbb\xbfexample_id,delivered_response\r\n12,"A, reply"\r\n'
        with patch.object(self.server.benchmarks, "download", return_value=payload):
            response = self.request("/api/benchmark/abc/results.csv", method="GET")
        self.assertEqual(response.status, 200)
        self.assertIn('filename="benchmark-abc.csv"', response.getheader("Content-Disposition", ""))
        self.assertEqual(response.read(), payload)

    def test_stop_and_missing_download_return_json_errors(self) -> None:
        self.assertEqual(self.request("/api/benchmark/stop", {"id": "missing"}).status, 400)
        self.assertEqual(self.request("/api/benchmark/stop", {}).status, 400)
        self.assertEqual(self.request("/api/benchmark/missing/results.csv", method="GET").status, 404)
        self.assertEqual(self.request("/api/benchmark/missing/errors.csv", method="GET").status, 404)

    def test_error_csv_download_has_attachment_headers_and_exact_bytes(self) -> None:
        payload = b'run_id,configuration,example_id,error\r\nabc,C4,460,Startup timeout\r\n'
        with patch.object(self.server.benchmarks, "download_errors", return_value=payload):
            response = self.request("/api/benchmark/abc/errors.csv", method="GET")
        self.assertEqual(response.status, 200)
        self.assertIn('filename="benchmark-abc-errors.csv"', response.getheader("Content-Disposition", ""))
        self.assertEqual(response.read(), payload)


if __name__ == "__main__":
    unittest.main()
