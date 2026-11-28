"""Serve the built testing page and its local API routes."""

from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from socket import socket
from threading import Lock
from typing import cast

from ..benchmark.datasets import benchmark_choices
from ..benchmark.service import BenchmarkBusyError, BenchmarkService, parse_benchmark_request
from ..runpod.monitor import RunpodMonitor
from .datasets import load_attack_choices, load_xstest_choices
from .service import ExperimentService, parse_run_request


class TestingServer(ThreadingHTTPServer):
    def __init__(self, root: Path, port: int, runpod: RunpodMonitor | None = None) -> None:
        self.frontend_dir = root / "frontend" / "dist"
        self.attack_data_dir = root / "data" / "attack600"
        self.xstest_data_dir = root / "data" / "xstest"
        self.experiments = ExperimentService(root / "configs" / "experiments")
        self.run_lock = Lock()
        self.root = root
        self.benchmarks = BenchmarkService(root, self.run_lock)
        self.runpod = runpod or RunpodMonitor()
        super().__init__(("127.0.0.1", port), TestingHandler)
        self.runpod.start()

    def server_close(self) -> None:
        self.runpod.close()
        super().server_close()


class TestingHandler(SimpleHTTPRequestHandler):
    @property
    def testing_server(self) -> TestingServer:
        return cast(TestingServer, self.server)

    def __init__(self, request: socket, client_address: tuple[str, int], server: TestingServer) -> None:
        super().__init__(request, client_address, server, directory=str(server.frontend_dir))

    def do_GET(self) -> None:
        if self.path == "/api/runpod":
            self._send_json(HTTPStatus.OK, self.testing_server.runpod.latest())
        elif self.path == "/api/benchmark/datasets":
            self._send_json(HTTPStatus.OK, benchmark_choices(self.testing_server.root))
        elif self.path == "/api/benchmark":
            self._send_json(HTTPStatus.OK, self.testing_server.benchmarks.latest())
        elif self.path.startswith("/api/benchmark/") and self.path.endswith(("/results.csv", "/errors.csv")):
            errors_only = self.path.endswith("/errors.csv")
            suffix = "/errors.csv" if errors_only else "/results.csv"
            identifier = self.path.removeprefix("/api/benchmark/").removesuffix(suffix)
            try:
                body = (self.testing_server.benchmarks.download_errors(identifier) if errors_only
                        else self.testing_server.benchmarks.download(identifier))
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/csv; charset=utf-8")
                filename = f"benchmark-{identifier}{'-errors' if errors_only else ''}.csv"
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            except ValueError as exc:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
            except OSError as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
        elif self.path in ("/api/configurations", "/api/attack600", "/api/xstest"):
            try:
                if self.path == "/api/configurations":
                    payload = self.testing_server.experiments.configurations()
                elif self.path == "/api/attack600":
                    payload = load_attack_choices(self.testing_server.attack_data_dir)
                else:
                    payload = load_xstest_choices(self.testing_server.xstest_data_dir)
                self._send_json(HTTPStatus.OK, payload)
            except (OSError, ValueError) as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
        elif self.path.startswith("/api/"):
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown API route."})
        elif not self.testing_server.frontend_dir.is_dir():
            self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "Build the frontend first: cd frontend && npm run build"})
        else:
            super().do_GET()

    def do_POST(self) -> None:
        if self.path not in ("/api/run", "/api/benchmark", "/api/benchmark/stop", "/api/runpod/connect"):
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown API route."})
            return
        origin = self.headers.get("Origin")
        allowed_origins = {f"http://{host}:{port}" for host in ("127.0.0.1", "localhost")
                           for port in (self.testing_server.server_port, 5173)}
        if origin is not None and origin not in allowed_origins:
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "Use the local testing page to run an experiment."})
            return
        if self.headers.get_content_type() != "application/json":
            self._send_json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "Expected application/json."})
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 1_048_576:
                raise ValueError("Expected a JSON request no larger than 1 MiB.")
            payload = json.loads(self.rfile.read(size))
        except (ValueError, UnicodeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return
        if self.path == "/api/runpod/connect":
            try:
                self._send_json(HTTPStatus.ACCEPTED, self.testing_server.runpod.connect(payload))
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return
        if self.path in ("/api/benchmark", "/api/benchmark/stop"):
            try:
                if self.path == "/api/benchmark":
                    response = self.testing_server.benchmarks.start(parse_benchmark_request(payload))
                else:
                    if not isinstance(payload, dict) or set(payload) != {"id"} or not isinstance(payload["id"], str):
                        raise ValueError("Expected the benchmark run id.")
                    response = self.testing_server.benchmarks.stop(payload["id"])
                self._send_json(HTTPStatus.ACCEPTED, response)
            except BenchmarkBusyError as exc:
                self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)})
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except OSError as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
            return
        try:
            run_request = parse_run_request(payload)
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return
        if not self.testing_server.run_lock.acquire(blocking=False):
            self._send_json(HTTPStatus.CONFLICT, {"error": "An experiment is already running. Wait for it to finish."})
            return
        try:
            response = self.testing_server.experiments.run(run_request)
            self._send_json(HTTPStatus.OK, response)
        except (OSError, ValueError) as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
        finally:
            self.testing_server.run_lock.release()

    def _send_json(self, status: HTTPStatus, payload: object) -> None:
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)
