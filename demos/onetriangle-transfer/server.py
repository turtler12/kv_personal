#!/usr/bin/env python3
"""Loopback-only Cache Studio UI / JSON proxy and serialized GPU worker."""

from __future__ import annotations

import argparse
import hashlib
import json
import mimetypes
from pathlib import Path
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
DEFAULT_RESULTS = HERE.parents[1] / "results" / "onetriangle-qwen-studio-20261003"
DEFAULT_QASPER_RESULTS = (
    HERE.parents[1] / "results" / "onetriangle-qwen-generalization-20261004"
)
ACTIONS = {"prefill", "transfer", "decode", "delete"}
QASPER_ARTIFACTS = {
    "QASPER-RESULTS.md",
    "qasper-answer-f1.png",
    "qasper-answer-f1.svg",
    "qasper-completion.png",
    "qasper-completion.svg",
    "qasper-first-token-timing.png",
    "qasper-first-token-timing.svg",
    "qasper-paired-quality.png",
    "qasper-paired-quality.svg",
    "qasper-report.json",
    "qasper-v4-baseline.json",
}
MUSIQUE_ARTIFACTS = {
    "MUSIQUE-RESULTS.md",
    "MUSIQUE-FORMAT-DIAGNOSTIC.json",
    "MUSIQUE-FORMAT-DIAGNOSTIC.md",
    "musique-answer-quality.png",
    "musique-answer-quality.svg",
    "musique-completion.png",
    "musique-completion.svg",
    "musique-first-token-timing.png",
    "musique-first-token-timing.svg",
    "musique-paired-quality.png",
    "musique-paired-quality.svg",
    "musique-report.json",
}


def _read_json(path: Path) -> dict:
    document = json.loads(path.read_text())
    if not isinstance(document, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return document


def _public_qasper_selection(selection: dict) -> dict:
    provenance = selection.get("provenance") or {}
    validation = provenance.get("validation") or {}
    if (
        selection.get("status") != "frozen"
        or selection.get("schema") != "onetriangle.qasper-selection.v2"
        or provenance.get("test_split_accessed") is not False
        or validation.get("split") != "validation"
    ):
        raise ValueError("QASPER selection is not a frozen public validation selection")
    papers = []
    for paper in selection.get("papers") or []:
        papers.append(
            {
                key: paper[key]
                for key in (
                    "paper_id",
                    "title",
                    "selection_rank",
                    "context",
                    "context_sha256",
                    "context_chars",
                    "prefix_tokens",
                    "content_audit",
                    "questions",
                )
            }
        )
    eligibility = selection.get("eligibility") or []
    exclusions = {}
    for item in eligibility:
        for reason in item.get("exclusion_reasons") or []:
            exclusions[reason] = exclusions.get(reason, 0) + 1
    return {
        "schema": selection["schema"],
        "selection_semantic_sha256": selection.get("selection_semantic_sha256"),
        "dataset_id": provenance.get("dataset_id"),
        "dataset_revision": provenance.get("dataset_revision"),
        "split": validation["split"],
        "test_split_accessed": False,
        "constraints": selection.get("constraints") or {},
        "missingness": selection.get("missingness") or {},
        "eligibility": {
            "validation_papers": len(eligibility),
            "eligible_papers": sum(bool(item.get("eligible")) for item in eligibility),
            "selected_papers": len(papers),
            "exclusion_reasons": exclusions,
        },
        "models": {
            "source": {
                "id": provenance.get("source_model_id"),
                "revision": provenance.get("source_model_revision"),
            },
            "target": {
                "id": provenance.get("target_model_id"),
                "revision": provenance.get("target_model_revision"),
            },
            "mapper_sha256": provenance.get("mapper_sha256"),
        },
        "papers": papers,
    }


def qasper_results(root: Path) -> dict:
    selection_path = root / "data" / "qasper-selection.json"
    if not selection_path.is_file():
        return {
            "status": "pending",
            "evaluable": False,
            "coverage": None,
            "selection": None,
            "message": "Frozen public validation selection is not available yet.",
        }
    selection_bytes = selection_path.read_bytes()
    selection = _read_json(selection_path)
    result = {
        "status": "pending",
        "evaluable": False,
        "coverage": None,
        "selection": _public_qasper_selection(selection),
        "message": "The frozen real-paper baseline has not produced an artifact yet.",
    }
    artifact_path = root / "qasper-v4-baseline.json"
    if not artifact_path.is_file():
        return result
    artifact_bytes = artifact_path.read_bytes()
    artifact = _read_json(artifact_path)
    provenance = artifact.get("provenance") or {}
    if (
        provenance.get("selection_file_sha256")
        != hashlib.sha256(selection_bytes).hexdigest()
    ):
        raise ValueError("QASPER evaluation does not match the frozen selection")
    result.update(
        {
            "status": artifact.get("status", "invalid"),
            "evaluable": artifact.get("evaluable") is True,
            "coverage": artifact.get("coverage"),
            "message": (
                "The frozen baseline is complete and evaluable."
                if artifact.get("status") == "complete"
                and artifact.get("evaluable") is True
                else "The frozen baseline is still running or is not evaluable."
            ),
        }
    )
    if result["status"] != "complete" or not result["evaluable"]:
        return result
    if not (artifact.get("coverage") or {}).get("complete"):
        raise ValueError("QASPER evaluation claims completion without exact coverage")
    result["summary"] = artifact.get("summary")
    result["rows"] = artifact.get("rows")
    report_path = root / "qasper-report.json"
    if report_path.is_file():
        report = _read_json(report_path)
        if (report.get("input_hashes") or {}).get(
            "evaluation_sha256"
        ) != hashlib.sha256(artifact_bytes).hexdigest():
            raise ValueError("QASPER report does not match the completed evaluation")
        result["report"] = report
    result["figures"] = [
        name
        for name in (
            "qasper-answer-f1.png",
            "qasper-paired-quality.png",
            "qasper-completion.png",
            "qasper-first-token-timing.png",
        )
        if (root / name).is_file()
    ]
    return result


def musique_results(root: Path) -> dict:
    report_path = root / "musique-report.json"
    native_path = root / "musique-native-baseline-remote-v1.json"
    control_path = root / "musique-no-context-control.json"
    if not report_path.is_file():
        return {
            "status": "pending",
            "evaluable": False,
            "message": "The frozen MuSiQue native preflight has not produced a validated report yet.",
        }
    if not native_path.is_file() or not control_path.is_file():
        raise ValueError("MuSiQue report is missing a required completed artifact")
    native_bytes = native_path.read_bytes()
    control_bytes = control_path.read_bytes()
    native = json.loads(native_bytes)
    control = json.loads(control_bytes)
    if not (
        native.get("status") == "complete"
        and native.get("evaluable") is True
        and (native.get("coverage") or {}).get("complete") is True
        and control.get("status") == "complete"
        and control.get("evaluable") is True
        and (control.get("coverage") or {}).get("complete") is True
    ):
        raise ValueError("MuSiQue report references an incomplete artifact")
    report = _read_json(report_path)
    hashes = report.get("input_hashes") or {}
    if (
        hashes.get("native_sha256") != hashlib.sha256(native_bytes).hexdigest()
        or hashes.get("no_context_sha256") != hashlib.sha256(control_bytes).hexdigest()
    ):
        raise ValueError("MuSiQue report does not match the completed artifacts")
    result = {
        "status": "complete",
        "evaluable": True,
        "message": "The frozen MuSiQue native preflight and no-passage control are complete.",
        "report": report,
    }
    verification_path = root / "runtime" / "musique-completion-verification.json"
    if verification_path.is_file():
        verification = _read_json(verification_path)
        verification_hashes = verification.get("hashes") or {}
        if (
            verification_hashes.get("native_artifact")
            == hashlib.sha256(native_bytes).hexdigest()
            and verification_hashes.get("control_artifact")
            == hashlib.sha256(control_bytes).hexdigest()
        ):
            result["verification"] = verification
    format_path = root / "MUSIQUE-FORMAT-DIAGNOSTIC.json"
    if format_path.is_file():
        diagnostic = _read_json(format_path)
        diagnostic_inputs = diagnostic.get("inputs") or {}
        if (diagnostic_inputs.get("native") or {}).get("sha256") == hashlib.sha256(
            native_bytes
        ).hexdigest() and (diagnostic_inputs.get("no_context") or {}).get(
            "sha256"
        ) == hashlib.sha256(control_bytes).hexdigest():
            result["format_diagnostic"] = diagnostic
    result["figures"] = [
        name
        for name in (
            "musique-answer-quality.png",
            "musique-paired-quality.png",
            "musique-completion.png",
            "musique-first-token-timing.png",
        )
        if (root / name).is_file()
    ]
    return result


class StudioServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self,
        address,
        *,
        backend=None,
        engine=None,
        results=DEFAULT_RESULTS,
        qasper_results_path=DEFAULT_QASPER_RESULTS,
        musique_results_path=DEFAULT_QASPER_RESULTS,
        chat_enabled=False,
    ):
        super().__init__(address, Handler)
        self.backend = backend
        self.engine = engine
        self.results = Path(results)
        self.qasper_results = Path(qasper_results_path)
        self.musique_results = Path(musique_results_path)
        self.chat_enabled = bool(chat_enabled)
        self.operation_lock = threading.Lock()
        self.log_lock = threading.Lock()

    def _backend_request(self, path, payload=None):
        raw = None if payload is None else json.dumps(payload).encode()
        request = Request(
            self.backend + path,
            data=raw,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urlopen(request, timeout=600) as response:
                return json.load(response)
        except HTTPError as exc:
            body = json.loads(exc.read())
            error = body.get("error", str(exc))
            if isinstance(error, dict):
                error = error.get("message", str(exc))
            raise APIError(exc.code, error) from exc
        except (URLError, TimeoutError) as exc:
            raise APIError(
                503, "GPU worker unavailable. Start the worker and SSH tunnel."
            ) from exc

    def execute(self, action, payload=None):
        if self.backend:
            return self._backend_request("/api/" + action, payload)
        if self.engine is None:
            raise APIError(503, "GPU worker is not configured.")
        if action == "health":
            return self.engine.health()
        if action == "models":
            return self.engine.models()
        # A single inference operation at a time: preserves cache state and timings.
        if not self.operation_lock.acquire(blocking=False):
            raise APIError(
                409, "GPU worker is busy. Retry after the current operation completes."
            )
        try:
            result = getattr(self.engine, action)(**(payload or {}))
            self.results.mkdir(parents=True, exist_ok=True)
            with self.log_lock, (self.results / "events.jsonl").open("a") as stream:
                stream.write(
                    json.dumps(
                        {"time": time.time(), "action": action, "result": result}
                    )
                    + "\n"
                )
            return result
        finally:
            self.operation_lock.release()

    def chat_health(self):
        if not self.chat_enabled:
            raise APIError(404, "Chat endpoint is not enabled.")
        if self.backend:
            return self._backend_request("/health")
        if self.engine is None:
            raise APIError(503, "GPU worker is not configured.")
        health = self.engine.health()
        registry = self.engine.models()
        edges = registry.get("mapped_edges", [])
        mapped_ready = bool(edges) and all(edge.get("loaded") for edge in edges)
        ready = bool(health.get("ready")) and mapped_ready
        return {
            "status": (
                "ready" if ready else ("error" if health.get("error") else "loading")
            ),
            "ready": ready,
            "models_loaded": sorted(health.get("loaded_models", [])),
            "mappers_loaded": sorted(health.get("loaded_mappers", [])),
            "error": health.get("error"),
        }

    def chat_models(self):
        if not self.chat_enabled:
            raise APIError(404, "Chat endpoint is not enabled.")
        if self.backend:
            return self._backend_request("/v1/models")
        if self.engine is None:
            raise APIError(503, "GPU worker is not configured.")
        models = self.engine.models().get("models", [])
        return {
            "object": "list",
            "data": [
                {
                    "id": item["id"] if isinstance(item, dict) else item,
                    "object": "model",
                    "created": 0,
                    "owned_by": "onetriangle",
                }
                for item in models
            ],
        }

    def chat_completion(self, payload):
        if not self.chat_enabled:
            raise APIError(404, "Chat endpoint is not enabled.")
        if not self.operation_lock.acquire(blocking=False):
            raise APIError(429, "GPU worker is busy; retry the request shortly.")
        try:
            if self.backend:
                result = self._backend_request("/v1/chat/completions", payload)
            else:
                if self.engine is None:
                    raise APIError(503, "GPU worker is not configured.")
                result = self.engine.chat_completion(payload)
            event = {
                "time": time.time(),
                "action": "chat.completion",
                "model": result.get("model"),
                "usage": result.get("usage"),
            }
            diagnostics = result.get("onetriangle")
            if isinstance(diagnostics, dict):
                event["mode"] = diagnostics.get("mode")
                event["timing_ms"] = diagnostics.get("timing_ms")
            self.results.mkdir(parents=True, exist_ok=True)
            with self.log_lock, (self.results / "events.jsonl").open("a") as stream:
                stream.write(json.dumps(event) + "\n")
            return result
        finally:
            self.operation_lock.release()


class APIError(Exception):
    def __init__(self, status, message):
        self.status = status
        super().__init__(message)


class Handler(BaseHTTPRequestHandler):
    # StudioServer is the only constructor for this request handler.
    server: StudioServer  # pyright: ignore[reportIncompatibleVariableOverride]
    server_version = "OneTriangleLocal/1"

    def log_message(self, format, *args):
        # Never print prompt bodies or generation text into access logs.
        super().log_message(format, *args)

    def send(self, status, body, content_type="application/json"):
        if content_type == "application/json" and not isinstance(body, bytes):
            body = json.dumps(body, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'",
        )
        self.end_headers()
        self.wfile.write(body)

    def validate_origin(self):
        host = urlparse("http://" + self.headers.get("Host", "")).hostname
        if host not in {"127.0.0.1", "localhost", "::1"}:
            raise APIError(403, "This service only accepts loopback hosts.")
        origin = self.headers.get("Origin")
        if origin:
            parsed = urlparse(origin)
            if parsed.scheme != "http" or parsed.netloc != self.headers.get("Host"):
                raise APIError(403, "Cross-origin requests are disabled.")

    def handle_error(self, exc, *, openai=False):
        if openai:
            status = exc.status if isinstance(exc, APIError) else 400
            if not isinstance(
                exc, (APIError, ValueError, TypeError, json.JSONDecodeError)
            ):
                status = 500
            param = getattr(exc, "param", None)
            code = "server_error" if status >= 500 else "invalid_request_error"
            return self.send(
                status,
                {
                    "error": {
                        "message": "Inference failed; inspect the worker." if status == 500 else str(exc),
                        "type": code,
                        "param": param,
                        "code": code,
                    }
                },
            )
        if isinstance(exc, APIError):
            self.send(exc.status, {"error": str(exc)})
        elif isinstance(exc, KeyError):
            self.send(404, {"error": str(exc)})
        elif isinstance(exc, (ValueError, TypeError, json.JSONDecodeError)):
            self.send(400, {"error": str(exc)})
        else:
            self.send(500, {"error": f"{type(exc).__name__}: {exc}"})

    def do_GET(self):
        try:
            self.validate_origin()
            path = urlparse(self.path).path
            if path == "/health":
                health = self.server.chat_health()
                return self.send(200 if health.get("ready") else 503, health)
            if path == "/v1/models":
                return self.send(200, self.server.chat_models())
            if path in {"/", "/index.html"}:
                return self.send(
                    200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8"
                )
            if path in {"/api/health", "/api/models"}:
                return self.send(200, self.server.execute(path.rsplit("/", 1)[1]))
            if path == "/api/results":
                file = self.server.results / "benchmark.json"
                benchmark_bytes = file.read_bytes() if file.exists() else None
                result = (
                    json.loads(benchmark_bytes)
                    if benchmark_bytes is not None
                    else {"status": "pending", "rows": [], "summary": {}}
                )
                verification = self.server.results / "independent-verification.json"
                if verification.is_file() and benchmark_bytes is not None:
                    audit = json.loads(verification.read_text())
                    expected = audit.get("input_hashes", {}).get(
                        "benchmark_json_sha256"
                    )
                    if expected == hashlib.sha256(benchmark_bytes).hexdigest():
                        result["verification"] = audit
                research = self.server.results / "research.json"
                if research.is_file():
                    result["research"] = json.loads(research.read_text())
                extension = self.server.results / "compositional.json"
                if extension.is_file():
                    document = json.loads(extension.read_text())
                    result["compositional"] = {
                        key: document[key]
                        for key in ("status", "provenance", "summary")
                    }
                thinking = self.server.results / "thinking-v4.json"
                if thinking.is_file():
                    document = json.loads(thinking.read_text())
                    digest = document.get("provenance", {}).get("mapper_sha256")
                    if digest and digest == result.get("provenance", {}).get(
                        "mapper_sha256"
                    ):
                        result["thinking"] = {
                            key: document[key]
                            for key in ("status", "provenance", "summary")
                        }
                return self.send(200, result)
            if path == "/api/qasper":
                return self.send(200, qasper_results(self.server.qasper_results))
            if path == "/api/musique":
                return self.send(200, musique_results(self.server.musique_results))
            if path.startswith("/artifacts/"):
                name = path.removeprefix("/artifacts/")
                if name not in {
                    "latency.png",
                    "quality.png",
                    "category-quality.png",
                    "fanout.png",
                    "benchmark.json",
                    "RESULTS.md",
                    "research.json",
                    "development.png",
                    "precision.png",
                    "hybrid.png",
                    "compositional.png",
                    "independent-verification.json",
                    "thinking-comparison.png",
                    "thinking-v4.json",
                }:
                    raise APIError(404, "Artifact not found.")
                file = self.server.results / name
                if not file.is_file():
                    raise APIError(404, "Artifact not generated yet.")
                return self.send(
                    200,
                    file.read_bytes(),
                    mimetypes.guess_type(name)[0] or "application/octet-stream",
                )
            if path.startswith("/qasper-artifacts/"):
                name = path.removeprefix("/qasper-artifacts/")
                if name not in QASPER_ARTIFACTS:
                    raise APIError(404, "Artifact not found.")
                file = self.server.qasper_results / name
                if not file.is_file():
                    raise APIError(404, "Artifact not generated yet.")
                return self.send(
                    200,
                    file.read_bytes(),
                    mimetypes.guess_type(name)[0] or "application/octet-stream",
                )
            if path.startswith("/musique-artifacts/"):
                name = path.removeprefix("/musique-artifacts/")
                if name not in MUSIQUE_ARTIFACTS:
                    raise APIError(404, "Artifact not found.")
                file = self.server.musique_results / name
                if not file.is_file():
                    raise APIError(404, "Artifact not generated yet.")
                return self.send(
                    200,
                    file.read_bytes(),
                    mimetypes.guess_type(name)[0] or "application/octet-stream",
                )
            raise APIError(404, "Route not found.")
        except Exception as exc:
            request_path = urlparse(self.path).path
            self.handle_error(
                exc,
                openai=request_path.startswith("/v1/") or request_path == "/health",
            )

    def do_POST(self):
        try:
            self.validate_origin()
            path = urlparse(self.path).path
            openai = path == "/v1/chat/completions"
            if openai:
                if (
                    self.headers.get("Content-Type", "").split(";")[0]
                    != "application/json"
                ):
                    raise APIError(415, "Content-Type must be application/json.")
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 1_000_000:
                    raise APIError(
                        413, "JSON body must be between 1 and 1,000,000 bytes."
                    )
                payload = json.loads(self.rfile.read(length))
                if not isinstance(payload, dict):
                    raise ValueError("JSON body must be an object.")
                return self.send(200, self.server.chat_completion(payload))
            action = path.removeprefix("/api/")
            if path != "/api/" + action or action not in ACTIONS:
                raise APIError(404, "Route not found.")
            if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                raise APIError(415, "Content-Type must be application/json.")
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 1_000_000:
                raise APIError(413, "JSON body must be between 1 and 1,000,000 bytes.")
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("JSON body must be an object.")
            return self.send(200, self.server.execute(action, payload))
        except Exception as exc:
            self.handle_error(
                exc, openai=urlparse(self.path).path == "/v1/chat/completions"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--backend", help="Loopback URL of SSH-forwarded GPU worker")
    parser.add_argument(
        "--engine",
        action="store_true",
        help="Load actual Qwen checkpoints on this machine",
    )
    parser.add_argument(
        "--chat",
        action="store_true",
        help="Enable OpenAI-compatible chat routes and validate chat models at startup",
    )
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--qasper-results", type=Path, default=DEFAULT_QASPER_RESULTS)
    parser.add_argument("--musique-results", type=Path, default=DEFAULT_QASPER_RESULTS)
    args = parser.parse_args()
    if bool(args.backend) == bool(args.engine):
        parser.error("choose exactly one of --backend or --engine")
    engine = None
    if args.backend:
        parsed = urlparse(args.backend)
        if parsed.scheme != "http" or parsed.hostname not in {"localhost", "127.0.0.1"}:
            parser.error("--backend must be an HTTP loopback URL (use SSH forwarding)")
    if args.engine:
        from engine import TransferEngine

        engine = TransferEngine()
        if args.chat:
            engine.prepare_chat()
    server = StudioServer(
        ("127.0.0.1", args.port),
        backend=args.backend,
        engine=engine,
        results=args.results,
        qasper_results_path=args.qasper_results,
        musique_results_path=args.musique_results,
        chat_enabled=args.chat,
    )
    print(f"OneTriangle Cache Studio: http://127.0.0.1:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
