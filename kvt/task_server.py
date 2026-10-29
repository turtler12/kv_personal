"""Minimal HTTP front end for :class:`kvt.task_service.TaskService` (stdlib only).

Endpoints (JSON in, JSON out; API key in the ``Authorization: Bearer`` header):

- ``POST /v1/projects``                 {project, data_path | rows, variant?, prefill?, decode?}
- ``POST /v1/projects/<p>/run``         {data_path | rows, test_size?, generic_cfg?, destination?}  (one-call autopilot)
- ``POST /v1/projects/<p>/prepare``     {test_size?, seed?}
- ``POST /v1/projects/<p>/train``       {}
- ``POST /v1/projects/<p>/evaluate``    {generic_cfg, n?}
- ``POST /v1/projects/<p>/package``     {destination?}
- ``POST /v1/projects/<p>/generate``    {context, query, max_new?}
- ``GET  /v1/projects/<p>``             project status
- ``GET  /v1/usage``                    usage log

Run: ``python -m kvt.task_server --root /srv/kvt-service --port 8787``.
GPU-heavy calls (train, evaluate, generate) run inline; put the server behind a
queue for production multi-tenant loads.
"""

from __future__ import annotations

import argparse
import json
import re
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .task_service import ApiKeyError, QuotaError, TaskService

__all__ = ["make_handler", "serve"]

_PROJECT = re.compile(r"^/v1/projects/([A-Za-z0-9_\- ]+)(?:/([a-z]+))?$")


def make_handler(service: TaskService, *, device: str = "cuda:0") -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, sort_keys=True, default=str).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _key(self) -> str:
            auth = self.headers.get("Authorization", "")
            if not auth.startswith("Bearer "):
                raise ApiKeyError("missing Authorization: Bearer <api key>")
            return auth[len("Bearer "):].strip()

        def _body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length") or 0)
            if not length:
                return {}
            value = json.loads(self.rfile.read(length))
            if not isinstance(value, dict):
                raise ValueError("request body must be a JSON object")
            return value

        def _dispatch(self, method: str) -> None:
            try:
                key = self._key()
                path = self.path.rstrip("/")
                if method == "GET" and path == "/v1/usage":
                    self._send(200, {"usage": service.usage(key)})
                    return
                if method == "POST" and path == "/v1/projects":
                    self._send(200, self._handle(key, "projects", None, method, self._body()))
                    return
                match = _PROJECT.match(path)
                if not match:
                    self._send(404, {"error": f"unknown endpoint {path}"})
                    return
                project, action = match.group(1), match.group(2)
                body = self._body() if method == "POST" else {}
                self._send(200, self._handle(key, project, action, method, body))
            except ApiKeyError as error:
                self._send(401, {"error": str(error)})
            except QuotaError as error:
                self._send(429, {"error": str(error)})
            except FileNotFoundError as error:
                self._send(404, {"error": str(error)})
            except (ValueError, TypeError, FileExistsError, KeyError) as error:
                self._send(400, {"error": f"{type(error).__name__}: {error}"})

        def _handle(self, key: str, project: str, action: str | None, method: str,
                    body: dict[str, Any]) -> dict[str, Any]:
            if method == "GET":
                return {"status": service.status(key, project)}
            if action is None and project != "projects":  # POST /v1/projects/<p> with no action
                raise ValueError("POST a lifecycle action: prepare, train, evaluate, package, generate")
            if project == "projects":
                data = body.get("data_path")
                if not data and body.get("rows"):
                    handle = tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False)
                    with handle as stream:
                        for row in body["rows"]:
                            stream.write(json.dumps(row) + "\n")
                    data = handle.name
                if not data:
                    raise ValueError("pass data_path or rows")
                status = service.create_project(
                    key, project=str(body["project"]), data=data,
                    variant=str(body.get("variant", "B0")), prefill=str(body.get("prefill", "1.7B")),
                    decode=str(body.get("decode", "8B")))
                return {"status": status}
            if action == "prepare":
                return {"prepared": service.prepare(key, project, test_size=int(body.get("test_size", 100)),
                                                    seed=int(body.get("seed", 0)))}
            if action == "run":
                data = body.get("data_path")
                if not data and body.get("rows"):
                    handle = tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False)
                    with handle as stream:
                        for row in body["rows"]:
                            stream.write(json.dumps(row) + "\n")
                    data = handle.name
                if not data:
                    raise ValueError("pass data_path or rows")
                return {"run": service.run(key, project=project, data=data,
                                           test_size=int(body.get("test_size", 100)),
                                           seed=int(body.get("seed", 0)),
                                           generic_cfg=body.get("generic_cfg"),
                                           destination=body.get("destination"))}
            if action == "train":
                results = service.train(key, project)
                return {"train": [r.to_dict() for r in results]}
            if action == "evaluate":
                report = service.evaluate(key, project, generic_cfg=str(body["generic_cfg"]),
                                          n=int(body.get("n", 100)), device=device)
                return {"evaluation": report.to_dict(include_predictions=False)}
            if action == "package":
                return {"package": str(service.package(key, project, body.get("destination")))}
            if action == "generate":
                answer = service.generate(key, project, context=str(body["context"]),
                                          query=str(body["query"]), device=device,
                                          max_new=int(body.get("max_new", 1024)))
                return {"answer": answer}
            raise ValueError(f"unknown action {action!r}")

        def do_GET(self) -> None:  # noqa: N802
            self._dispatch("GET")

        def do_POST(self) -> None:  # noqa: N802
            self._dispatch("POST")

        def log_message(self, fmt: str, *args: Any) -> None:  # quiet by default
            pass

    return Handler


def serve(root: str | Path, *, host: str = "127.0.0.1", port: int = 8787,
          device: str = "cuda:0") -> ThreadingHTTPServer:
    """Create (not start) the HTTP server; callers run ``serve_forever`` themselves."""

    service = TaskService(root)
    return ThreadingHTTPServer((host, port), make_handler(service, device=device))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="task-adapter HTTP service")
    parser.add_argument("--root", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)
    server = serve(args.root, host=args.host, port=args.port, device=args.device)
    print(f"task service on http://{args.host}:{args.port} (root {args.root})", flush=True)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
