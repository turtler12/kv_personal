"""Small stdlib HTTP gateway for routing supported customer aliases."""

from hmac import compare_digest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import socket
from typing import Any, Dict, Optional, Tuple
from urllib import error, request

from .models import ROUTE_ENV_KEYS, resolve_model

MAX_BODY_BYTES = 16 * 1024 * 1024


class ConfigurationError(RuntimeError):
    pass


def _json_bytes(payload: Any) -> bytes:
    return json.dumps(payload, separators=(",", ":")).encode("utf-8")


def _route(model: str) -> Tuple[str, Optional[str], str]:
    key = ROUTE_ENV_KEYS[model]
    prefix = f"ONE_TRIANGLE_UPSTREAM_{key}"
    url = os.getenv(prefix + "_URL")
    if not url:
        raise ConfigurationError(f"missing {prefix}_URL")
    return url, os.getenv(prefix + "_API_KEY"), os.getenv(prefix + "_MODEL", model)


def _validate(payload: Any) -> Dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("body must be a JSON object")
    allowed = {"model", "context", "max_tokens"}
    unknown = sorted(set(payload) - allowed)
    if unknown:
        raise ValueError("unknown fields: " + ", ".join(unknown))
    if set(payload) != allowed:
        missing = sorted(allowed - set(payload))
        raise ValueError("missing fields: " + ", ".join(missing))
    try:
        model = resolve_model(payload["model"])
    except ValueError as exc:
        raise ValueError(str(exc)) from exc
    context = payload["context"]
    max_tokens = payload["max_tokens"]
    if not isinstance(context, str) or not context:
        raise ValueError("context must be a non-empty string")
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or not 1 <= max_tokens <= 65536:
        raise ValueError("max_tokens must be an integer between 1 and 65536")
    return {"model": model, "context": context, "max_tokens": max_tokens}


def _call_upstream(payload: Dict[str, Any]) -> Tuple[int, Any]:
    url, api_key, upstream_model = _route(payload["model"])
    upstream_payload = {
        "model": upstream_model,
        "messages": [{"role": "user", "content": payload["context"]}],
        "max_tokens": payload["max_tokens"],
        "temperature": 0,
    }
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = request.Request(url, data=_json_bytes(upstream_payload), method="POST", headers=headers)
    timeout = float(os.getenv("ONE_TRIANGLE_GATEWAY_TIMEOUT", "120"))
    try:
        with request.urlopen(req, timeout=timeout) as response:
            raw = response.read()
            status = response.status
    except error.HTTPError as exc:
        raw = exc.read()
        status = exc.code
    except (error.URLError, socket.timeout, TimeoutError) as exc:
        return 502, {"error": "upstream unavailable", "detail": str(exc)}
    try:
        result = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return 502, {"error": "upstream returned invalid JSON"}
    if not isinstance(result, dict):
        return 502, {"error": "upstream returned a non-object JSON response"}
    if status >= 400:
        return status, result
    # Relay the complete upstream object, including usage and prefill metadata.
    return status, result


def _request_path(path: str) -> str:
    """Remove an optional public routing prefix while keeping local paths valid."""
    prefix = os.getenv("ONE_TRIANGLE_GATEWAY_PREFIX", "").strip()
    if not prefix:
        return path
    prefix = "/" + prefix.strip("/")
    if path == prefix:
        return "/"
    if path.startswith(prefix + "/"):
        return path[len(prefix):]
    return path


class GatewayHandler(BaseHTTPRequestHandler):
    server_version = "OneTriangleGateway/0.1"

    def _send(self, status: int, payload: Any) -> None:
        body = _json_bytes(payload)
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _authenticated(self) -> bool:
        expected = os.getenv("ONE_TRIANGLE_GATEWAY_API_KEY")
        if not expected:
            raise ConfigurationError("missing ONE_TRIANGLE_GATEWAY_API_KEY")
        supplied = self.headers.get("Authorization", "")
        prefix = "Bearer "
        return supplied.startswith(prefix) and compare_digest(supplied[len(prefix):], expected)

    def do_GET(self) -> None:
        if _request_path(self.path) == "/health":
            self._send(200, {"status": "ok"})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self) -> None:
        if _request_path(self.path) != "/v1/prefill":
            self._send(404, {"error": "not found"})
            return
        try:
            if not self._authenticated():
                self._send(401, {"error": "unauthorized"})
                return
            content_type = self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
            if content_type != "application/json":
                self._send(415, {"error": "Content-Type must be application/json"})
                return
            raw_length = self.headers.get("Content-Length")
            if raw_length is None:
                self._send(411, {"error": "Content-Length required"})
                return
            length = int(raw_length)
            if length <= 0 or length > MAX_BODY_BYTES:
                self._send(413, {"error": "invalid request body size"})
                return
            try:
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send(400, {"error": "invalid JSON"})
                return
            validated = _validate(payload)
            status, result = _call_upstream(validated)
            self._send(status, result)
        except ValueError as exc:
            self._send(400, {"error": str(exc)})
        except ConfigurationError as exc:
            self._send(503, {"error": "gateway is not configured", "detail": str(exc)})
        except Exception:
            self._send(500, {"error": "internal gateway error"})

    def log_message(self, format: str, *args: Any) -> None:
        return


def make_server(host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), GatewayHandler)


def main() -> None:
    host = os.getenv("ONE_TRIANGLE_GATEWAY_HOST", "127.0.0.1")
    port = int(os.getenv("ONE_TRIANGLE_GATEWAY_PORT", "8000"))
    server = make_server(host, port)
    print(f"One Triangle gateway listening on http://{host}:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
