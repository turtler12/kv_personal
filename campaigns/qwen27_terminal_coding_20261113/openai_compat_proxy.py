#!/usr/bin/env python3
from __future__ import annotations

import argparse
import http.client
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

DROP_FIELDS = {"stream_options"}


class ProxyHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    target = ""

    def do_GET(self) -> None:  # noqa: N802
        self._proxy(None)

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        emulate_stream = False
        if self.headers.get("Content-Type", "").startswith("application/json"):
            payload = json.loads(body)
            if isinstance(payload, dict):
                for field in DROP_FIELDS:
                    payload.pop(field, None)
                emulate_stream = payload.get("stream") is True
                if emulate_stream:
                    payload["stream"] = False
            body = json.dumps(payload).encode()
        self._proxy(body, emulate_stream=emulate_stream)

    def _proxy(self, body: bytes | None, *, emulate_stream: bool = False) -> None:
        target = urlsplit(self.target)
        connection = http.client.HTTPConnection(target.hostname, target.port, timeout=600)
        path = f"{target.path.rstrip('/')}{self.path}"
        headers = {
            key: value
            for key, value in self.headers.items()
            if key.lower() not in {"host", "content-length", "connection", "accept-encoding"}
        }
        if body is not None:
            headers["Content-Length"] = str(len(body))
        connection.request(self.command, path, body=body, headers=headers)
        response = connection.getresponse()
        response_body = response.read()
        if emulate_stream and response.status < 400:
            payload = json.loads(response_body)
            choice = (payload.get("choices") or [{}])[0]
            message = choice.get("message") or {}
            delta = {
                key: message[key]
                for key in ("role", "content", "reasoning_content", "tool_calls")
                if key in message and message[key] is not None
            }
            chunk = {
                "id": payload.get("id"),
                "object": "chat.completion.chunk",
                "created": payload.get("created"),
                "model": payload.get("model"),
                "choices": [
                    {
                        "index": choice.get("index", 0),
                        "delta": delta,
                        "finish_reason": choice.get("finish_reason"),
                    }
                ],
                "usage": payload.get("usage"),
            }
            response_body = (
                f"data: {json.dumps(chunk)}\n\n"
                "data: [DONE]\n\n"
            ).encode()
        self.send_response(response.status)
        if emulate_stream and response.status < 400:
            self.send_header("Content-Type", "text/event-stream")
        else:
            for key, value in response.getheaders():
                if key.lower() not in {"connection", "content-length", "transfer-encoding", "content-encoding"}:
                    self.send_header(key, value)
        self.send_header("Content-Length", str(len(response_body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(response_body)
        self.wfile.flush()
        connection.close()
        self.close_connection = True

    def log_message(self, format: str, *args: object) -> None:
        return


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--listen", type=int, required=True)
    parser.add_argument("--target", required=True)
    args = parser.parse_args()
    ProxyHandler.target = args.target
    ThreadingHTTPServer(("127.0.0.1", args.listen), ProxyHandler).serve_forever()


if __name__ == "__main__":
    main()
