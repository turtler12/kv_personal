from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request

import pytest

from kvt.task_server import serve
from kvt.task_service import TaskService


@pytest.fixture()
def server(tmp_path):
    httpd = serve(tmp_path / "svc", host="127.0.0.1", port=0)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield httpd, TaskService(tmp_path / "svc"), f"http://127.0.0.1:{httpd.server_address[1]}"
    finally:
        httpd.shutdown()


def call(base, path, *, key=None, method="GET", body=None):
    request = urllib.request.Request(base + path, method=method)
    if key:
        request.add_header("Authorization", f"Bearer {key}")
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        request.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(request, data=data) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def rows(n=4):
    return [{"id": f"i{i}", "group_id": f"g{i % 2}", "context": "body " * 40,
             "query": f"q{i}?", "reference": f"a{i}"} for i in range(n)]


def test_http_auth_and_lifecycle(server):
    _, service, base = server
    secret, _ = service.issue_key("acme")

    code, payload = call(base, "/v1/usage")
    assert code == 401 and "Bearer" in payload["error"]
    code, payload = call(base, "/v1/usage", key="kvt_sk_bogus")
    assert code == 401

    code, payload = call(base, "/v1/projects", key=secret, method="POST",
                         body={"project": "bot", "rows": rows()})
    assert code == 200 and payload["status"]["stage"] == "ingested"

    code, payload = call(base, "/v1/projects/bot", key=secret)
    assert code == 200 and payload["status"]["stage"] == "ingested"

    code, payload = call(base, "/v1/projects/missing", key=secret)
    assert code == 404

    code, payload = call(base, "/v1/usage", key=secret)
    assert code == 200 and [r["event"] for r in payload["usage"]] == ["create_project"]


def test_http_bad_requests(server):
    _, service, base = server
    secret, _ = service.issue_key("beta")
    code, payload = call(base, "/v1/projects", key=secret, method="POST", body={"project": "p"})
    assert code == 400 and "data_path or rows" in payload["error"]
    code, payload = call(base, "/v1/nowhere", key=secret)
    assert code == 404
