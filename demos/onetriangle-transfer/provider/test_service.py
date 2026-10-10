"""API coordination tests with a real HTTP server and an isolated fake decoder."""

from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import threading
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pytest

from service import PrefillService, make_handler


PAYLOAD = {
    "model": "qwen3-32b",
    "context": "Operational document.",
    "messages": [{"role": "user", "content": "Who owns it?"}],
    "mode": "onetriangle",
    "max_tokens": 8,
}


class FakeWorker:
    def __init__(self):
        self.exports = 0

    def encode(self, context, query, max_tokens):
        return list(range(35)), list(range(42))

    def export(self, context, query, root, *, max_tokens):
        self.exports += 1
        cache_id = "a" * 32
        (root / cache_id).mkdir(parents=True)
        return {
            "cache_id": cache_id,
            "prompt_token_ids": list(range(42)),
            "context_tokens": 35,
            "imported_prefix_tokens": 32,
            "target_prompt_tokens": 10,
        }


def response():
    return {
        "choices": [{"text": "Ari Cho", "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 42, "completion_tokens": 3, "total_tokens": 45},
    }


def test_mapped_request_uses_explicit_cache_handle_and_cleans_after_success(tmp_path):
    worker = FakeWorker()
    service = PrefillService(worker, tmp_path, "http://127.0.0.1:8791")
    sent = []

    def decoder(path, payload=None):
        sent.append((path, payload))
        assert (tmp_path / ("a" * 32)).is_dir()
        return response()

    service._decoder = decoder
    result = service.complete(PAYLOAD)
    assert sent[0][0] == "/v1/completions"
    assert sent[0][1]["prompt"] == list(range(42))
    assert sent[0][1]["kv_transfer_params"] == {"onetriangle_cache_id": "a" * 32}
    assert result["choices"][0]["message"]["content"] == "Ari Cho"
    assert result["usage"]["total_tokens"] == 45
    assert not list(tmp_path.iterdir())
    assert "cache_id" not in result["onetriangle"]
    assert "prompt_token_ids" not in result["onetriangle"]


def test_native_control_does_no_source_prefill_or_external_import(tmp_path):
    worker = FakeWorker()
    service = PrefillService(worker, tmp_path, "http://127.0.0.1:8791")
    sent = []
    service._decoder = lambda path, payload: sent.append(payload) or response()
    result = service.complete({**PAYLOAD, "mode": "normal"})
    assert worker.exports == 0
    assert "kv_transfer_params" not in sent[0]
    assert result["onetriangle"]["imported_prefix_tokens"] == 0


def test_uncertain_decoder_failure_retains_cache_for_inflight_reader(tmp_path):
    service = PrefillService(FakeWorker(), tmp_path, "http://127.0.0.1:8791")

    def failure(*args):
        raise URLError("timeout")

    service._decoder = failure
    with pytest.raises(URLError):
        service.complete(PAYLOAD)
    assert (tmp_path / ("a" * 32)).exists()


def test_http_auth_validation_and_busy_response(tmp_path):
    service = PrefillService(FakeWorker(), tmp_path, "http://127.0.0.1:8791")
    service._decoder = lambda *args, **kwargs: response()
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(service, "test-only"))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}/v1/chat/completions"

    def call(payload, key="test-only"):
        request = Request(
            url,
            json.dumps(payload).encode(),
            headers={"Authorization": "Bearer " + key},
        )
        return urlopen(request, timeout=3)

    try:
        with pytest.raises(HTTPError) as error:
            call(PAYLOAD, "wrong")
        assert error.value.code == 401
        with pytest.raises(HTTPError) as error:
            call({**PAYLOAD, "stream": True})
        assert error.value.code == 400
        # The response can reach the client just before the handler's finally
        # releases the lock. Wait for that completion before simulating overlap.
        assert service.lock.acquire(timeout=2)
        try:
            with pytest.raises(HTTPError) as error:
                call(PAYLOAD)
            assert error.value.code == 429
        finally:
            service.lock.release()
        with call(PAYLOAD) as result:
            assert json.load(result)["choices"][0]["message"]["content"] == "Ari Cho"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


@pytest.mark.parametrize(
    "url", ["file:///tmp/secret", "http://user:pass@host", "ftp://host"]
)
def test_decoder_address_is_operator_configured_http_only(tmp_path: Path, url):
    with pytest.raises(ValueError):
        PrefillService(FakeWorker(), tmp_path, url)
