"""CPU-only HTTP timing and real trained-map tests, never model speed results."""

import json
import threading
import time
from contextlib import contextmanager
from http.server import HTTPServer
from types import SimpleNamespace as NS

import pytest
import torch
from test_vllm_map import arguments
from test_vllm_map import trained as trained

from kvt_vllm import inkling_online as online
from kvt_vllm import inkling_pilot as pilot
from kvt_vllm.inkling_transfer import digest, save_rank, verify_ranks
from scripts.inkling_ridge_apply import ResidentRidge


@contextmanager
def serving(service, *, streaming=True):
    server = HTTPServer(("127.0.0.1", 0), online.handler(service, streaming=streaming))
    thread = threading.Thread(target=lambda: server.serve_forever(poll_interval=.01), daemon=True)
    thread.start()
    try:
        yield "http://127.0.0.1:" + str(server.server_port)
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()


def request_body():
    return {"request_nonce": "a" * 32, "input_ids": [7, 8, 9], "arm": "mapped", "deployment_sha256": "deployment"}


class DelayedFixture:
    """Known sleep delays test clock inclusion; no inference timing is claimed."""

    metadata = {"deployment_sha256": "deployment", "max_model_len": 1024}

    def __init__(self, *, fail=False):
        self.phases, self.fail = [], fail

    def request(self, route, body):
        for phase in ("capture", "map", "transport", "tail"):
            time.sleep(.025)
            self.phases.append(phase)
        return {"status": "error" if self.fail else "ok", "request_nonce": body["request_nonce"],
                "arm": body["arm"], "deployment_sha256": "deployment", "input_ids_sha256": digest(body["input_ids"]),
                "terminal": {"token_ids": [42], "text": "fixture"}}


def test_one_real_client_clock_includes_every_delayed_phase():
    service = DelayedFixture()
    with serving(service) as url:
        result = online.first_token_request(url, request_body())
    assert result["status"] == "ok"
    assert service.phases == ["capture", "map", "transport", "tail"]
    assert result["client_ttft_ms"] >= 100
    assert result["request_wall_seconds"] * 1000 >= result["client_ttft_ms"]
    assert result["token"]["token_ids"] == [42]
    assert any("[DONE]" in line for line in result["raw_sse"])


def test_failure_has_no_invented_token_or_ttft():
    with serving(DelayedFixture(fail=True)) as url:
        result = online.first_token_request(url, request_body())
    assert result["status"] == "error" and result["client_ttft_ms"] is None
    assert result["receipt"]["status"] == "error"


def test_loopback_client_receipts_and_nonlocal_url_rejection():
    with serving(DelayedFixture(), streaming=False) as url:
        client = online.NativeClient(url)
        assert client.metadata["deployment_sha256"] == "deployment"
        assert client.request("/generate", request_body())["terminal"]["token_ids"] == [42]
    with pytest.raises(ValueError, match="loopback"):
        online.NativeClient("https://example.org")


def test_shared_store_identity_and_foreign_directory(tmp_path):
    root, first = online.store_root(tmp_path / "shared")
    assert online.store_root(root) == (root, first)
    other = tmp_path / "foreign"
    other.mkdir()
    (other / "data").write_text("existing")
    with pytest.raises(ValueError, match="start empty"):
        online.store_root(other)
    for ids in ([1], [True, 2], [1, -2], [1] * 4):
        with pytest.raises(ValueError):
            online._ids(ids, 4)
    assert online._ids([1], 4, minimum=1) == [1]


def test_resident_constructor_checks_real_checkpoint_and_shared_deployments(trained, tmp_path, monkeypatch):
    directory, sources, kwargs = arguments(trained, length=9)
    root, store = online.store_root(tmp_path)
    metadata = {}
    for role, identity, layout in (("mini", sources[0]["identity"], sources[0]["snapshot"]["signature"]),
                                   ("small", kwargs["target_identity"], kwargs["target_signature"])):
        value = {"role": role, "store": store, "identity": identity, "signature": layout,
                 "max_model_len": 4096, "implementation_sha256": online.implementation_digest()}
        value = json.loads(json.dumps(value))
        (root / role).mkdir()
        (root / role / "online-ready.json").write_text(json.dumps(value))
        metadata[role] = value
    monkeypatch.setattr(online, "NativeClient", lambda role: NS(metadata=metadata[role]))
    args = NS(directory=root, mini_url="mini", small_url="small", checkpoint=directory, device="cpu", batch_rows=2)
    service = online.MappedService(args)
    try:
        assert service.metadata["mapper_resident_bytes"] > 0
        assert service.metadata["mapper_placement"]["device"] == "cpu"
        assert service.metadata["max_prompt_tokens"] == 4095
        assert service.metadata["mapper_digest"] == digest(service.mapper.index)
    finally:
        service.mapper.close()
    metadata["mini"]["implementation_sha256"] = "changed"
    with pytest.raises(ValueError, match="implementation digests"):
        online.MappedService(args)


def test_online_real_resident_map_unique_artifacts_and_same_layout_controls(trained, tmp_path):
    directory, sources, kwargs = arguments(trained, length=9)
    source_identity, target_identity = sources[0]["identity"], kwargs["target_identity"]
    service = online.MappedService.__new__(online.MappedService)
    service.root, service.provenance = tmp_path, kwargs["provenance"]
    service.maximum, service.batch_rows = 1024, 2
    service.metadata = {"deployment_sha256": "deployment"}
    service.mapper = ResidentRidge(directory, service.provenance, device="cpu")
    (tmp_path / "mini").mkdir()
    (tmp_path / "small").mkdir()
    calls = []

    class Mini:
        metadata = {"identity": source_identity}

        def request(self, route, body):
            calls.append(("mini", route, list(body["input_ids"])))
            if route == "/generate":
                return {"input_ids_sha256": digest(body["input_ids"]), "token_ids": [24], "text": "mini"}
            assert body["input_ids"] == list(range(9))
            receipts = [save_rank(tmp_path / "mini", body["artifact"], e["snapshot"], e["identity"], e["prefix_sha256"])
                        for e in sources]
            torch.save(kwargs["embedding_bundle"], tmp_path / "mini" / (body["artifact"] + ".embeddings.pt"))
            return {"rank_receipts": receipts}

    class Small:
        metadata = {"identity": target_identity, "signature": kwargs["target_signature"]}

        def request(self, route, body):
            calls.append(("small", route, list(body["input_ids"])))
            ranks = verify_ranks(tmp_path / "small", body["artifact"], target_identity, 9,
                                 digest(list(range(9))), target_identity["world"]) if "artifact" in body else None
            return {"input_ids_sha256": digest(body["input_ids"]), "token_ids": [42], "text": "small",
                    "load_receipts": ranks}

    service.mini, service.small = Mini(), Small()
    body = dict(request_body(), input_ids=list(range(10)))
    try:
        with serving(service) as url:
            result = online.first_token_request(url, body)
            assert result["status"] == "ok"
            duplicate = online.first_token_request(url, body)
            assert duplicate["status"] == "error" and duplicate["client_ttft_ms"] is None
            native = online.first_token_request(url, dict(body, request_nonce="b" * 32, arm="native-small"))
            assert native["status"] == "ok"
            mini = online.first_token_request(url, dict(body, request_nonce="c" * 32, arm="native-mini"))
            assert mini["status"] == "ok"
        receipt = result["receipt"]
        assert receipt["translation"]["mode"] == "resident" and not receipt["translation"]["weights_read_per_request"]
        assert receipt["translation"]["native_head_tokens"] == 0
        assert receipt["translation"]["translated_context_tokens"] == 9
        assert all(value > 0 for value in receipt["file_transport_bytes"].values())
        assert calls == [("mini", "/capture", list(range(9))), ("small", "/generate", list(range(10))),
                         ("small", "/generate", list(range(10))), ("mini", "/generate", list(range(10)))]
        saved = json.loads((tmp_path / "online-attempts" / ("a" * 32 + ".json")).read_text())
        assert saved == receipt
    finally:
        service.mapper.close()


def test_native_capture_accepts_single_prefix_and_generates_one_terminal_token(tmp_path, monkeypatch):
    service = online.NativeService.__new__(online.NativeService)
    service.maximum, service.stage, service.role = 1024, tmp_path, "mini"
    service.info = {"identity": {"world": 1}}
    service.metadata = {"deployment_sha256": "native"}
    def rpc(method, **kwargs):
        assert method == "inkling_embeddings"
        return [{"rank": 0, "sha256": "embedding"}]

    service.llm = NS(collective_rpc=rpc)
    calls = []

    def native(llm, ids, generation, **kwargs):
        calls.append((ids, generation, kwargs))
        return NS(request_id="r", outputs=[NS(token_ids=[42], text="fixture", finish_reason="length")])

    monkeypatch.setattr(pilot, "native_generate", native)
    monkeypatch.setattr(online, "verify_ranks", lambda *args: [{"bytes": 123}])
    body = {"deployment_sha256": "native", "input_ids": [1], "artifact": "a" * 64}
    service.request("/capture", body)
    assert calls[0][0] == [1] and calls[0][2]["capture"] is True
    result = service.request("/generate", {"deployment_sha256": "native", "input_ids": [1, 2]})
    assert result["token_ids"] == [42] and calls[1][1]["max_tokens"] == 1
    with pytest.raises(ValueError, match="deployment changed"):
        service.request("/generate", {"deployment_sha256": "wrong", "input_ids": [1, 2]})


def test_measured_summary_uses_observed_requests_and_has_no_ratio(tmp_path):
    plan = pilot.prepare_raw([{"id": "fixture", "input_ids": [7, 8, 9]}], kind="latency")
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan))
    with serving(DelayedFixture()) as url:
        args = NS(url=url, plan=plan_path, output=tmp_path / "measured", arms=["mapped", "native-small"])
        online.measure(args)
        with pytest.raises(ValueError, match="fresh"):
            online.measure(args)
    summary = json.loads((args.output / "summary.json").read_text())
    assert summary["attempts"] == summary["successful"] == 2 and summary["ratio"] is None
    assert summary["per_length_median_client_ttft_ms"]["mapped"]["3"] >= 100


def test_capacity_preflight_rejects_entire_plan_before_any_request(tmp_path, monkeypatch):
    plan = pilot.prepare_raw([{"id": "short", "input_ids": [1, 2]},
                              {"id": "long", "input_ids": [1, 2, 3, 4]}], kind="latency")
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    monkeypatch.setattr(online, "NativeClient", lambda url: NS(metadata={"max_model_len": 4}))
    monkeypatch.setattr(online, "first_token_request", lambda *args, **kwargs: pytest.fail("capacity failure must send no request"))
    output = tmp_path / "output"
    with pytest.raises(ValueError, match="room for one output"):
        online.measure(NS(url="unused", plan=path, output=output, arms=["mapped"]))
    assert not output.exists()
