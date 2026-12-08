"""CPU-only HTTP timing and real trained-map tests, never model speed results."""

import json
import threading
import time
from contextlib import ExitStack, contextmanager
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
    assert result["client_ttft_ms"] >= result["server_elapsed_to_first_token_ms"] >= 100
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


@pytest.mark.parametrize("target_http", [False, True])
def test_online_real_resident_map_unique_artifacts_and_same_layout_controls(trained, tmp_path, target_http):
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
    target_stage = tmp_path / ("remote-small" if target_http else "small")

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
            ranks = verify_ranks(target_stage, body["artifact"], target_identity, 9,
                                 digest(list(range(9))), target_identity["world"]) if "artifact" in body else None
            return {"input_ids_sha256": digest(body["input_ids"]), "token_ids": [42], "text": "small",
                    "load_receipts": ranks}

    service.mini, service.small = Mini(), Small()
    body = dict(request_body(), input_ids=list(range(10)))
    try:
        with ExitStack() as stack:
            if target_http:
                receiver = target_fixture(target_stage, kwargs)
                target_request, native_request = receiver.request, service.small.request
                receiver.request = lambda route, payload: (dict(native_request(route, payload), deployment_sha256="target")
                                                            if route == "/generate" else target_request(route, payload))
                service.small = online.NativeClient(stack.enter_context(serving(receiver, streaming=False)))
                service.target_transport = "http-files"
            url = stack.enter_context(serving(service))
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
        assert all(receipt[key] == value for key, value in saved.items())
        assert receipt["server_elapsed_to_first_token_ms"] >= saved["pipeline_wall_seconds"] * 1000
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
    monkeypatch.setattr(online, "wait_capture_receipts", lambda *args: None)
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
    assert len(summary["paired_same_deployment_client_ttft"]) == 1
    assert summary["pure_engine_prefill_ms"] is None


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


def export_service(directory, *, delay=0):
    service = online.NativeService.__new__(online.NativeService)
    service.stage, service.role = directory, "mini"
    service.info = {"identity": {"world": 1}}
    service.metadata = {"deployment_sha256": "export", "identity": service.info["identity"]}
    artifact = "d" * 64
    directory.mkdir()
    for suffix, data in (("rank0.pt", bytes(range(256)) * 4096), ("rank0.json", b'{"fixture":true}'),
                         ("embeddings.pt", bytes(range(128)) * 4096)):
        (directory / (artifact + "." + suffix)).write_bytes(data)
    original = service.artifact_response

    def delayed(route):
        time.sleep(delay)
        return original(route)

    service.artifact_response = delayed
    return service, artifact


def test_actual_source_bytes_and_transport_delay_remain_inside_client_ttft(tmp_path):
    source, artifact = export_service(tmp_path / "donor", delay=.04)
    with serving(source, streaming=False) as donor_url:
        client = online.NativeClient(donor_url)

        class Pipeline(DelayedFixture):
            def request(self, route, body):
                transfer = client.pull_source(artifact, tmp_path / "receiver")
                result = super().request(route, body)
                result["source_transport"] = transfer
                return result

        with serving(Pipeline()) as url:
            result = online.first_token_request(url, request_body())
    assert result["status"] == "ok" and result["client_ttft_ms"] >= 220
    transfer = result["receipt"]["source_transport"]
    assert transfer["downloaded_file_bytes"] == sum(p.stat().st_size for p in (tmp_path / "donor").iterdir())
    assert transfer["encrypted_wire_bytes"] is None and transfer["compression"] == "none"
    for entry in transfer["files"]:
        assert (tmp_path / "receiver" / entry["name"]).read_bytes() == (tmp_path / "donor" / entry["name"]).read_bytes()
    assert not list((tmp_path / "receiver").glob("*.partial"))


def test_remote_manifest_cannot_write_unexpected_paths(tmp_path):
    source, artifact = export_service(tmp_path / "donor")
    with serving(source, streaming=False) as url:
        client = online.NativeClient(url)
        manifest = source.export_manifest(artifact)
        manifest["files"][0]["name"] = "../escape"
        client.request = lambda *args, **kwargs: manifest
        with pytest.raises(ValueError, match="unexpected paths"):
            client.pull_source(artifact, tmp_path / "incoming")
    assert not (tmp_path / "escape").exists()


def test_transferred_same_size_corruption_is_rejected(tmp_path):
    source, artifact = export_service(tmp_path / "donor")
    original = source.artifact_response

    def changed(route):
        path, entry = original(route)
        path.write_bytes(b"x" * entry["bytes"])
        return path, entry

    source.artifact_response = changed
    with serving(source, streaming=False) as url:
        client = online.NativeClient(url)
        with pytest.raises(ValueError, match="digest/length differs"):
            client.pull_source(artifact, tmp_path / "incoming")
    assert not (tmp_path / "incoming" / (artifact + ".rank0.pt")).exists()


def target_fixture(tmp_path, kwargs):
    service = online.NativeService.__new__(online.NativeService)
    service.maximum, service.stage, service.role = 1024, tmp_path, "small"
    tmp_path.mkdir()
    service.info = {"identity": kwargs["target_identity"], "signature": kwargs["target_signature"]}
    service.metadata = {"deployment_sha256": "target", **service.info}
    return service


def test_actual_target_rank_upload_is_verified_before_publish_and_inside_clock(trained, tmp_path):
    directory, sources, kwargs = arguments(trained, length=9)
    envelopes, _ = online.translate(directory, sources, **kwargs)
    artifact = "e" * 64
    saved = online.save_translated(tmp_path / "mapped", artifact, envelopes)
    target = target_fixture(tmp_path / "target", kwargs)
    original = target.receive_file

    def delayed(*args):
        time.sleep(.01)
        return original(*args)

    target.receive_file = delayed
    with serving(target, streaming=False) as target_url:
        client = online.NativeClient(target_url)

        class Pipeline(DelayedFixture):
            def request(self, route, body):
                transfer = client.push_target(artifact, tmp_path / "mapped", list(range(10)), saved["rank_receipts"])
                result = super().request(route, body)
                result["target_transport"] = transfer
                return result

        with serving(Pipeline()) as url:
            result = online.first_token_request(url, request_body())
    assert result["status"] == "ok", result
    transfer = result["receipt"]["target_transport"]
    assert result["client_ttft_ms"] >= 100 + 10 * len(transfer["files"])
    assert transfer["uploaded_file_bytes"] == sum(e["bytes"] for e in transfer["files"])
    assert transfer["encrypted_wire_bytes"] is None
    assert all("embeddings" not in e["name"] for e in transfer["files"])
    assert verify_ranks(target.stage, artifact, kwargs["target_identity"], 9, digest(list(range(9))),
                        kwargs["target_identity"]["world"]) == saved["rank_receipts"]
    assert not target.pending


def test_target_rejects_changed_payload_and_never_publishes(trained, tmp_path):
    directory, sources, kwargs = arguments(trained, length=9)
    envelopes, _ = online.translate(directory, sources, **kwargs)
    artifact = "f" * 64
    saved = online.save_translated(tmp_path / "mapped", artifact, envelopes)
    target = target_fixture(tmp_path / "target", kwargs)
    path = tmp_path / "mapped" / (artifact + ".rank0.pt")
    path.write_bytes(b"x" * path.stat().st_size)
    with serving(target, streaming=False) as url:
        with pytest.raises(ValueError, match="upload hash differs"):
            online.NativeClient(url).push_target(artifact, tmp_path / "mapped", list(range(10)), saved["rank_receipts"])
    assert not list(target.stage.glob(artifact + ".rank*"))


def test_engine_timestamps_are_not_kernel_prefill():
    output = NS(metrics=NS(arrival_time=1.0, first_scheduled_time=1.2, first_token_time=1.7, finished_time=1.8))
    timing = online.engine_timing(output, .9)
    assert timing["engine_arrival_to_first_token_ms"] == pytest.approx(700)
    assert timing["native_generate_call_wall_seconds"] == .9
    assert timing["pure_engine_prefill_ms"] is None
    assert online.engine_timing(NS(), .1)["engine_arrival_to_first_token_ms"] is None


def test_overnight_manual_time_boundary_and_exact_lengths():
    from datetime import timedelta
    with pytest.raises(ValueError, match="manual-only"):
        online.validate_window_run("overnight", now=online.OVERNIGHT_NOT_BEFORE - timedelta(seconds=1))
    assert online.validate_window_run("overnight", now=online.OVERNIGHT_NOT_BEFORE) == 1048576
    assert online.validate_window_run("daytime") == 262145
    for length in (524288, 1048575):
        ids = [7] * length
        plan = pilot.prepare_raw([{"id": "long", "input_ids": ids}], kind="latency", window="overnight")
        assert plan["window"] == "overnight" and plan["items"][0]["boundary"]["input_ids"] == ids
        assert plan["items"][0]["prefix_length"] == length - 1
    for length in (1024, 524287, 1048576):
        with pytest.raises(ValueError):
            pilot.prepare_raw([{"id": "wrong", "input_ids": [7] * length}], kind="latency", window="overnight")


def test_profile_gate_rejects_official_or_cpu_request_before_capture(tmp_path):
    service = online.MappedService.__new__(online.MappedService)
    service.maximum, service.metadata = 1024, {"deployment_sha256": "deployment"}
    service.profile_next_smoke, service.mapper = True, NS(device=torch.device("cpu"))
    service.root = tmp_path
    for smoke in (False, True):
        with pytest.raises(ValueError, match="short explicit nonpublic"):
            service.request("/generate", dict(request_body(), infrastructure_smoke=smoke))
    assert not (tmp_path / "online-attempts").exists()


@pytest.mark.parametrize("domain_matches", [True, False])
@pytest.mark.parametrize("tokens,chunks", [(2, 1), (9, 3)])
def test_native_prefill_clock_handshake_and_missing_domain(trained, tmp_path, monkeypatch, domain_matches, tokens, chunks):
    _, _, kwargs = arguments(trained, length=9)
    service = target_fixture(tmp_path / "target", kwargs)
    nonce = "a" * 32
    calls = []
    world = kwargs["target_identity"]["world"]
    service.metadata["prefill_clock_batch_tokens"] = 4
    plan = online.projection_plan(tokens, 4)
    monkeypatch.setattr(online, "clock_domain", lambda: "fixture-clock")

    def rpc(method, *, args):
        calls.append(method)
        base = [{"rank": rank, "nonce": nonce, "domain": "fixture-clock", "supported": True} for rank in range(world)]
        if method == "inkling_arm_prefill_clock":
            assert args == (nonce, tokens, chunks)
            return base
        assert method == "inkling_read_prefill_clock"
        assert args == (nonce,)
        return [{**r, **plan, "domain": "fixture-clock" if domain_matches else "different-boot", "calls": chunks,
                 "timestamped_projection": chunks,
                 "has_logits": r["rank"] == 0, "logits_ready_ns": service.prefill_attempts[nonce]["start_ns"] + 125000000}
                for r in base]

    service.llm = NS(collective_rpc=rpc)
    monkeypatch.setattr(pilot, "native_generate", lambda *a, **k: NS(request_id="fixture", outputs=[
        NS(token_ids=[42], text="fixture", finish_reason="length")]))
    arm_body = {"request_nonce": nonce, "deployment_sha256": "target",
                "computed_prompt_tokens": tokens, "expected_projection_calls": chunks}
    arm = service.request("/prefill-start", arm_body)
    assert arm["start_ns"] > 0 and arm["arm_records"][0]["supported"]
    result = service.request("/generate", {"request_nonce": nonce, "deployment_sha256": "target", "input_ids": list(range(tokens))})
    assert calls == ["inkling_arm_prefill_clock", "inkling_read_prefill_clock"]
    assert result["prefill_to_logits_ms"] == (125 if domain_matches else None)
    assert result["timing"]["pure_engine_prefill_ms"] is None
    with pytest.raises(ValueError, match="already used"):
        service.request("/prefill-start", arm_body)


def test_prefill_rpc_failure_remains_explicitly_missing(tmp_path, monkeypatch):
    service = online.NativeService.__new__(online.NativeService)
    service.info, service.metadata = {"identity": {"world": 1}}, {"deployment_sha256": "fixture", "prefill_clock_batch_tokens": 4}
    service.maximum = 1024
    monkeypatch.setattr(online, "clock_domain", lambda: "fixture-clock")

    def unsupported(*args, **kwargs):
        raise AttributeError("fixture has no CUDA timing hook")

    service.llm = NS(collective_rpc=unsupported)
    nonce = "b" * 32
    service.start_prefill(nonce, 2, 1)
    result = service.finish_prefill(nonce)
    assert result["prefill_to_logits_ms"] is None
    assert result["reason"] == "prefill RPC unsupported or failed"
    assert "no CUDA timing hook" in result["clock"]["arm_error"]


@pytest.mark.parametrize("artifact,armed_tokens", [(None, 9), ("c" * 64, 10)])
def test_generate_rejects_mismatched_armed_token_work_before_forward(tmp_path, monkeypatch, artifact, armed_tokens):
    service = online.NativeService.__new__(online.NativeService)
    service.maximum, service.metadata = 1024, {"deployment_sha256": "fixture", "prefill_clock_batch_tokens": 4}
    service.llm = NS(collective_rpc=lambda *_args, **_kwargs: [])
    nonce = "d" * 32
    plan = online.projection_plan(armed_tokens, 4)
    service.start_prefill(nonce, armed_tokens, plan["expected_projection_calls"])
    monkeypatch.setattr(pilot, "native_generate", lambda *_a, **_k: pytest.fail("mismatched request reached model"))
    body = {"request_nonce": nonce, "deployment_sha256": "fixture", "input_ids": list(range(10))}
    if artifact:
        body["artifact"] = artifact
    with pytest.raises(ValueError, match="differs from armed"):
        service.request("/generate", body)


@pytest.mark.parametrize("arm,tokens,chunks", [("native-mini", 10, 3), ("native-small", 10, 3), ("mapped", 1, 1)])
def test_coordinator_sends_native_vs_mapped_projection_contract(tmp_path, arm, tokens, chunks):
    calls = []

    class Client:
        metadata = {"prefill_clock_protocol": 2, "prefill_clock_batch_tokens": 4}

        def request(self, route, body):
            calls.append((route, body))
            if route == "/prefill-start":
                return {"armed": True}
            if route == "/capture":
                raise RuntimeError("fixture stops before any capture or translation")
            return {"input_ids_sha256": digest(body["input_ids"]), "token_ids": [42]}

    service = online.MappedService.__new__(online.MappedService)
    service.root, service.maximum, service.metadata = tmp_path, 1024, {"deployment_sha256": "deployment"}
    service.mini = service.small = Client()
    result = service.request("/generate", dict(request_body(), arm=arm, input_ids=list(range(10))))
    assert calls[0] == ("/prefill-start", {"request_nonce": "a" * 32,
                                         "computed_prompt_tokens": tokens, "expected_projection_calls": chunks})
    assert result["prefill_start"] == {"armed": True}
    assert result["status"] == ("error" if arm == "mapped" else "ok")


def test_old_terminal_clock_protocol_is_not_reinterpreted(tmp_path):
    def request(route, body):
        assert route == "/generate"
        return {"input_ids_sha256": digest(body["input_ids"]), "token_ids": [42]}

    service = online.MappedService.__new__(online.MappedService)
    service.root, service.maximum, service.metadata = tmp_path, 1024, {"deployment_sha256": "deployment"}
    service.small = NS(metadata={"prefill_clock_protocol": 1}, request=request)
    result = service.request("/generate", dict(request_body(), arm="native-small"))
    assert result["status"] == "ok" and result["prefill_start"]["supported"] is False
    assert result["terminal"]["prefill_to_logits_ms"] is None
