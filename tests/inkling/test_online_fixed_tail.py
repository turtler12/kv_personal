from contextlib import ExitStack

import pytest
import torch
from test_vllm_map import arguments, envelope
from test_vllm_map import trained as trained
from test_vllm_online import serving, target_fixture

from kvt_vllm import inkling_online as online
from kvt_vllm.inkling_transfer import digest, save_rank, verify_ranks
from scripts.inkling_ridge_apply import ResidentRidge


@pytest.mark.parametrize("remote", [False, True])
def test_full_state_fixed_tail_and_native_opening_cross_actual_http(trained, tmp_path, remote):
    directory, sources, kwargs = arguments(trained, length=9)
    stage = tmp_path / ("remote" if remote else "small")
    service = online.MappedService.__new__(online.MappedService)
    service.root, service.provenance, service.maximum, service.batch_rows = tmp_path, kwargs["provenance"], 100, 2
    service.metadata = {"deployment_sha256": "map"}
    service.target_transport = "http-files" if remote else "shared"
    service.mapper = ResidentRidge(directory, service.provenance, device="cpu")
    (tmp_path / "mini").mkdir()
    (tmp_path / "small").mkdir()
    heads = envelope("small", kwargs["target_identity"]["world"], 2)

    class Mini:
        metadata = {"identity": sources[0]["identity"]}

        def request(self, route, body):
            assert route == "/capture" and body["input_ids"] == list(range(9))
            ranks = [
                save_rank(tmp_path / "mini", body["artifact"], e["snapshot"], e["identity"], e["prefix_sha256"])
                for e in sources
            ]
            torch.save(kwargs["embedding_bundle"], tmp_path / "mini" / (body["artifact"] + ".embeddings.pt"))
            return dict(rank_receipts=ranks)

    class Small:
        metadata = dict(role="small", identity=kwargs["target_identity"], signature=kwargs["target_signature"])

        def request(self, route, body):
            if route == "/head-capture":
                assert body["input_ids"] == [0, 1]
                ranks = [
                    save_rank(stage, body["artifact"], e["snapshot"], e["identity"], e["prefix_sha256"]) for e in heads
                ]
                return dict(rank_receipts=ranks, native_head_tokens=2)
            assert route == "/generate" and body["prefix_length"] == 9 and body["input_ids"] == list(range(14))
            ranks = verify_ranks(
                stage, body["artifact"], kwargs["target_identity"], 9, digest(list(range(9))), len(heads)
            )
            return dict(input_ids_sha256=digest(body["input_ids"]), token_ids=[42], load_receipts=ranks)

    service.mini, service.small = Mini(), Small()
    try:
        with ExitStack() as stack:
            if remote:
                receiver = target_fixture(stage, kwargs)
                receiver.metadata["role"] = "small"
                original, mocked = receiver.request, service.small.request
                receiver.request = lambda route, body: (
                    dict(mocked(route, body), deployment_sha256="target")
                    if route in {"/generate", "/head-capture"}
                    else original(route, body)
                )
                service.small = online.NativeClient(stack.enter_context(serving(receiver, streaming=False)))
            result = service.request(
                "/generate",
                dict(
                    input_ids=list(range(14)),
                    prefix_length=9,
                    native_head_tokens=2,
                    arm="mapped",
                    request_nonce="a" * 32,
                    deployment_sha256="map",
                ),
            )
        assert result["status"] == "ok", result.get("error")
        assert result["native_suffix_tokens"] == 5 and result["translation"]["native_head_tokens"] == 2
        assert result["translation"]["translated_context_tokens"] == 7
        assert len(result["terminal"]["load_receipts"]) == len(heads)
        if remote:
            assert result["native_opening_transport"]["downloaded_file_bytes"] > 0
            assert result["target_transport"]["uploaded_file_bytes"] > 0
            assert all("embeddings" not in f["name"] for f in result["native_opening_transport"]["files"])
    finally:
        service.mapper.close()


def test_deferred_terminal_hook_keeps_start_before_native_opening(trained, tmp_path, monkeypatch):
    from types import SimpleNamespace

    _, _, kwargs = arguments(trained, length=9)
    service = target_fixture(tmp_path / "receiver", kwargs)
    service.metadata["prefill_clock_batch_tokens"] = 4
    service.role = "small"
    nonce, artifact = "a" * 32, "b" * 64
    heads = envelope("small", kwargs["target_identity"]["world"], 2)
    calls = []

    def rpc(method, *, args):
        calls.append(method)
        if method == "inkling_arm_prefill_clock":
            assert args == (nonce, 5, 2)
            return []
        assert method == "inkling_read_prefill_clock"
        state = service.prefill_attempts[nonce]
        return [dict(rank=i, nonce=nonce, domain="clock", supported=True, **state["plan"],
                     calls=2, timestamped_projection=2, has_logits=i == 0,
                     logits_ready_ns=state["start_ns"] + 1_000_000_000)
                for i in range(len(heads))]

    def generate(_llm, ids, _config, *, capture=False, transfer=None):
        if capture:
            assert not calls, "opening must precede terminal projection hook"
            for item in heads:
                save_rank(service.stage, artifact, item["snapshot"], item["identity"], item["prefix_sha256"])
        else:
            assert calls == ["inkling_arm_prefill_clock"]
        return SimpleNamespace(request_id="fake", outputs=[
            SimpleNamespace(token_ids=[42], text="answer", finish_reason="length")])

    service.llm = SimpleNamespace(collective_rpc=rpc)
    monkeypatch.setattr(online, "clock_domain", lambda: "clock")
    monkeypatch.setattr(online.pilot, "native_generate", generate)
    monkeypatch.setattr(online, "wait_capture_receipts", lambda *args: None)
    started = service.request("/prefill-start", dict(request_nonce=nonce, computed_prompt_tokens=5,
        expected_projection_calls=2, defer_hook=True, deployment_sha256="target"))
    assert not calls and started["deferred_hook"]
    service.request("/head-capture", dict(input_ids=[0, 1], artifact=artifact, deployment_sha256="target"))
    result = service.request("/generate", dict(input_ids=list(range(5)), request_nonce=nonce,
        deployment_sha256="target"))
    assert service.prefill_attempts[nonce]["start_ns"] == started["start_ns"]
    assert result["prefill_to_logits_ms"] == 1000
    assert calls == ["inkling_arm_prefill_clock", "inkling_read_prefill_clock"]
