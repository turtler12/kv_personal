import io
import json
import struct
from types import SimpleNamespace as NS

import pytest
import torch
from test_vllm_map import identity, worker

from kvt_vllm import inkling_compact_wan_timing as wan
from kvt_vllm import inkling_compact_wire as wire
from kvt_vllm.inkling_compact_shared import PooledArena, pool_native_cache

NONCE = "a" * 32


def make_arena(path, *, complete=False):
    bridge, _ = worker(0, 2, mini=True)
    arena = PooledArena.create(path, identity("mini", 2), bridge._signature(), list(range(9)), [[0, 4], [4, 8]])
    if complete:
        for rank in range(2):
            bridge, tables = worker(rank, 2, mini=True)
            pool_native_cache(bridge, tables, arena, "actual-native-request")
        arena.claim("embeddings")
        arena.tensor("embeddings").copy_(torch.arange(32).reshape(2, 16).float())
        arena.publish("embeddings", 0, wan.digest([NONCE, "pooled-mini"]))
    return arena


def frame(source, nonce=NONCE):
    output = io.BytesIO()
    output.write(wire.encoded_header(source, nonce, "deployment-pin"))
    wire.write_payload(source, output)
    return output.getvalue()


def test_cross_filesystem_frame_is_bitwise_equal_and_preserves_donor_proofs(tmp_path):
    source = make_arena(tmp_path / "donor/local/path", complete=True)
    target = make_arena(tmp_path / "receiver/different/path")
    original_generation = target.config["generation"]
    payload = frame(source)
    class Fragmented(io.BytesIO):
        def read(self, n=-1):
            return super().read(min(n, 17) if n >= 0 else n)
    result = wire.receive_frame(Fragmented(payload), target, nonce=NONCE,
                                deployment="deployment-pin", content_length=len(payload))
    assert target.config["generation"] != original_generation
    assert target.config == source.config
    assert result["received_body_bytes"] == len(payload)
    assert result["pooled_tensor_bytes"] == source.config["bytes"]
    for key in source.slots:
        assert torch.equal(source.tensor(key), target.tensor(key))
    for rank in range(2):
        assert source.ready("source", rank) == target.ready("source", rank)
    assert source.ready("embeddings") == target.ready("embeddings")
    target.verified(source.config["identity"], worker(0, 2, mini=True)[0]._signature(), list(range(9)), [[0, 4], [4, 8]])
    assert not list(target.directory.glob("*.pt"))
    source.close()
    target.close()


@pytest.mark.parametrize("failure", ["truncated", "corrupt", "nonce", "deployment", "trailing", "header-size"])
def test_bad_wire_never_publishes_completed_features(tmp_path, failure):
    source = make_arena(tmp_path / "donor", complete=True)
    target = make_arena(tmp_path / "receiver")
    payload = frame(source)
    expected_length = len(payload)
    nonce, deployment = NONCE, "deployment-pin"
    if failure == "truncated":
        payload = payload[:-1]
    elif failure == "corrupt":
        payload = payload[:-1] + bytes([payload[-1] ^ 1])
    elif failure == "nonce":
        nonce = "b" * 32
    elif failure == "deployment":
        deployment = "different"
    elif failure == "trailing":
        payload += b"extra"
    else:
        payload = struct.pack("!Q", wire.MAX_HEADER + 1) + payload[8:]
    with pytest.raises((ValueError, json.JSONDecodeError)):
        wire.receive_frame(io.BytesIO(payload), target, nonce=nonce, deployment=deployment, content_length=expected_length)
    assert not list(target.directory.glob("*.ready.json"))
    source.close()
    target.close()


def test_wire_rejects_prompt_and_capture_receipt_mismatch(tmp_path):
    source = make_arena(tmp_path / "donor", complete=True)
    payload = frame(source)
    target = make_arena(tmp_path / "receiver")
    target.config["prefix_sha256"] = "wrong-prompt"
    with pytest.raises(ValueError, match="positions"):
        wire.receive_frame(io.BytesIO(payload), target, nonce=NONCE, deployment="deployment-pin", content_length=len(payload))
    target.close()
    target = make_arena(tmp_path / "receiver2")
    n = struct.unpack("!Q", payload[:8])[0]
    header = json.loads(payload[8:8+n])
    header["rank_receipts"][0]["request_id"] = "different-request"
    encoded = json.dumps(header).encode()
    changed = struct.pack("!Q", len(encoded)) + encoded + payload[8+n:]
    with pytest.raises(ValueError, match="different requests"):
        wire.receive_frame(io.BytesIO(changed), target, nonce=NONCE, deployment="deployment-pin", content_length=len(changed))
    assert not list(target.directory.glob("*.ready.json"))
    source.close()
    target.close()


def test_remote_capture_counts_actual_control_and_binary_body_bytes(tmp_path, monkeypatch):
    source = make_arena(tmp_path / "donor", complete=True)
    target = make_arena(tmp_path / "receiver")
    raw = frame(source)
    capture = dict(artifact=wan.digest([NONCE, "pooled-mini"]), rank_receipts=[source.ready("source", r) for r in range(2)],
                   shared_bytes=source.config["bytes"])
    client = object.__new__(wan.RemoteMini)
    client.url = "http://127.0.0.1:19001"
    client.metadata = {"deployment_sha256": "deployment-pin"}
    client.last_exchange = dict(request_body_bytes=23, response_body_bytes=41)
    calls = []
    def call(route, body):
        calls.append((route, body))
        return capture
    client.call = call
    response_headers = {"Content-Length": str(len(raw))}
    class Headers(dict):
        def get_content_type(self):
            return "application/octet-stream"
    class Response(io.BytesIO):
        headers = Headers(response_headers)
    sent = []
    def open_request(request, **_):
        sent.append(request.data)
        return Response(raw)
    monkeypatch.setattr(wan.urllib.request, "urlopen", open_request)
    result = client.capture_into(dict(nonce=NONCE, input_ids=list(range(9)), probe=None), target)
    assert calls[0][0] == "/capture" and calls[0][1]["bins"] == target.config["bins"]
    transport = result["transport"]
    assert transport["total_timed_http_response_body_bytes"] == 41 + len(raw)
    assert transport["total_timed_http_request_body_bytes"] == 23 + len(sent[0])
    assert transport["encrypted_tcp_bytes"] is None
    source.close()
    target.close()


def test_wan_preflight_requires_distinct_hosts_tp8_and_receiver_local_store(monkeypatch):
    monkeypatch.setattr(wan.os, "uname", lambda: NS(nodename="receiver-host"))
    monkeypatch.setattr(wan, "implementation_sha", lambda: "wan-pin")
    monkeypatch.setattr(wan.fast, "implementation_sha", lambda: "fast-pin")
    donor = NS(metadata=dict(hostname="donor-host", identity={"world": 8}, scope=wan.SCOPE, implementation_sha256="wan-pin"))
    target = NS(metadata=dict(hostname="receiver-host", identity={"world": 8}, scope=wan.fast.SCOPE,
                              implementation_sha256="fast-pin", directory="/dev/shm/receiver"))
    args = NS(directory="/dev/shm/receiver", mini_port=19001, small_port=19002, link_description="dedicated SSH forward between leased hosts")
    wan.preflight(donor, target, args)
    donor.metadata["hostname"] = "receiver-host"
    with pytest.raises(ValueError, match="distinct"):
        wan.preflight(donor, target, args)


def test_dedicated_tcp_delta_rejects_changed_connection_and_decreased_counts():
    before = dict(pid=123, bytes_sent=100, bytes_received=200)
    after = dict(pid=123, bytes_sent=123, bytes_received=1234)
    result = wan.counter_delta(before, after)
    assert result["sent"] == 23 and result["received"] == 1034
    with pytest.raises(ValueError, match="changed"):
        wan.counter_delta(before, {**after, "pid": 124})
    with pytest.raises(ValueError, match="decreased"):
        wan.counter_delta(before, {**after, "bytes_received": 0})
