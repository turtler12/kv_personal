from types import SimpleNamespace

import pytest
import torch

from kvt_vllm.inkling_hidden5_service import AuxiliaryService, Hidden5Mixin, HiddenCapture, Service, unpack_inputs
from kvt_vllm.inkling_transfer import digest, file_digest


def inputs(start, rows, width=8):
    base = torch.arange(start * width, (start + rows) * width).reshape(rows, width).bfloat16()
    return tuple(base + i * 100 for i in range(3))


def test_rank_zero_chunk_padding_one_token_tail_and_reused_buffers(tmp_path):
    full = HiddenCapture("u", 21, "ids", 8, 0, 8)
    full.append(torch.arange(21), inputs(0, 21), actual_tokens=21, sequence_length=21)
    expected = full.finish(tmp_path / "full", {})
    chunked = HiddenCapture("u", 21, "ids", 8, 0, 8)
    start = 0
    for count in (8, 8, 4, 1):
        padded = max(8, count)
        position = torch.cat((torch.arange(start, start + count), torch.zeros(padded - count, dtype=torch.long)))
        values = inputs(start, padded)
        chunked.append(position, values, actual_tokens=count, sequence_length=start + count)
        for value in values:
            value.zero_()  # Real native fused buffers can be reused immediately.
        start += count
    actual = chunked.finish(tmp_path / "chunks", {})
    assert actual["tensor_sha256"] == expected["tensor_sha256"]
    stored = torch.load(actual["path"], weights_only=True)
    assert stored["hidden"].shape == (21, 3, 8) and stored["hidden"].dtype == torch.bfloat16
    assert torch.equal(stored["positions"], torch.arange(21))
    assert actual["trace"][-1] == dict(start=20, stop=21, actual_tokens=1, scheduled_rows=8)


def test_other_ranks_validate_rows_but_export_nothing(tmp_path):
    capture = HiddenCapture("u", 2, "ids", 8, 7, 8)
    capture.append(torch.arange(2), inputs(0, 2), actual_tokens=2, sequence_length=2)
    assert capture.chunks == []
    result = capture.finish(tmp_path / "never-created", {})
    assert not result["exported"] and "path" not in result and not (tmp_path / "never-created").exists()


@pytest.mark.parametrize("bad", ["gap", "duplicate", "positions", "sharded-width", "dtype", "missing-stream"])
def test_rejects_nonoriginal_or_incomplete_hidden_input(bad):
    capture = HiddenCapture("u", 4, "ids", 8, 0, 8)
    capture.append(torch.arange(2), inputs(0, 2), actual_tokens=2, sequence_length=2)
    positions, streams, stop = torch.arange(2, 4), inputs(2, 2), 4
    if bad == "gap":
        stop = 5
    elif bad == "duplicate":
        stop = 2
    elif bad == "positions":
        positions = torch.tensor([2, 2])
    elif bad == "sharded-width":
        streams = tuple(t[:, :4] for t in streams)
    elif bad == "dtype":
        streams = tuple(t.float() for t in streams)
    else:
        streams = streams[:2]
    with pytest.raises(ValueError):
        capture.append(positions, streams, actual_tokens=2, sequence_length=stop)


def test_incomplete_capture_cannot_be_published(tmp_path):
    capture = HiddenCapture("u", 4, "ids", 8, 0, 8)
    capture.append(torch.arange(2), inputs(0, 2), actual_tokens=2, sequence_length=2)
    with pytest.raises(ValueError, match="omitted"):
        capture.finish(tmp_path, {})


def test_exact_native_argument_binding():
    positions, streams = torch.arange(2), inputs(0, 2)
    p, xs = unpack_inputs((positions, *streams, None, None, 0), {})
    assert p is positions and all(a is b for a, b in zip(xs, streams, strict=True))
    p, xs = unpack_inputs((), dict(positions=positions, x_q=streams[0], x_k=streams[1], x_v=streams[2]))
    assert p is positions and xs[0] is streams[0]
    with pytest.raises(ValueError, match="looped"):
        unpack_inputs((positions, *streams), dict(pass_idx=1))


@pytest.mark.parametrize("route,flag", [("/teacher-capture", False), ("/aux-capture", False), ("/quality", True)])
def test_unflagged_or_unrelated_routes_are_unchanged(monkeypatch, route, flag):
    service = object.__new__(Service)
    body = dict(capture_local_hidden=flag)
    result = object()
    calls = []
    monkeypatch.setattr(AuxiliaryService, "request", lambda self, r, b, e: calls.append((r, b, e)) or result)
    assert service.request(route, body, None) is result
    assert calls == [(route, body, None)]


def test_flagged_service_wraps_one_forward_and_returns_checked_rank_zero_ref(tmp_path, monkeypatch):
    service = object.__new__(Service)
    service.role, service.maximum = "small", 100
    service.metadata = dict(deployment_sha256="deployment")
    service.info = dict(identity=dict(world=8))
    path = tmp_path / "rank0.pt"
    path.write_bytes(b"verified native hidden")
    ids, calls, native = [1, 2], [], []

    def rpc(name, args=()):
        calls.append(name)
        if name == "inkling_hidden5_begin":
            return [dict(rank=r, width=8) for r in range(8)]
        assert name == "inkling_hidden5_end"
        return [
            dict(
                rank=r,
                exported=r == 0,
                input_ids_sha256=digest(ids),
                trace=[dict(start=0, stop=2)],
                **(dict(path=str(path), sha256=file_digest(path)) if r == 0 else {}),
            )
            for r in range(8)
        ]

    service.llm = SimpleNamespace(collective_rpc=rpc)
    monkeypatch.setattr(AuxiliaryService, "request", lambda self, r, b, e: native.append((r, b)) or dict(native=True))
    body = dict(capture_local_hidden=True, deployment_sha256="deployment", input_ids=ids, nonce="unique")
    result = service.request("/aux-capture", body, None)
    assert len(native) == 1 and "capture_local_hidden" not in native[0][1]
    assert body["capture_local_hidden"] is True
    assert calls == ["inkling_hidden5_begin", "inkling_hidden5_end"]
    assert result["local_hidden"]["rank"] == 0 and result["local_hidden"]["extra_model_forwards"] == 0


def test_abort_removes_temporary_hook():
    calls = []
    worker = SimpleNamespace(
        hidden5_capture=object(), hidden5_hook=SimpleNamespace(remove=lambda: calls.append("removed"))
    )
    Hidden5Mixin.inkling_hidden5_abort(worker)
    assert calls == ["removed"] and worker.hidden5_capture is None and worker.hidden5_hook is None
