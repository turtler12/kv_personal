"""CPU layout checks and a hardware test for the actual cross-process CUDA allocation."""

import json
import os
import subprocess
import sys

import pytest
import torch
from test_vllm_map import trained as trained

from kvt_vllm.inkling_cuda_arena import CudaBuffer, layout


def test_rank_regions_require_contiguous_slots():
    slots = {
        "source/0/0/cached_k": dict(offset=0, count=4),
        "source/0/0/cached_v": dict(offset=8, count=6),
        "target/0/0/cached_k": dict(offset=20, count=4),
        "embeddings": dict(offset=28, count=12),
    }
    assert layout(slots) == {"source/0": [0, 20], "target/0": [20, 28], "embeddings": [28, 52]}
    slots["source/0/0/cached_v"]["offset"] = 10
    with pytest.raises(ValueError, match="noncontiguous"):
        layout(slots)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA IPC requires a Linux CUDA device")
def test_cuda_ipc_two_process_roundtrip(tmp_path):
    device_uuid = str(torch.cuda.get_device_properties(0).uuid)
    buf = CudaBuffer(device_uuid, 1024 * 1024)
    try:
        buf.view.fill_(31)
        torch.cuda.synchronize()
        control = tmp_path / "handle.json"
        control.write_text(json.dumps(dict(device_uuid=device_uuid, size=buf.size, exported=buf.handle)))
        program = """
import json, sys, torch
from kvt_vllm.inkling_cuda_arena import CudaBuffer
buf = CudaBuffer(**json.load(open(sys.argv[1])))
try:
    assert torch.all(buf.view == 31).item()
    buf.view.add_(6)
finally:
    buf.close()
"""
        subprocess.run([sys.executable, "-c", program, str(control)], env=os.environ.copy(), check=True, timeout=90)
        assert (buf.view == 37).all().item()
    finally:
        buf.close()


def test_device_mapper_packs_all_six_states_like_reference(trained, tmp_path, monkeypatch):
    from types import SimpleNamespace

    from test_vllm_live import prepared
    from test_vllm_map import arguments

    from kvt_vllm import inkling_map as mapping
    from kvt_vllm.inkling_fixed_tail_device import DeviceMapper
    from kvt_vllm.inkling_training import STATES
    from scripts.inkling_ridge_apply import ResidentRidge

    # The on-device algorithm can operate on CPU views; CUDA handle lifetime has its own hardware test.
    directory, sources, _, arena = prepared(tmp_path, trained, length=9)
    _, _, kwargs = arguments(trained, length=9, head=2)
    expected, _ = mapping.translate(directory, sources, **kwargs)
    full = torch.frombuffer(arena.buffer, dtype=torch.bfloat16)
    arena.groups = layout(arena.slots)
    arena.buffers = {
        group: SimpleNamespace(view=full[lo // 2 : hi // 2], device=full.device)
        for group, (lo, hi) in arena.groups.items()
    }
    arena.local_buffer = lambda group: arena.buffers[group].view
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    with ResidentRidge(directory, kwargs["provenance"]) as resident:
        mapper = DeviceMapper(resident, arena, provenance=kwargs["provenance"], batch_rows=4)
        mapper.run_head("mapped", kwargs["heads"], 2)
    for left, right in zip(expected, arena.envelopes("target"), strict=True):
        for a, b in zip(left["snapshot"]["states"], right["snapshot"]["states"], strict=True):
            for key in STATES:
                torch.testing.assert_close(a["groups"][key], b["groups"][key], rtol=0, atol=0)


def test_early_source_layout_keeps_full_target():
    from kvt_vllm.inkling_fixed_tail_device import early_neighbors
    from kvt_vllm.inkling_live import _slots

    full = [{"type": "global" if i % 6 == 5 else "local"} for i in range(48)]
    assert early_neighbors(full, full, 47) == [23, 17]
    assert early_neighbors(full, full, 45) == [22, 21]
    shape = [dict(visit=i, heads=1, head_dim=2, hidden_size=8, kernel_size=4, window=10) for i in range(48)]
    entry = dict(identity={"world": 1}, signature=shape)
    slots, _ = _slots(dict(source_visit_limit=24, length=9, source=entry, target=entry))
    assert "source/0/23/cached_k" in slots and "source/0/24/cached_k" not in slots
    assert "target/0/47/cached_k" in slots
