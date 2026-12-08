"""CPU tests of source-derived page gather/scatter; NOT a GPU/backend test.

Fixtures are raw BF16 buffers matching pinned vLLM source, with explicit
request block tables. They do not simulate model kernels or scheduler behavior.
Set INKLING_VLLM_SOURCE_ROOT to a copied pinned vllm/ directory to additionally
verify the actual source fingerprints without importing CUDA/vLLM.
"""

import copy
import os
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from kvt_vllm.inkling_worker import (
    VERSION,
    InklingWorkerState,
    VisitBuffers,
    tables_from_groups,
    verify_source,
)


def buffers(*, empty=False, world=8):
    heads, hidden, dim = (1 if world == 8 else 2), 16, 4
    per_head = hidden // heads
    streams = ((0, dim), (dim, dim), (2 * dim, per_head), (2 * dim + per_head, per_head))
    result = []
    for logical, physical, repeat, window in [(0, 0, 0, 4), (1, 1, 0, None), (2, 0, 1, 4)]:
        suffix = f".pass{repeat}" if repeat else ""
        kv = (torch.arange(6 * heads * 4 * 2 * dim).reshape(6, heads, 4, 2 * dim) % 97).bfloat16()
        conv = (torch.arange(6 * heads * 8 * 64).reshape(6, heads, 8, 64) % 79).bfloat16()
        if empty:
            kv.fill_(-3)
            conv.fill_(-3)
        result.append(VisitBuffers(logical, physical, repeat, f"model.layers.{physical}.attn{suffix}",
                                   f"model.layers.{physical}.conv_state{suffix}", kv, conv,
                                   dim, hidden, window, 4, streams))
    return result


def tables(visits, *, target=False):
    return {name: torch.tensor([4, 2, 3] if target else [2, 3, 4], dtype=torch.int32)
            for v in visits for name in (v.attention_name, v.convolution_name)}


@pytest.mark.parametrize("length", [1, 3, 4, 5, 9])
@pytest.mark.parametrize("world", [1, 8])
def test_persistent_six_state_roundtrip_into_different_pages(length, world, tmp_path):
    source = InklingWorkerState(buffers(world=world), rank=0, world=world)
    target = InklingWorkerState(buffers(empty=True, world=world), rank=0, world=world)
    original = source.export_request(tables(source.visits), length, request_id="source")
    path = tmp_path / "rank0.pt"
    torch.save(original, path)
    snapshot = torch.load(path, weights_only=True)
    target.restore_request(snapshot, tables(target.visits, target=True))
    restored = target.export_request(tables(target.visits, target=True), length, request_id="target")
    for index, (state, replay) in enumerate(zip(original["states"], restored["states"], strict=True)):
        assert state["kv_start"] == replay["kv_start"] == (0 if index == 1 else max(0, length - 3))
        assert state["conv_start"] == replay["conv_start"] == max(0, length - 3)
        assert len(state["groups"]) == 6
        for key, value in state["groups"].items():
            torch.testing.assert_close(value, replay["groups"][key], rtol=0, atol=0)
        # Full hidden-width conv replicas are present even at TP8.
        assert state["groups"]["conv_attn"].shape == (min(length, 3), 16)
    # Neither unused stream padding nor the null block may be overwritten.
    assert bool((target.visits[0].conv[..., 40:] == -3).all()) if world == 8 else True
    assert bool((target.visits[0].conv[0] == -3).all())
    assert bool((target.visits[0].kv[0] == -3).all())


def test_expanded_physical_conv_page_and_evicted_old_blocks():
    source = InklingWorkerState(buffers(), rank=7, world=8)
    block_tables = tables(source.visits)
    # Local attention needs positions 6..8; block zero is already evicted.
    block_tables[source.visits[0].attention_name][0] = 0
    exported = source.export_request(block_tables, 9, request_id="retained")
    conv = source.visits[0].conv
    expected = torch.stack((conv[2, :, 6, :4], conv[2, :, 7, :4], conv[3, :, 0, :4])).flatten(1)
    torch.testing.assert_close(exported["states"][0]["groups"]["conv_k"], expected)
    # Losing a retained page fails; zero is never accepted as allocated storage.
    block_tables[source.visits[0].attention_name][1] = 0
    with pytest.raises(ValueError, match="evicted/unallocated"):
        source.export_request(block_tables, 9, request_id="lost")


def test_prevalidation_rejects_bad_last_visit_before_any_write():
    source = InklingWorkerState(buffers(), rank=0, world=8)
    target = InklingWorkerState(buffers(empty=True), rank=0, world=8)
    snapshot = source.export_request(tables(source.visits), 9, request_id="a")
    snapshot["states"][-1]["groups"]["conv_mlp"][0, 0] = float("nan")
    with pytest.raises(ValueError, match="invalid conv_mlp"):
        target.restore_request(snapshot, tables(target.visits))
    assert all(bool((v.kv == -3).all()) and bool((v.conv == -3).all()) for v in target.visits)


def test_tp_ownership_and_position_metadata_rejected():
    source = InklingWorkerState(buffers(), rank=0, world=8)
    snapshot = source.export_request(tables(source.visits), 5, request_id="a")
    wrong_rank = InklingWorkerState(buffers(empty=True), rank=1, world=8)
    with pytest.raises(ValueError, match="TP ownership"):
        wrong_rank.restore_request(snapshot, tables(wrong_rank.visits))
    damaged = copy.deepcopy(snapshot)
    damaged["states"][0]["conv_start"] = 0
    with pytest.raises(ValueError, match="position metadata"):
        source.restore_request(damaged, tables(source.visits))


def test_source_guard_and_invalid_cache_geometry():
    with pytest.raises(ValueError, match="requires pinned"):
        verify_source("/not/read", "other-build")
    visits = buffers()
    visits[0] = replace(visits[0], conv=visits[0].conv.float())
    with pytest.raises(ValueError, match="BF16"):
        InklingWorkerState(visits, rank=0, world=8)
    visits = buffers()
    visits[1] = replace(visits[1], attention_name=visits[0].attention_name)
    with pytest.raises(ValueError, match="alias"):
        InklingWorkerState(visits, rank=0, world=8)


def test_pinned_group_api_expands_all_owners():
    config = SimpleNamespace(kv_cache_groups=[SimpleNamespace(kv_cache_specs={"kv0": object(), "kv1": object()}),
                                             SimpleNamespace(kv_cache_specs={"conv0": object()})])
    expanded = tables_from_groups(config, ([2, 3], [4]))
    assert expanded["kv0"].tolist() == expanded["kv1"].tolist() == [2, 3]
    assert expanded["conv0"].tolist() == [4]
    with pytest.raises(ValueError, match="missing request cache groups"):
        tables_from_groups(config, ([2],))


def test_actual_pilot_source_fingerprints_when_available():
    root = os.environ.get("INKLING_VLLM_SOURCE_ROOT")
    if root is None:
        pytest.skip("source fingerprint test needs an explicitly supplied pinned source tree")
    verify_source(root, VERSION)


@pytest.mark.parametrize('module,name,valid', [
    ('vllm.models.inkling2.nvidia.model', 'Inkling2ForConditionalGeneration', True),
    ('vllm.models.inkling2.nvidia.loop', 'Inkling2LoopForConditionalGeneration', True),
    ('vllm.models.inkling2.nvidia.loop', 'UnknownModel', False),
    ('other_runtime', 'Inkling2LoopForConditionalGeneration', False),
])
def test_from_model_accepts_both_pinned_checkpoint_classes(monkeypatch, module, name, valid):
    import sys

    from kvt_vllm import inkling_worker as worker

    distribution = SimpleNamespace(version=VERSION, locate_file=lambda path: path)
    monkeypatch.setattr(worker.importlib.metadata, 'distribution', lambda name: distribution)
    monkeypatch.setattr(worker, 'verify_source', lambda *args: None)
    monkeypatch.setitem(sys.modules, 'vllm.distributed', SimpleNamespace(
        get_tensor_model_parallel_rank=lambda: 0, get_tensor_model_parallel_world_size=lambda: 1))
    monkeypatch.setattr(worker, 'InklingWorkerState', lambda visits, **kwargs: (visits, kwargs))
    model = type(name, (), {'__module__': module})()
    model.text_config = SimpleNamespace(loop_share_cache=False)
    model.model = SimpleNamespace(layers=[])
    if valid:
        assert worker.from_model(model) == ([], {'rank': 0, 'world': 1})
    else:
        with pytest.raises(ValueError, match='expected pinned NVIDIA'):
            worker.from_model(model)
