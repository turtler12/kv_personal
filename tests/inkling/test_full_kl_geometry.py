"""CPU recovery proofs; these fixtures do not claim real model parity."""

import contextlib
import copy
import importlib.util
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

from kvt_vllm.inkling_full_kl_geometry import BOUNDARIES, LOADED_CHUNKS, NATIVE_CHUNKS, PROTOCOL
from scripts.inkling_full_kl_geometry_run import geometry_command


def load_module(monkeypatch, name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


def test_geometry_keeps_all64_and_unchanged_tolerance():
    assert [x["count"] for x in NATIVE_CHUNKS] == [1024, 1024, 1024, 1023, 65]
    assert LOADED_CHUNKS == [dict(start=4095, stop=4160, count=65)]
    assert PROTOCOL["all64_causal_positions"] == list(range(4095, 4159))
    assert PROTOCOL["geometry_matched_kl_limit"] == PROTOCOL["original_native_kl_limit"] == 1e-5


def test_scheduler_really_caps_native_at_boundary_and_keeps_restore_suffix(monkeypatch):
    class Base:
        def schedule(self):
            return self.max_num_scheduled_tokens

    monkeypatch.setitem(sys.modules, "vllm.v1.core.sched.scheduler", NS(Scheduler=Base))
    module = load_module(
        monkeypatch, "geometry_scheduler_fixture", Path("kvt_vllm/inkling_full_kl_geometry_scheduler.py")
    )
    sched = module.GeometryScheduler()
    sched.max_num_scheduled_tokens = 1024
    req = NS(
        is_finished=lambda: False,
        num_prompt_tokens=4160,
        num_computed_tokens=0,
        kv_transfer_params={"inkling_geometry_boundaries": BOUNDARIES},
    )
    sched.requests = {"r": req}
    observed = []
    for start in [0, 1024, 2048, 3072, 4095]:
        req.num_computed_tokens = start
        observed.append(sched.schedule())
        assert sched.max_num_scheduled_tokens == 1024
    assert observed == [1024, 1024, 1024, 1023, 65]
    req.num_computed_tokens = 0
    req.kv_transfer_params.update(inkling_action="load", inkling_prefix_length=4095)
    assert sched.schedule() == 65
    req.num_computed_tokens = 4096
    with pytest.raises(ValueError, match="prefill start"):
        sched.schedule()


@pytest.fixture
def connector(monkeypatch):
    @dataclass
    class Metadata:
        loads: dict = field(default_factory=dict)
        captures: dict = field(default_factory=dict)

    class Base:
        def build_connector_meta(self, out):
            return Metadata()

    monkeypatch.setitem(
        sys.modules, "kvt_vllm.inkling_connector", NS(InklingMetadata=Metadata, InklingNativeConnector=Base)
    )
    monkeypatch.setitem(sys.modules, "vllm.utils.gpu_sync_debug", NS(gpu_sync_allowed=contextlib.nullcontext))
    return load_module(
        monkeypatch, "geometry_connector_fixture", Path("kvt_vllm/inkling_full_kl_geometry_connector.py")
    )


def snapshot():
    return dict(
        format="fixture",
        runtime="pinned",
        rank=0,
        world=8,
        prefix_length=4095,
        signature=["all48"],
        states=[
            dict(
                kv_start=0,
                conv_start=4092,
                groups={
                    s: torch.ones(3, 2, dtype=torch.bfloat16)
                    for s in ["cached_k", "cached_v", "conv_k", "conv_v", "conv_attn", "conv_mlp"]
                },
            )
            for _ in range(48)
        ],
    )


@pytest.mark.parametrize("state", ["cached_k", "cached_v", "conv_k", "conv_v", "conv_attn", "conv_mlp"])
def test_restore_checks_all_six_groups_every_logical_visit(connector, state):
    a = snapshot()
    b = copy.deepcopy(a)
    assert len(connector.compare_snapshots(a, b)) == 288
    b["states"][47]["groups"][state][0, 0] += 1
    with pytest.raises(ValueError, match="bitwise"):
        connector.compare_snapshots(a, b)


def test_boundary_capture_only_after_exact_native_chunk(connector):
    obj = object.__new__(connector.GeometryConnector)
    req = NS(
        num_computed_tokens=3072,
        prompt_token_ids=list(range(4160)),
        kv_transfer_params={"inkling_boundary_capture": "native-boundary"},
    )
    obj.geometry_requests = {"r": req}
    obj._kv_cache_manager = NS(get_blocks=lambda _: NS(blocks=[[NS(block_id=1)]]))
    meta = obj.build_connector_meta(NS(num_scheduled_tokens={"r": 1023}))
    assert len(meta.boundary_captures) == 1 and meta.boundary_captures[0].prefix_length == 4095
    assert obj.build_connector_meta(NS(num_scheduled_tokens={"r": 1024})).boundary_captures == []


def test_geometry_worker_rejects_wrong_actual_chunk_sequence(monkeypatch, tmp_path):
    from kvt_vllm.inkling_full_kl_geometry_worker import GeometryWorker
    from kvt_vllm.inkling_full_kl_worker import FullKLWorker

    monkeypatch.setattr(FullKLWorker, "inkling_full_kl_end", lambda *args: {"rank": 1})
    worker = GeometryWorker()
    worker.kl_rank = 1
    worker.kl_spec = {"input_ids_sha256": "fixed"}
    worker.geometry_chunks = NATIVE_CHUNKS
    result = worker.inkling_geometry_kl_end("x", "y", False, [], str(tmp_path / "x"), "old", "pin", NATIVE_CHUNKS)
    assert result["actual_prefill_chunks"] == NATIVE_CHUNKS
    worker.geometry_chunks = [dict(start=4096, stop=4160, count=64)]
    with pytest.raises(ValueError, match="geometry differs"):
        worker.inkling_geometry_kl_end("x", "y", False, [], str(tmp_path / "x"), "old", "pin", LOADED_CHUNKS)


def test_host_geometry_is_same_pinned_tp8_lease_container():
    cfg = {
        k: "/tmp/" + k
        for k in ["root", "code", "basis", "prior", "linked", "checkpoint", "models", "engine_config", "kernel_cache"]
    }
    cfg.update(image="pinned-image", small_revision="pinned-revision")
    argv = geometry_command(cfg)
    assert argv[argv.index("--gpus") + 1] == "all"
    assert argv[argv.index("--entrypoint") + 1] == "python3"
    assert argv[argv.index("-m") + 1] == "kvt_vllm.inkling_full_kl_geometry"
    assert "kvt_vllm.inkling_full_kl" not in argv


def test_actual_worker_hook_observes_all_chunks_and_all64_rows(monkeypatch, tmp_path):
    from kvt_vllm.inkling_full_kl_geometry_worker import GeometryWorker

    monkeypatch.setitem(
        sys.modules,
        "vllm.distributed",
        NS(get_tensor_model_parallel_rank=lambda: 1, get_tensor_model_parallel_world_size=lambda: 8),
    )
    monkeypatch.setitem(sys.modules, "vllm.utils.gpu_sync_debug", NS(gpu_sync_allowed=contextlib.nullcontext))

    class Inner(torch.nn.Module):
        def forward(self, positions, hidden):
            return hidden

    model = type("Inkling2ForConditionalGeneration", (), {})()
    model.model = Inner()
    model.compute_logits = lambda hidden: None
    worker = GeometryWorker()
    worker.model_runner = NS(get_model=lambda: model)
    spec = dict(uid="fixture", nonce="native", input_ids_sha256="ids", length=4160, start=4095, stop=4159)
    worker.inkling_geometry_kl_begin(spec)
    for c in NATIVE_CHUNKS:
        model.model(torch.arange(c["start"], c["stop"]), torch.ones(c["count"], 2, dtype=torch.bfloat16))
    result = worker.inkling_geometry_kl_end(
        str(tmp_path / "teacher"), None, True, [1] * 64, str(tmp_path / "vectors"), "unused", "unused", NATIVE_CHUNKS
    )
    assert result["actual_prefill_chunks"] == NATIVE_CHUNKS
    assert result["positions"] == list(range(4095, 4159))
