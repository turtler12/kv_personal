"""CPU proof of shared transport and unchanged fitted-map semantics; no GPU claim."""

import copy
import json
import subprocess
import sys
from types import SimpleNamespace as NS

import pytest
import torch
from test_vllm_map import arguments, worker
from test_vllm_map import trained as trained

from kvt_vllm import inkling_map as mapping
from kvt_vllm.inkling_live import Arena, LiveMapper, LivePlans, capture_into
from kvt_vllm.inkling_training import STATES
from kvt_vllm.inkling_transfer import digest
from scripts.inkling_ridge_apply import ResidentRidge


def prepared(tmp_path, trained, *, length=9):
    directory, sources, kwargs = arguments(trained, length=length)
    arena = Arena.create(tmp_path / "arena", source_identity=sources[0]["identity"],
                         source_signature=sources[0]["snapshot"]["signature"],
                         target_identity=kwargs["target_identity"], target_signature=kwargs["target_signature"],
                         length=length, prefix_sha256=digest(list(range(length))))
    for rank in range(len(sources)):
        bridge, tables = worker(rank, len(sources), mini=True)
        capture_into(bridge, tables, arena, "mini-request")
    arena.claim("embeddings")
    arena.tensor("embeddings").copy_(kwargs["embedding_bundle"]["embeddings"])
    arena.publish("embeddings", 0, "arena")
    return directory, sources, kwargs, arena


@pytest.mark.parametrize("length", [1, 4, 9])
def test_live_capture_fit_restore_matches_staged_without_tensor_io(trained, tmp_path, monkeypatch, length):
    directory, sources, kwargs, arena = prepared(tmp_path, trained, length=length)
    expected, _ = mapping.translate(directory, sources, **kwargs)
    for left, right in zip(sources, arena.envelopes("source"), strict=True):
        for a, b in zip(left["snapshot"]["states"], right["snapshot"]["states"], strict=True):
            for name in STATES:
                assert torch.equal(a["groups"][name], b["groups"][name])
    with ResidentRidge(directory, kwargs["provenance"]) as resident:
        mapper = LiveMapper(resident, arena, provenance=kwargs["provenance"], batch_rows=2)
        with monkeypatch.context() as checks:
            def forbidden(*_, **__):
                pytest.fail("timed shared path used tensor serialization or hashing")
            checks.setattr(torch, "save", forbidden)
            checks.setattr(torch, "load", forbidden)
            checks.setattr(mapping, "_tensor_digest", forbidden)
            receipt = mapper.run("live-mapped")
        assert not receipt["tensor_hashing"] and not receipt["tensor_serialization"]
        for rank, (left, right) in enumerate(zip(expected, arena.envelopes("target"), strict=True)):
            bridge, tables = worker(rank, len(expected), empty=True)
            bridge.restore_request(right["snapshot"], tables)
            restored = bridge.export_request(tables, length, request_id="reexport")
            for a, b, c in zip(left["snapshot"]["states"], right["snapshot"]["states"], restored["states"], strict=True):
                for name in STATES:
                    assert torch.equal(a["groups"][name], b["groups"][name])
                    assert torch.equal(a["groups"][name], c["groups"][name])
        with pytest.raises(FileExistsError):
            mapper.run("reused-arena")


def test_separate_process_observes_same_storage_and_stale_generation_rejected(trained, tmp_path):
    _, _, _, arena = prepared(tmp_path, trained)
    # An independent interpreter attaches the actual mmap, not a forked copy.
    script = ("from kvt_vllm.inkling_live import Arena; import sys; "
              "a=Arena(sys.argv[1]); a.tensor('embeddings')[3,0,0]=123; a.close()")
    subprocess.run([sys.executable, "-c", script, str(arena.directory)], check=True)
    assert arena.tensor("embeddings")[3, 0, 0] == 123
    path = arena.directory / "source.0.ready.json"
    value = json.loads(path.read_text())
    value["generation"] = "previous-generation"
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="generation"):
        arena.envelopes("source")


@pytest.mark.parametrize("fault", ["unfinished", "replica", "nonfinite", "embedding", "map_shape", "target_identity"])
def test_failure_never_publishes_receiver(trained, tmp_path, fault):
    directory, _, kwargs, arena = prepared(tmp_path, trained)
    if fault == "unfinished":
        (arena.directory / "source.0.ready.json").unlink()
    elif fault == "replica":
        if arena.config["source"]["identity"]["world"] == 1:
            pytest.skip("no duplicate rank")
        arena.tensor("source/1/0/conv_attn")[0, 0] += 1
    elif fault == "nonfinite":
        arena.tensor("source/0/1/cached_k")[0, 0, 0] = float("nan")
    elif fault == "embedding":
        arena.tensor("embeddings")[0, 1, 0] = 1
    elif fault == "target_identity":
        arena.config["target"]["identity"]["model_revision"] = "wrong"
    with ResidentRidge(directory, kwargs["provenance"]) as resident:
        if fault == "map_shape":
            key, ref, meta, weight = resident._entries[0]
            resident._entries[0] = (key, ref, meta, weight[:-1])
        with pytest.raises((ValueError, FileNotFoundError)):
            LiveMapper(resident, arena, provenance=kwargs["provenance"], batch_rows=2).run("fail")
    assert not list(arena.directory.glob("target.*.ready.json"))


def test_shared_scheduler_preserves_chunked_suffix_and_rejects_wrong_prefix(trained, tmp_path):
    directory, _, kwargs, arena = prepared(tmp_path, trained)
    with ResidentRidge(directory, kwargs["provenance"]) as resident:
        LiveMapper(resident, arena, provenance=kwargs["provenance"], batch_rows=2).run("live")
    plans = LivePlans(tmp_path, kwargs["target_identity"], kwargs["target_identity"]["world"])
    request = NS(request_id="suffix", kv_transfer_params={"inkling_action": "load", "inkling_artifact": "arena",
                 "inkling_prefix_length": 9}, prompt_token_ids=list(range(14)), num_prompt_tokens=14,
                 num_computed_tokens=0)
    assert plans.matched(request, 0) == (9, False)
    bad = copy.deepcopy(request)
    bad.prompt_token_ids[0] = 42
    with pytest.raises(ValueError, match="prefix"):
        plans.matched(bad, 0)
    plans.allocated(request, NS(blocks=[[NS(block_id=1)]]), 9)
    request.num_computed_tokens = 9
    chunks = []
    for count in (2, 2, 1):
        steps, captures = plans.drain(NS(num_scheduled_tokens={"suffix": count}))
        assert not captures
        chunks.append(steps["suffix"])
        request.num_computed_tokens += count
    assert [p.restore for p in chunks] == [True, False, False]
    assert [(p.native_start, p.native_stop) for p in chunks] == [(9, 11), (11, 13), (13, 14)]
    assert plans.drain(NS(num_scheduled_tokens={"suffix": 1}))[0] == {}


def test_corrupt_shared_extent_fails_before_attach(trained, tmp_path):
    _, _, _, arena = prepared(tmp_path, trained)
    path = arena.directory / "arena.json"
    config = json.loads(path.read_text())
    config["slots"]["embeddings"]["offset"] += 2
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="extents"):
        Arena(arena.directory)


def test_smoke_explicit_cache_configuration_and_attempt_caps(tmp_path):
    from kvt_vllm.inkling_live_smoke import engine_settings, reserve_case

    for role, tp, size in (("mini", 4, 2 * 1024 ** 3), ("small", 8, 7 * 1024 ** 3 // 2)):
        config = engine_settings(NS(role=role, tp=tp, kv_bytes=size, memory_utilization=0.7,
                                    model="/models/" + role, revision="pin", arena_root=tmp_path))
        assert config["kv_cache_memory_bytes"] == size
        assert config["max_model_len"] == 32769 and config["max_num_batched_tokens"] == 8192
        assert config["enforce_eager"] and not config["enable_prefix_caching"] and config["max_num_seqs"] == 1
        assert config["kv_transfer_config"]["kv_connector"] == "InklingLiveConnector"
    reserve_case(tmp_path, "nonpublic-sanity", "first")
    with pytest.raises(ValueError, match="cap"):
        reserve_case(tmp_path, "nonpublic-sanity", "retry")
    for index in range(3):
        reserve_case(tmp_path, "mapped-diagnostic", str(index))
    with pytest.raises(ValueError, match="cap"):
        reserve_case(tmp_path, "mapped-diagnostic", "retry")
    assert len((tmp_path / "attempts.jsonl").read_text().splitlines()) == 4


def test_diagnostics_require_same_checkpoint_verified_sanity(tmp_path):
    from kvt_vllm.inkling_live_smoke import implementation_digest, require_verified_sanity, reserve_case

    with pytest.raises(ValueError, match="sanity"):
        require_verified_sanity(tmp_path, "checkpoint")
    reserve_case(tmp_path, "nonpublic-sanity", "first")
    report = {"status": "ok", "checkpoint_index_sha256": "checkpoint",
              "reference_audit": {"all_tensors_bitwise_equal": True},
              "mini": {"implementation_sha256": implementation_digest()}}
    (tmp_path / "first.json").write_text(json.dumps(report))
    require_verified_sanity(tmp_path, "checkpoint")
    with pytest.raises(ValueError, match="checkpoint"):
        require_verified_sanity(tmp_path, "another-checkpoint")
    report["reference_audit"]["all_tensors_bitwise_equal"] = False
    (tmp_path / "first.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="reference"):
        require_verified_sanity(tmp_path, "checkpoint")


def test_live_connector_native_callback_restores_once_cpu(trained, tmp_path):
    """Execute the actual callback body without importing CUDA-only vLLM."""
    import ast
    from contextlib import nullcontext
    from pathlib import Path

    from kvt_vllm.inkling_transfer import atomic_write, observe_native_suffix
    from kvt_vllm.inkling_worker import _require

    directory, _, kwargs, arena = prepared(tmp_path, trained)
    with ResidentRidge(directory, kwargs["provenance"]) as resident:
        LiveMapper(resident, arena, provenance=kwargs["provenance"], batch_rows=2).run("mapped")
    world = kwargs["target_identity"]["world"]
    plans = LivePlans(tmp_path, kwargs["target_identity"], world)
    request = NS(request_id="suffix", kv_transfer_params={"inkling_action": "load", "inkling_artifact": "arena",
                 "inkling_prefix_length": 9}, prompt_token_ids=list(range(14)), num_prompt_tokens=14,
                 num_computed_tokens=0)
    plans.allocated(request, NS(blocks=[[NS(block_id=1)]]), 9)
    request.num_computed_tokens = 9
    source = Path(__file__).resolve().parents[2] / "kvt_vllm" / "inkling_live_connector.py"
    cls = next(node for node in ast.parse(source.read_text()).body if isinstance(node, ast.ClassDef))
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "start_load_kv")
    restored = []
    bridge, tables = worker(0, world, empty=True)

    def restore(snapshot, ignored):
        bridge.restore_request(snapshot, tables)
        restored.append(snapshot["prefix_length"])

    namespace = {"InklingMetadata": NS, "_require": _require, "observe_native_suffix": observe_native_suffix,
                 "atomic_write": atomic_write, "gpu_sync_allowed": nullcontext,
                 "tables_from_groups": lambda config, blocks: blocks}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), namespace)
    callback = namespace["start_load_kv"]
    connector = NS(root=tmp_path, plans=plans, identity=kwargs["target_identity"], loaded_progress={},
                   _kv_cache_config=None, bridge=NS(rank=0, restore_request=restore))
    for count in (2, 2, 1):
        loads, captures = plans.drain(NS(num_scheduled_tokens={"suffix": count}))
        connector._get_connector_metadata = lambda loads=loads, captures=captures: NS(loads=loads, captures=captures)
        callback(connector, None, num_tokens=count, request_ids=["suffix"])
        request.num_computed_tokens += count
    assert restored == [9]
    trace = json.loads((tmp_path / "arena.loaded.rank0.json").read_text())
    assert trace["prefill_complete"] and trace["native_tokens_observed"] == 5
    assert trace["rank_digest_scope"] == "arena-generation-and-rank-metadata-only"
