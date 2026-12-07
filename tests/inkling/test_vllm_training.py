"""CPU data-contract/page tests plus actual pinned source checks, NOT GPU proof.

No model/cache backend is emulated. Buffer fixtures exercise sample indexing,
TP merge, and persistence; public upstream Python/C++ are independently checked
when source paths are supplied. The dedicated CLI is the GPU integration gate.
"""

import ast
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

from kvt_vllm.inkling_training import (
    KERNEL_SOURCES,
    STATES,
    ChunkPlan,
    ChunkScheduler,
    merge_document,
    paired_embedding_ids,
    sample_chunk,
    selected_slots,
    verify_capture_source,
    write_chunk,
)
from kvt_vllm.inkling_transfer import digest, file_digest
from kvt_vllm.inkling_worker import VERSION, InklingWorkerState, VisitBuffers
from scripts import inkling_ridge_capture as capture
from scripts import inkling_ridge_fit as ridge


def row():
    return {"id": "train1", "split": "train", "input_ids": list(range(19)),
            "input_ids_sha256": digest(list(range(19))), "prompt_sha256": digest("text-fixture"), "tokenizer": "fixture@pin"}


def fixture_rank(rank, world=2):
    # Distinct KV/conv page sizes and noncontiguous physical allocation. Rows
    # encode absolute positions, stream, visit, head, dimension and TP rank.
    visits, tables, expected = [], {}, {}
    for visit in range(4):
        heads, dim, hidden = 2, 2, 8
        kv, conv = torch.full((8, heads, 4, 4), -1, dtype=torch.bfloat16), torch.full((6, heads, 8, 16), -1, dtype=torch.bfloat16)
        kt, ct = torch.tensor([3, 2, 6, 4, 5]), torch.tensor([4, 2, 3])
        ranges = ((0, dim), (dim, dim), (4, 4), (8, 4))
        for si, state in enumerate(STATES):
            width = hidden if state in STATES[4:] else heads * dim
            values = (torch.arange(19 * width).reshape(19, width) % 43 + visit * 2 + si * 4)
            if state not in STATES[4:]:
                values += rank * 80
            values = values.bfloat16()
            expected[f"{visit}.{state}"] = values
            for pos in range(19):
                if si < 2:
                    kv[kt[pos // 4], :, pos % 4, si * dim:(si + 1) * dim] = values[pos].view(heads, dim)
                else:
                    off, size = ranges[si - 2]
                    conv[ct[pos // 8], :, pos % 8, off:off + size] = values[pos].view(heads, size)
        name = f"model.layers.{visit}"
        visits.append(VisitBuffers(visit, visit, 0, name + ".attn", name + ".conv_state", kv, conv,
                                   dim, hidden, None if visit % 2 else 4, 4, ranges))
        tables[name + ".attn"], tables[name + ".conv_state"] = kt, ct
    return InklingWorkerState(visits, rank=rank, world=world), tables, expected


def create_chunks(tmp_path, *, world=2, role="mini"):
    raw = tmp_path / f"raw-{role}"
    doc = row()
    identity = {"runtime": VERSION, "model": f"fixture-{role}", "model_revision": "pin",
                "config_sha256": "fixture-config", "world": world}
    for start, stop in [(0, 7), (7, 16), (16, 19)]:
        plan = ChunkPlan("request", digest(doc["id"]), doc["input_ids_sha256"], 19, start, stop, 4, ())
        for rank in range(world):
            bridge, tables, _ = fixture_rank(rank, world)
            write_chunk(raw, plan, sample_chunk(bridge, tables, plan), identity)
    return raw, doc, identity


def test_sample_all_six_states_before_window_eviction_and_tp_merge(tmp_path, monkeypatch):
    raw, doc, identity = create_chunks(tmp_path)
    positions = torch.arange(0, 19, 4)
    # Position0 is sampled despite local W4; live self-handoff snapshots would
    # retain only the tail. Training has a distinct current-chunk gather.
    bridge, tables, expected = fixture_rank(0)
    plan = ChunkPlan("r", digest(doc["id"]), doc["input_ids_sha256"], 19, 0, 7, 4, ())
    sampled = sample_chunk(bridge, tables, plan)
    assert sampled["positions"].tolist() == [0, 4]
    for name, value in sampled["states"].items():
        torch.testing.assert_close(value, expected[name][[0, 4]], rtol=0, atol=0)
    emb = torch.ones((5, 2, 3), dtype=torch.bfloat16)
    emb[0, 1].zero_()
    # Each archive contains all visit/state tensors. Opening it once per tensor
    # would repeatedly unpickle thousands of entries on the released TP8 model.
    native_load = torch.load
    opens = []

    def track_load(path, *args, **kwargs):
        opens.append((path, kwargs.get("mmap"), kwargs.get("weights_only")))
        return native_load(path, *args, **kwargs)

    monkeypatch.setattr(torch, "load", track_load)
    meta = merge_document(raw, doc, tmp_path / "captures", role="mini", world=2, stride=4,
                          chunk_size=9, embeddings=emb, identity=identity)
    root = tmp_path / "captures" / "mini" / digest(doc["id"])
    assert len(opens) == len({p for p, _, _ in opens}) == 6
    assert all(mapped and safe for _, mapped, safe in opens)
    assert meta["settings"]["format"] == capture.CAPTURE_FORMAT
    assert [x["type"] for x in meta["visits"]] == ["sliding_attention", "full_attention"] * 2
    _, _, other = fixture_rank(1)
    for key, ref in meta["states"].items():
        actual = ridge.load_shard(root, ref, {})
        target = expected[key][positions]
        if key.split(".")[1] not in STATES[4:]:
            target = torch.cat((target, other[key][positions]), 1)
        torch.testing.assert_close(actual, target, rtol=0, atol=0)
    # Hidden replica tensors are never duplicated on rank1 disk.
    data = torch.load(raw / digest(doc["id"]) / "0-7.rank1.pt", weights_only=True)
    assert len(data["states"]) == 16 and len(data["replicas"]) == 8


def test_existing_assembler_consumes_both_native_capture_roles(tmp_path):
    emb = torch.ones((5, 2, 3), dtype=torch.bfloat16)
    emb[0, 1].zero_()
    for role in ("mini", "small"):
        raw, doc, _ = create_chunks(tmp_path, role=role)
        merge_document(raw, doc, tmp_path / "captures", role=role, world=2, stride=4, chunk_size=9,
                       embeddings=emb if role == "mini" else None)
    manifest = capture.assemble([doc], tmp_path / "captures", tmp_path / "features")
    assert len(manifest["maps"]) == 24
    assert manifest["provenance"]["mini"]["revision"] == "pin"
    ridge.validate_manifest(manifest)
    for spec in manifest["maps"]:
        assert len(spec["shards"]) == 1
        assert {manifest["maps"][0]["state"], spec["state"]} <= set(STATES)


@pytest.mark.parametrize("damage", ["rank", "eof", "truncate", "replica", "token_hash", "position"])
def test_incomplete_or_misaligned_capture_never_publishes_metadata(tmp_path, damage):
    raw, doc, _ = create_chunks(tmp_path)
    root = raw / digest(doc["id"])
    if damage == "rank":
        (root / "0-7.rank1.json").unlink()
    elif damage == "eof":
        (root / "16-19.rank0.json").unlink()
    elif damage == "truncate":
        path = root / "0-7.rank0.pt"
        path.write_bytes(path.read_bytes()[:-1])
    elif damage in {"replica", "token_hash"}:
        path = root / "0-7.rank1.json"
        data = json.loads(path.read_text())
        if damage == "replica":
            data["replicas"]["0.conv_attn"] = "not-replicated"
        else:
            data["token_hash"] = "wrong-doc"
        path.write_text(json.dumps(data))
    else:
        path = root / "0-7.rank0.pt"
        data = torch.load(path, weights_only=True)
        data["positions"][0] = 1
        torch.save(data, path)
        receipt = root / "0-7.rank0.json"
        info = json.loads(receipt.read_text())
        info.update(bytes=path.stat().st_size, sha256=file_digest(path))
        receipt.write_text(json.dumps(info))
    with pytest.raises(ValueError):
        merge_document(raw, doc, tmp_path / "out", role="small", world=2, stride=4)
    assert not list((tmp_path / "out").rglob("metadata.json"))


def test_current_sample_slots_reject_eviction_and_aliases():
    bridge, tables, _ = fixture_rank(0)
    cache = bridge.visits[0].kv
    table = tables[bridge.visits[0].attention_name].clone()
    table[0] = 0
    with pytest.raises(ValueError, match="evicted"):
        selected_slots(cache, table, torch.tensor([0, 4]))
    table[0] = table[1]
    with pytest.raises(ValueError, match="alias"):
        selected_slots(cache, table, torch.tensor([0, 4]))
    with pytest.raises(ValueError, match="nonnegative"):
        selected_slots(cache, table, torch.tensor([-1]))


def test_scheduler_copies_all_group_tables_tracks_chunks_and_rejects_replay():
    doc = row()
    request = NS(request_id="doc", sampling_params=NS(max_tokens=1), num_prompt_tokens=19, num_computed_tokens=0,
                 prompt_token_ids=doc["input_ids"],
                 kv_transfer_params={"inkling_action": "training", "inkling_artifact": digest(doc["id"])})
    planner = ChunkScheduler(4)
    planner.add(request)
    block_groups = [[NS(block_id=0), NS(block_id=3)], [NS(block_id=5)]]
    manager = NS(get_blocks=lambda uid: NS(blocks=block_groups))
    chunk = planner.build(NS(num_scheduled_tokens={"doc": 7}), manager)[0]
    block_groups[0][1].block_id = 8
    assert chunk.block_ids == ((0, 3), (5,)) and chunk.positions.tolist() == [0, 4]
    with pytest.raises(ValueError, match="preempted/replayed"):
        planner.build(NS(num_scheduled_tokens={"doc": 7}), manager)
    request.num_computed_tokens = 7
    chunk = planner.build(NS(num_scheduled_tokens={"doc": 12}), manager)[0]
    assert chunk.positions.tolist() == [8, 12, 16]
    request.num_computed_tokens = 19
    planner.finish(request)
    assert planner.requests == planner.next_start == {}
    planner.add(request)
    with pytest.raises(ValueError, match="1024"):
        planner.build(NS(num_scheduled_tokens={"doc": 1536}), manager)


def test_embeddings_pair_previous_token_not_previous_sample():
    ids = [11, 12, 13, 14, 15, 16, 17, 18, 19]
    assert paired_embedding_ids(ids, 4).tolist() == [[11, 11], [15, 14], [19, 18]]
    with pytest.raises(ValueError):
        paired_embedding_ids(ids, 0)


def test_real_pinned_python_source_and_scheduler_order():
    root = os.environ.get("INKLING_VLLM_SOURCE_ROOT")
    if not root:
        pytest.skip("explicit pinned source required; no fake backend substitutes")
    root = Path(root)
    verify_capture_source(root, VERSION)
    scheduler = (root / "v1/core/sched/scheduler.py").read_text()
    assert scheduler.index("meta = self._build_kv_connector_meta(self.connector, scheduler_output)") < scheduler.index(
        "self._update_after_schedule(scheduler_output)")
    allocator = (root / "v1/core/single_type_kv_cache_manager.py").read_text()
    tree = ast.parse(allocator)
    base = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SingleTypeKVCacheManager")
    method = next(n for n in base.body if isinstance(n, ast.FunctionDef) and n.name == "_num_unbacked_leading_blocks")
    assert isinstance(method.body[-1], ast.Return) and method.body[-1].value.value == 0
    sliding = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SlidingWindowManager")
    assert not any(isinstance(n, ast.FunctionDef) and n.name == method.name for n in sliding.body)
    source = (root / "models/inkling2/nvidia/ops/seq_parallel.py").read_text()
    assert "self.min_tokens = 2048 if self.world_size <= 4 else 1536" in source
    assert "seq_parallel_paths = False" in (root / "models/inkling2/nvidia/loop.py").read_text()
    runner = (root / "v1/worker/gpu/kv_connector.py").read_text()
    assert 'load_kwargs["attn_metadata"] = attn_metadata' in runner
    assert "self.kv_connector.wait_for_save()" in runner


def test_actual_released_config_logical_visits(monkeypatch):
    root = os.environ.get("INKLING_VLLM_SOURCE_ROOT")
    if not root:
        pytest.skip("explicit pinned source required")
    import transformers.configuration_utils as configs
    if not hasattr(configs, "PreTrainedConfig"):
        pytest.skip("actual vLLM config needs transformers5; no alias/stub substitutes")
    spec = importlib.util.spec_from_file_location("captured_inkling_config", Path(root) / "models/inkling2/configs.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    cfg = module.Inkling2ModelConfig(num_hidden_layers=6, n_layers_per_attn_res_block=2,
                                    loop_config={"core_start": 2, "core_end": 4, "num_passes": 2,
                                                 "gate_rank": 4, "is_varloop": False})
    visits = [v for physical in range(6) for v in cfg.layer_visit_ids(physical)]
    assert visits == [0, 1, 2, 4, 3, 5, 6, 7]
    assert sorted(visits) == list(range(cfg.num_layer_visits))


def test_public_pinned_cpp_writes_current_preconv_inputs():
    root = os.environ.get("INKLING_VLLM_CPP_ROOT")
    if not root:
        pytest.skip("explicit public pinned C++ source required; no GPU claim")
    root = Path(root)
    for name, expected in KERNEL_SOURCES.items():
        path = root / name
        assert file_digest(path) == expected
        source = path.read_text()
        assert "if (valid) {" in source
        if name.endswith("allreduce_conv_mix.cu"):
            assert "storeBf16(p.cache" in source and "cur[i] = rows[kTaps - 1][i]" in source
            assert source.index("storeBf16(p.cache") < source.index("storeBf16(p.convOut")
        else:
            assert "cacheCols[v]) = curRaw;" in source
            assert "if constexpr (Gather)" in source
