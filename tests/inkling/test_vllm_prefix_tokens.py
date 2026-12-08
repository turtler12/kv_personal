"""CPU prefix provenance regression; reproduces pinned TokenBuffer serialization.

vLLM 899943466/vllm/v1/token_buffer.py uses array('i'), and returns a Python
list from slices. This container excerpt tests serialization, not a GPU backend.
"""
from array import array
from types import SimpleNamespace as NS

import numpy as np
import pytest

from kvt_vllm.inkling_transfer import SchedulerPlans, digest, prefix_token_hash, save_rank, verify_ranks
from kvt_vllm.inkling_worker import VERSION

TOKENS = [2, 150238, 25, 159690, 60723, 1333, 68340, 14, 1746, 35250, 14, 2512, 14, 1746, 3324, 14]
CANONICAL = "ff5b9ce79d2469cf1036903717500a119d6fd05e0c949dfa2fc7c942f34e8dc7"
BROKEN = "452b146c917a58b481a4dd1b3f19d24c838bff09bc00fd1d607c65278d548df3"


class TokenBuffer(array):
    def __new__(cls, tokens):
        return super().__new__(cls, "i", tokens)

    def __getitem__(self, index):
        item = array.__getitem__(self, index)
        return item.tolist() if isinstance(index, slice) else item


def test_exact_live_hash_reproducer():
    tokens = TokenBuffer(TOKENS)
    assert digest(tokens) == BROKEN
    assert digest(tokens[:16]) == CANONICAL
    assert prefix_token_hash(tokens, np.int64(16)) == CANONICAL
    assert prefix_token_hash(TOKENS, 16) == CANONICAL
    assert prefix_token_hash(np.asarray(TOKENS, dtype=np.int32), 16) == CANONICAL
    assert prefix_token_hash(tuple(np.int64(x) for x in TOKENS), 16) == CANONICAL


@pytest.mark.parametrize("tokens,length", [(None, 1), ([1], 2), ([1], -1), ([1], 1.0), ([1], True),
                                            ([1.0], 1), (["1"], 1), ([True], 1), ([np.bool_(True)], 1),
                                            ([-1], 1), ("1", 1), ({0: 1}, 1), (iter([1]), 1)])
def test_invalid_sequences_fail_closed(tokens, length):
    with pytest.raises(ValueError, match="prefix"):
        prefix_token_hash(tokens, length)


def test_capture_then_load_hash_same_prefix_and_excludes_appended_tokens(tmp_path):
    identity = {"fixture": "identity"}
    planner = SchedulerPlans(tmp_path, identity, 1)
    backing = TokenBuffer(TOKENS + [999])
    request = NS(request_id="capture", num_prompt_tokens=np.int64(16), num_computed_tokens=16,
                 prompt_token_ids=backing, sampling_params=NS(max_tokens=1),
                 kv_transfer_params={"inkling_action": "capture", "inkling_artifact": "prefix"})
    planner.finished(request, ([1, 2],))
    _, captures = planner.drain(NS(num_scheduled_tokens={}))
    plan = captures["capture"]
    assert plan.prefix_sha256 == CANONICAL
    backing[0] = 99  # Recorded digest is detached from the mutable backing array.
    assert plan.prefix_sha256 == CANONICAL
    snapshot = {"rank": 0, "world": 1, "prefix_length": 16, "runtime": VERSION, "signature": []}
    save_rank(tmp_path, "prefix", snapshot, identity, plan.prefix_sha256)
    load = NS(request_id="load", num_prompt_tokens=17, num_computed_tokens=16, prompt_token_ids=TokenBuffer(TOKENS + [4]),
              kv_transfer_params={"inkling_action": "load", "inkling_artifact": "prefix"})
    assert planner.matched(load, 0) == (16, False)
    planner.allocated(load, NS(blocks=([NS(block_id=1), NS(block_id=2)],)), 16)
    plans, _ = planner.drain(NS(num_scheduled_tokens={"load": 1}))
    assert plans["load"].prefix_sha256 == CANONICAL


def test_legacy_bad_hash_remains_rejected_with_bounded_diagnostics(tmp_path):
    secret = "do-not-print-identity-or-prompts"
    snapshot = {"rank": 0, "world": 1, "prefix_length": 16, "runtime": VERSION, "signature": []}
    save_rank(tmp_path, "prefix", snapshot, {"private": secret}, BROKEN)
    with pytest.raises(ValueError, match="rank provenance/prefix/TP mismatch") as caught:
        verify_ranks(tmp_path, "prefix", {"private": secret}, 16, CANONICAL, 1)
    message = str(caught.value)
    assert CANONICAL in message and BROKEN in message
    assert '"mismatched_fields": ["prefix_sha256"]' in message
    assert secret not in message and str(TOKENS) not in message and len(message) < 700


def test_training_chunk_scheduler_uses_same_canonical_prefix():
    from kvt_vllm.inkling_training import ChunkScheduler
    scheduler = ChunkScheduler(16)
    request = NS(request_id="train", prompt_token_ids=TokenBuffer(TOKENS), num_prompt_tokens=16,
                 num_computed_tokens=0, sampling_params=NS(max_tokens=1),
                 kv_transfer_params={"inkling_action": "training", "inkling_artifact": "a" * 64})
    scheduler.add(request)
    manager = NS(get_blocks=lambda uid: NS(blocks=([NS(block_id=1)],)))
    [chunk] = scheduler.build(NS(num_scheduled_tokens={"train": 16}), manager)
    assert chunk.token_hash == CANONICAL


def suffix_request(tmp_path):
    identity = {"fixture": "identity"}
    snapshot = {"rank": 0, "world": 1, "prefix_length": 16, "runtime": VERSION, "signature": []}
    save_rank(tmp_path, "prefix", snapshot, identity, CANONICAL)
    request = NS(request_id="suffix", num_prompt_tokens=21, num_computed_tokens=16,
                 prompt_token_ids=TokenBuffer(TOKENS + [1, 2, 3, 4, 5]),
                 kv_transfer_params={"inkling_action": "load", "inkling_artifact": "prefix", "inkling_prefix_length": 16})
    planner = SchedulerPlans(tmp_path, identity, 1)
    assert planner.matched(request, 0) == (16, False)
    planner.allocated(request, NS(blocks=([NS(block_id=1), NS(block_id=2)],)), 16)
    return planner, request


def test_explicit_suffix_chunked_prefill_restore_once_and_excludes_decode(tmp_path):
    from kvt_vllm.inkling_transfer import observe_native_suffix
    planner, request = suffix_request(tmp_path)
    trace = None
    steps = []
    for count in (2, 2, 1):
        loads, captures = planner.drain(NS(num_scheduled_tokens={"suffix": count}))
        assert not captures
        plan = loads["suffix"]
        trace = observe_native_suffix(plan, plan.receipts[0], trace, count, ["suffix"])
        steps.append(plan)
        request.num_computed_tokens += count
    assert [s.restore for s in steps] == [True, False, False]
    assert [(s.native_start, s.native_stop) for s in steps] == [(16, 18), (18, 20), (20, 21)]
    assert [s.native_tokens for s in steps] == [2, 2, 1]  # Earlier metadata is detached from cumulative counters.
    assert trace["native_tokens_scheduled"] == trace["native_tokens_observed"] == trace["native_tokens_expected"] == 5
    assert trace["prefill_complete"] and trace["rank_sha256"] == steps[0].receipts[0]["sha256"]
    for _ in range(3):
        assert planner.drain(NS(num_scheduled_tokens={"suffix": 1})) == ({}, {})
        request.num_computed_tokens += 1
    assert planner.finished(request, ())[1] == {"inkling_loaded": "prefix", "injected_tokens": 16,
                                              "native_prompt_tokens": 5, "internal_request_id": "suffix"}
    assert not planner.requests and not planner.completed_loads


def test_suffix_single_prefill_chunk(tmp_path):
    planner, request = suffix_request(tmp_path)
    [step] = planner.drain(NS(num_scheduled_tokens={"suffix": 5}))[0].values()
    assert step.restore and step.native_tokens == 5 and step.native_stop == 21
    assert planner.finished(request, ())[1]["native_prompt_tokens"] == 5


@pytest.mark.parametrize("computed,count,other,match", [
    (15, 2, False, "preempted"), (17, 2, False, "skipped"), (16, 6, False, "decode"),
    (16, 0, False, "decode"), (16, 2, True, "single request"),
])
def test_suffix_schedule_rejects_replay_gaps_decode_and_mixed_batches(tmp_path, computed, count, other, match):
    planner, request = suffix_request(tmp_path)
    request.num_computed_tokens = computed
    scheduled = {"suffix": count}
    if other:
        scheduled["other"] = 1
    with pytest.raises(ValueError, match=match):
        planner.drain(NS(num_scheduled_tokens=scheduled))
    assert planner.loads["suffix"].native_tokens == 0


def test_suffix_worker_trace_rejects_wrong_batch_extent_or_second_restore(tmp_path):
    from dataclasses import replace

    from kvt_vllm.inkling_transfer import observe_native_suffix
    planner, request = suffix_request(tmp_path)
    first = planner.drain(NS(num_scheduled_tokens={"suffix": 2}))[0]["suffix"]
    receipt = first.receipts[0]
    for count, ids in ((1, ["suffix"]), (2, ["other"]), (3, ["suffix", "other"])):
        with pytest.raises(ValueError, match="worker input batch"):
            observe_native_suffix(first, receipt, None, count, ids)
    trace = observe_native_suffix(first, receipt, None, 2, ["suffix"])
    request.num_computed_tokens = 18
    second = planner.drain(NS(num_scheduled_tokens={"suffix": 2}))[0]["suffix"]
    with pytest.raises(ValueError, match="first suffix"):
        observe_native_suffix(second, receipt, None, 2, ["suffix"])
    with pytest.raises(ValueError, match="second restore"):
        observe_native_suffix(replace(second, restore=True), receipt, trace, 2, ["suffix"])
    with pytest.raises(ValueError, match="identity"):
        observe_native_suffix(second, dict(receipt, sha256="changed"), trace, 2, ["suffix"])
    with pytest.raises(ValueError, match="overlap or skip"):
        observe_native_suffix(second, receipt, dict(trace, native_prompt_stop=17), 2, ["suffix"])
    with pytest.raises(ValueError, match="before its native suffix"):
        planner.finished(request, ())


@pytest.mark.parametrize("prefix", [0, -1, 21, 22, 16.0, "16", True])
def test_explicit_prefix_bounds_remain_strict(tmp_path, prefix):
    planner, request = suffix_request(tmp_path)
    request.kv_transfer_params["inkling_prefix_length"] = prefix
    with pytest.raises(ValueError, match="prefix length"):
        planner.matched(request, 0)


def test_diagnostic_never_echoes_malformed_receipt_values(tmp_path):
    import json

    from kvt_vllm.inkling_transfer import rank_paths
    secret = "a private prompt accidentally put in metadata"
    snapshot = {"rank": 0, "world": 1, "prefix_length": 16, "runtime": VERSION, "signature": []}
    save_rank(tmp_path, "prefix", snapshot, {}, CANONICAL)
    _, path = rank_paths(tmp_path, "prefix", 0)
    data = json.loads(path.read_text())
    for key in ("prefix_length", "prefix_sha256", "world"):
        data[key] = secret
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="provenance/prefix/TP mismatch") as caught:
        verify_ranks(tmp_path, "prefix", {}, 16, CANONICAL, 1)
    assert secret not in str(caught.value)


def test_worker_callback_restores_once_and_preserves_receipt_cpu(tmp_path):
    """Exercise real callback control flow with a call-recording bridge, not GPU kernels."""
    import ast
    import json
    from contextlib import nullcontext
    from pathlib import Path

    from kvt_vllm.inkling_transfer import atomic_write, load_rank, observe_native_suffix
    from kvt_vllm.inkling_worker import _require
    source = Path(__file__).resolve().parents[2] / "kvt_vllm" / "inkling_connector.py"
    cls = next(n for n in ast.parse(source.read_text()).body if isinstance(n, ast.ClassDef)
               and n.name == "InklingNativeConnector")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "start_load_kv")
    namespace = {"InklingMetadata": NS, "_require": _require, "observe_native_suffix": observe_native_suffix,
                 "load_rank": load_rank, "atomic_write": atomic_write, "gpu_sync_allowed": nullcontext,
                 "tables_from_groups": lambda config, blocks: blocks}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), namespace)
    planner, request = suffix_request(tmp_path)
    restored = []
    worker = NS(root=tmp_path, world=1, identity={"fixture": "identity"}, loaded_progress={}, _kv_cache_config=None,
                bridge=NS(rank=0, restore_request=lambda snapshot, tables: restored.append((snapshot, tables))))
    for count in (2, 2, 1):
        metadata = NS(loads=planner.drain(NS(num_scheduled_tokens={"suffix": count}))[0], captures={})
        worker._get_connector_metadata = lambda metadata=metadata: metadata
        namespace["start_load_kv"](worker, None, num_tokens=count, request_ids=["suffix"])
        request.num_computed_tokens += count
    assert len(restored) == 1 and restored[0][0]["prefix_length"] == 16
    path = tmp_path / "prefix.loaded.rank0.json"
    before_decode = path.read_bytes()
    trace = json.loads(before_decode)
    assert trace["native_tokens_observed"] == 5 and trace["prefill_complete"]
    assert sum(chunk["restored_prefix"] for chunk in trace["native_prefill_chunks"]) == 1
    assert trace["rank_sha256"] == json.loads((tmp_path / "prefix.rank0.json").read_text())["sha256"]
    metadata = NS(loads={}, captures={})
    worker._get_connector_metadata = lambda: metadata
    namespace["start_load_kv"](worker, None, num_tokens=1, request_ids=["suffix"])
    assert path.read_bytes() == before_decode and len(restored) == 1
