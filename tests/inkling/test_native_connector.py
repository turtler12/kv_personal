"""CPU scheduling/file tests and optional pinned-source API contract checks.

These do not execute vLLM, CUDA kernels, or a model. The dedicated inkling_gate
is the mandatory GPU validation; no mocked connector is presented as its proof.
"""

import ast
import json
import os
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from kvt_vllm.inkling_gate import compare_logprobs
from kvt_vllm.inkling_transfer import (
    SchedulerPlans,
    artifact_name,
    digest,
    load_rank,
    rank_paths,
    save_rank,
    verify_ranks,
)
from kvt_vllm.inkling_worker import VERSION


@pytest.fixture
def completed_ranks(tmp_path):
    identity, tokens, world = {"model_revision": "fixture", "runtime": VERSION}, [1, 2, 3, 4], 2
    for rank in range(world):
        # File-protocol fixture only: buffer gather/scatter is tested separately.
        snapshot = {"rank": rank, "world": world, "prefix_length": len(tokens), "runtime": VERSION,
                    "signature": [{"visit": 0, "heads": 1, "window": 4}]}
        save_rank(tmp_path, "prefix4", snapshot, identity, digest(tokens))
    return tmp_path, identity, tokens, world


def test_scheduler_all_groups_n_minus_one_then_one_native_token(completed_ranks):
    root, identity, tokens, world = completed_ranks
    planner = SchedulerPlans(root, identity, world)
    request = NS(request_id="loaded", prompt_token_ids=tokens + [5], num_prompt_tokens=5, num_computed_tokens=4,
                 kv_transfer_params={"inkling_action": "load", "inkling_artifact": "prefix4"})
    assert planner.matched(request, 0) == (4, False)
    blocks = NS(blocks=([NS(block_id=2), NS(block_id=3)], [NS(block_id=0), NS(block_id=4)]))
    planner.allocated(request, blocks, 4)
    loads, captures = planner.drain(NS(num_scheduled_tokens={"loaded": 1}))
    assert not captures and loads["loaded"].block_ids == ((2, 3), (0, 4))
    assert loads["loaded"].native_tokens == 1 and len(loads["loaded"].receipts) == world
    assert planner.drain(NS(num_scheduled_tokens={})) == ({}, {})
    held, reply = planner.finished(request, ())
    assert held is False and reply == {"inkling_loaded": "prefix4", "injected_tokens": 4, "native_prompt_tokens": 1,
                                      "internal_request_id": request.request_id}
    for receipt in loads["loaded"].receipts:
        assert load_rank(root, "prefix4", receipt)["rank"] == receipt["rank"]


def test_capture_holds_all_hybrid_groups_and_refuses_postdecode(completed_ranks):
    root, identity, tokens, world = completed_ranks
    planner = SchedulerPlans(root, identity, world)
    request = NS(request_id="capture", prompt_token_ids=tokens, num_prompt_tokens=4, num_computed_tokens=4,
                 sampling_params=NS(max_tokens=1),
                 kv_transfer_params={"inkling_action": "capture", "inkling_artifact": "fresh"})
    ids = ([1, 2], [0, 3], [0, 4])
    held, reply = planner.finished(request, ids)
    assert held is True and reply["prefix_length"] == 4
    _, captures = planner.drain(NS(num_scheduled_tokens={}))
    assert captures["capture"].block_ids == ((1, 2), (0, 3), (0, 4))
    assert captures["capture"].prefix_sha256 == digest(tokens)
    request.num_computed_tokens = 5
    with pytest.raises(ValueError, match="prompt-only cache"):
        planner.finished(request, ids)


def test_missing_truncated_wrong_prefix_and_changed_rank_fail_closed(completed_ranks):
    root, identity, tokens, world = completed_ranks
    good = verify_ranks(root, "prefix4", identity, len(tokens), digest(tokens), world)
    with pytest.raises(ValueError, match="provenance/prefix/TP"):
        verify_ranks(root, "prefix4", identity, len(tokens), digest([9, 8, 7, 6]), world)
    with pytest.raises(ValueError, match="provenance/prefix/TP"):
        verify_ranks(root, "prefix4", identity, len(tokens), digest(tokens), 3)
    _, rank_receipt = rank_paths(root, "prefix4", 1)
    held = rank_receipt.with_suffix(".held")
    rank_receipt.rename(held)
    with pytest.raises(ValueError, match="missing completed TP rank"):
        verify_ranks(root, "prefix4", identity, len(tokens), digest(tokens), world)
    held.rename(rank_receipt)
    path, _ = rank_paths(root, "prefix4", 1)
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="truncated or digest"):
        verify_ranks(root, "prefix4", identity, len(tokens), digest(tokens), world)
    with pytest.raises(ValueError, match="changed before load"):
        load_rank(root, "prefix4", good[1])


def test_scheduler_refuses_local_hits_wrong_extent_or_extra_tail(completed_ranks):
    root, identity, tokens, world = completed_ranks
    planner = SchedulerPlans(root, identity, world)
    request = NS(request_id="load", prompt_token_ids=tokens + [5], num_prompt_tokens=5, num_computed_tokens=4,
                 kv_transfer_params={"inkling_action": "load", "inkling_artifact": "prefix4"})
    with pytest.raises(ValueError, match="zero local hits"):
        planner.matched(request, 1)
    with pytest.raises(ValueError, match="exactly N-1"):
        planner.allocated(request, NS(blocks=()), 3)
    planner.allocated(request, NS(blocks=([NS(block_id=1)],)), 4)
    with pytest.raises(ValueError, match="exactly one native token"):
        planner.drain(NS(num_scheduled_tokens={"load": 2}))


def test_tp_layout_receipts_must_match(completed_ranks):
    root, identity, tokens, world = completed_ranks
    _, path = rank_paths(root, "prefix4", 1)
    receipt = json.loads(path.read_text())
    receipt["layout_sha256"] = "different-head-count"
    path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="TP ranks disagree"):
        verify_ranks(root, "prefix4", identity, len(tokens), digest(tokens), world)


def test_atomic_rank_completion_no_silent_reuse_and_safe_names(completed_ranks):
    root, identity, tokens, world = completed_ranks
    with pytest.raises(ValueError, match="already exists"):
        save_rank(root, "prefix4", {"rank": 0, "world": world}, identity, digest(tokens))
    assert not list(root.glob("*.tmp"))
    for name in ("../escape", "", "/absolute", ".."):
        with pytest.raises(ValueError, match="artifact name"):
            artifact_name({"inkling_artifact": name})


def test_logprob_gate_requires_support_top1_and_tolerance():
    reference = {1: NS(logprob=-0.2), 2: NS(logprob=-1.7)}
    assert compare_logprobs(reference, reference, atol=0)["pass"]
    assert not compare_logprobs(reference, {1: NS(logprob=-0.2)}, atol=1)["pass"]
    assert not compare_logprobs(reference, {1: NS(logprob=-0.5), 2: NS(logprob=-1.7)}, atol=0.01)["pass"]
    with pytest.raises(ValueError, match="nonfinite"):
        compare_logprobs(reference, {1: NS(logprob=float("nan"))}, atol=1)


def test_pinned_upstream_callback_contract_when_source_available():
    root = os.environ.get("INKLING_VLLM_SOURCE_ROOT")
    if root is None:
        pytest.skip("needs explicitly supplied pinned source tree; no runtime API is mocked")
    root = Path(root)
    upstream = ast.parse((root / "distributed/kv_transfer/kv_connector/v1/base.py").read_text())
    actual = ast.parse((Path(__file__).resolve().parents[2] / "kvt_vllm/inkling_connector.py").read_text())
    connector = next(node for node in actual.body if isinstance(node, ast.ClassDef) and node.name == "InklingNativeConnector")
    methods = {node.name: node for node in connector.body if isinstance(node, ast.FunctionDef)}
    for cls in upstream.body:
        if isinstance(cls, ast.ClassDef) and cls.name in ("KVConnectorBase_V1", "SupportsHMA"):
            for node in cls.body:
                if isinstance(node, ast.FunctionDef) and any(isinstance(d, ast.Name) and d.id == "abstractmethod"
                                                           for d in node.decorator_list):
                    assert node.name in methods
                    ours = methods[node.name]
                    assert [arg.arg for arg in ours.args.args] == [arg.arg for arg in node.args.args]
    config_source = (root / "models/inkling2/configs.py").read_text()
    assert "def num_layer_visits(" in config_source
    groups = (root / "v1/kv_cache_interface.py").read_text()
    assert "kv_cache_specs: dict[str, KVCacheSpec]" in groups and "def transfer_group_ids(" in groups
    scheduler = (root / "v1/core/sched/scheduler.py").read_text()
    assert "get_blocks(request_id)" in scheduler and "request_finished_all_groups(" in scheduler
    # Record the inspected build in test output under --show-capture, not a runtime claim.
    print(json.dumps({"source_contract": VERSION, "abstract_callbacks_checked": True}))
