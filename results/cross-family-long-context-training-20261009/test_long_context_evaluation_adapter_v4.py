from __future__ import annotations

import ast
import copy
import inspect
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
CAMPAIGN = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "research"))
sys.path.insert(0, str(CAMPAIGN))

import attention_recompute_v1 as attention  # noqa: E402
import long_context_runtime_v3 as runtime_v3  # noqa: E402
import long_context_runtime_v7 as runtime_v7  # noqa: E402
import long_context_evaluation_adapter_v3 as previous  # noqa: E402
import long_context_evaluation_adapter_v4 as adapter_module  # noqa: E402
from audit_evaluation_v2 import validate_arm_trace  # noqa: E402
from test_long_context_evaluation_adapter import TickClock, case  # noqa: E402
from test_long_context_evaluation_adapter_v3 import Tokenizer, adapters  # noqa: E402
from test_long_context_runtime_v6 import _hooked_target  # noqa: E402


@pytest.fixture(autouse=True)
def default_bf16_policy():
    previous_flag = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    yield
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = previous_flag


def tiny_adapters(monkeypatch, *, mode: adapter_module.AlignmentMode = "sparse",
                  dtype=torch.float32, events=None):
    _, baseline = adapters(mode, dtype=dtype)
    candidate_runtime = runtime_v7.LongContextRuntime(
        copy.deepcopy(baseline.runtime.source), copy.deepcopy(baseline.runtime.target),
        copy.deepcopy(baseline.runtime.mapper))
    # Tiny CPU inference compares real Qwen attention/cache/math. Its two CPU
    # layers cannot satisfy the separate 80-layer physical CUDA admission proof.
    # That proof is exercised without this mock by the metadata tests below.
    monkeypatch.setattr(adapter_module, "_rebalanced_binding", lambda runtime: {
        "cpu_fixture_only": True, "placement": copy.deepcopy(runtime.target_device_map)})
    candidate = adapter_module.LongContextEvaluationAdapterV4(
        candidate_runtime, Tokenizer(), Tokenizer(), alignment_mode=mode,
        token_chunk_size=2, dense_target_chunk_size=2, clock=TickClock(),
        event_hook=None if events is None else events.append)
    return baseline, candidate


@pytest.mark.parametrize("arm", adapter_module.ARMS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_actual_qwen_preserves_all_numerical_and_timed_row_fields(monkeypatch, arm, dtype):
    events = []
    baseline, candidate = tiny_adapters(
        monkeypatch, mode="dense" if arm == "dense" else "sparse", dtype=dtype, events=events)
    original = baseline.evaluate_case(case(), arm, instrument=True)
    before = attention.attention_recompute_counters()
    actual = candidate.evaluate_case(case(), arm, instrument=True)
    after = attention.attention_recompute_counters()
    assert actual["schema_version"] == adapter_module.SCHEMA_VERSION
    assert {k: v for k, v in actual.items() if k != "schema_version"} == {
        k: v for k, v in original.items() if k != "schema_version"}
    calls = 2 * len(actual["target_forward_lengths"])
    assert after["wrapper_calls"] - before["wrapper_calls"] == calls
    assert after["delegated_calls"] - before["delegated_calls"] == calls
    for key in ("checkpointed_calls", "kernel_forward_calls", "kernel_recompute_calls"):
        assert after[key] == before[key]
    validate_arm_trace(actual, arm=arm, geometry={
        "source_tokens": 3, "wrong_source_tokens": 3, "target_prefix_tokens": 3,
        "wrong_target_prefix_tokens": 3, "suffix_tokens": 1, "empty_tokens": 1},
        max_new_tokens=8, expected_eos_ids=[2])
    assert events[:2] == ["first_logit_timer_start", "cold_metadata_reset"]
    assert events[-1] == "first_logit_ready"
    if arm in adapter_module.TRANSFER_ARMS:
        assert events[2:4] == ["source_capture_start", "source_capture_end"]
    else:
        assert "source_capture_start" not in events
    assert candidate._case_metadata == {"receipt": actual["cold_metadata_receipt"]}
    assert all(p.grad is None for model in (
        candidate.runtime.source, candidate.runtime.target, candidate.runtime.mapper)
        for p in model.parameters())


@pytest.mark.parametrize("terminal_first", [False, True])
def test_explicit_terminal_id_and_cache_trace_survive_runtime_change(monkeypatch, terminal_first):
    _, candidate = tiny_adapters(monkeypatch)
    calls = 0

    def scripted_head(_module, _inputs, output):
        nonlocal calls
        calls += 1
        logits = torch.full_like(output, -9)
        logits[..., 2 if terminal_first or calls > 1 else 7] = 9
        return logits

    handle = candidate.runtime.target.lm_head.register_forward_hook(scripted_head)
    try:
        row = candidate.evaluate_case(case(), "sparse")
    finally:
        handle.remove()
    assert row["generated_ids"] == ([] if terminal_first else [7])
    assert row["generated_ids_with_terminal"] == ([2] if terminal_first else [7, 2])
    assert row["terminal_token_id"] == 2 and row["terminated"] is True
    assert row["target_forward_lengths"] == ([1] if terminal_first else [1, 1])
    assert row["final_cache_tokens"] == (4 if terminal_first else 5)


def test_fresh_source_and_cold_metadata_do_not_retain_prior_case(monkeypatch):
    _, candidate = tiny_adapters(monkeypatch)
    inputs = []

    def record(_module, _args, kwargs):
        assert not torch.is_grad_enabled()
        inputs.append(kwargs["input_ids"].tolist())

    handle = candidate.runtime.source.register_forward_pre_hook(record, with_kwargs=True)
    try:
        first = candidate.evaluate_case(case(), "sparse")
        second = candidate.evaluate_case(case(), "wrong_source")
    finally:
        handle.remove()
    assert inputs == [[[3, 4, 5]], [[9, 10, 11]]]
    assert first["cold_metadata_receipt"]["generation"] == 1
    assert second["cold_metadata_receipt"]["generation"] == 2
    assert second["cold_metadata_receipt"]["previous_case_metadata_cleared"] is True
    assert candidate._case_metadata == {"receipt": second["cold_metadata_receipt"]}


def test_cold_metadata_build_delay_is_inside_first_logit_timing(monkeypatch):
    events = []
    _, candidate = tiny_adapters(monkeypatch, events=events)
    original_reset = candidate.reset_cold_metadata

    def delayed_reset(case_id: str):
        receipt = original_reset(case_id)
        candidate.clock()
        return receipt

    monkeypatch.setattr(candidate, "reset_cold_metadata", delayed_reset)
    row = candidate.evaluate_case(case(), "sparse")
    assert row["total_first_logit_ms"] == pytest.approx(2.0)
    assert row["metadata_built_after_timer_start"] is True
    assert events[:2] == ["first_logit_timer_start", "cold_metadata_reset"]


@pytest.mark.parametrize("mutation,match", [
    (lambda a: setattr(a.runtime.target.config, "_attn_implementation", "sdpa"), "alias"),
    (lambda a: a.runtime.source.train(), "eval mode"),
    (lambda a: a.runtime.target.requires_grad_(True), "frozen"),
    (lambda a: setattr(a.runtime.target.config, "attention_dropout", .1), "dropout"),
    (lambda a: a.runtime.target.config.rope_scaling.update(factor=4), "configuration"),
    (lambda a: setattr(a.runtime.target.generation_config, "eos_token_id", [3]), "configuration"),
    (lambda a: a.runtime.target.hf_device_map.update(lm_head="meta"), "placement"),
])
def test_runtime_drift_refuses_before_timer_or_forward(monkeypatch, mutation, match):
    events = []
    _, candidate = tiny_adapters(monkeypatch, events=events)
    mutation(candidate)
    with pytest.raises((ValueError, RuntimeError), match=match):
        candidate.evaluate_case(case(), "sparse")
    assert events == []


def test_binding_changes_during_forward_refuse_post_timing(monkeypatch):
    _, candidate = tiny_adapters(monkeypatch)
    initial = copy.deepcopy(candidate._runtime_binding)
    changed = False
    monkeypatch.setattr(adapter_module, "_rebalanced_binding", lambda _runtime:
                        {**initial, "changed": True} if changed else initial)

    def mutate(_module, _args, _output):
        nonlocal changed
        changed = True

    handle = candidate.runtime.target.register_forward_hook(mutate)
    try:
        with pytest.raises(ValueError, match="rebalanced runtime binding changed"):
            candidate.evaluate_case(case(), "native")
    finally:
        handle.remove()


def test_pre_cuda_method_checks_actual_pins_without_claiming_admission(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    result = adapter_module.verify_pre_cuda_method()
    assert result["method_source_sha256"] == adapter_module.METHOD_SOURCE_SHA256
    assert result["production_admission_verified"] is False
    assert result["cuda_initialized"] is False
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    with pytest.raises(ValueError, match="precede CUDA"):
        adapter_module.verify_pre_cuda_method()
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    with pytest.raises(ValueError, match="default BF16"):
        adapter_module.verify_pre_cuda_method()


def test_method_source_hash_and_origin_are_both_required(monkeypatch, tmp_path):
    monkeypatch.setitem(adapter_module.METHOD_SOURCE_SHA256, "long_context_runtime_v7.py", "0" * 64)
    with pytest.raises(ValueError, match="origin/hash"):
        adapter_module._method_sources()
    monkeypatch.undo()
    relocated = tmp_path / "long_context_runtime_v7.py"
    relocated.write_bytes(Path(runtime_v7.__file__).read_bytes())
    monkeypatch.setattr(runtime_v7, "__file__", str(relocated))
    with pytest.raises(ValueError, match="origin/hash"):
        adapter_module._method_sources()


def test_prior_runtime_is_not_silently_admitted():
    _, prior_adapter = adapters()
    with pytest.raises(ValueError, match="runtime-v7"):
        adapter_module.LongContextEvaluationAdapterV4(
            cast(Any, prior_adapter.runtime), Tokenizer(), Tokenizer(), alignment_mode="sparse")


def _metadata_runtime() -> Any:
    """CPU metadata doubles exercise actual placement checks, not GPU behavior."""
    attention.register_attention_recompute()
    placement = runtime_v7.contiguous_rebalanced_qwen_device_map(80)

    def parameter(device):
        return SimpleNamespace(device=torch.device(f"cuda:{device}"),
                               dtype=torch.bfloat16, requires_grad=False, grad=None)

    source_parameter = parameter(0)
    source = SimpleNamespace(
        hf_device_map={"": 0}, parameters=lambda: iter([source_parameter]),
        config=SimpleNamespace(num_hidden_layers=32, _attn_implementation="sdpa"))
    target = _hooked_target()
    target.hf_device_map = dict(placement)
    target.config = SimpleNamespace(
        max_position_embeddings=65536,
        rope_scaling={"rope_type": "yarn", "factor": 2., "original_max_position_embeddings": 32768},
        num_hidden_layers=80, _attn_implementation=attention.ATTENTION_ALIAS)
    target.generation_config = SimpleNamespace(eos_token_id=[151645, 151643])
    target_parameters = {name: parameter(device) for name, device in placement.items()}
    target.parameters = lambda: iter(target_parameters.values())
    target.named_modules = lambda: iter([
        (name, SimpleNamespace(parameters=lambda p=p: iter([p])))
        for name, p in target_parameters.items()])
    runtime: Any = runtime_v7.LongContextRuntime.__new__(runtime_v7.LongContextRuntime)
    runtime.source, runtime.target = source, target
    runtime.mapper = SimpleNamespace(weight=parameter(0), down=SimpleNamespace(shape=(80, 64)))
    runtime.target_device_map = dict(placement)
    runtime.attention_recompute_provenance = attention.attention_recompute_registration()
    runtime.detached_cache_vjp_provenance = runtime_v7.vjp_policy()
    return runtime


def test_actual_binding_verifier_accepts_exact_native_mlp_and_counter_progress(monkeypatch):
    runtime = _metadata_runtime()
    initial = adapter_module._rebalanced_binding(runtime)
    assert initial["actual_target_device_map"] == runtime_v7.contiguous_rebalanced_qwen_device_map(80)
    assert initial["qwen_mlp"]["layers"] == 80
    assert initial["qwen_mlp"]["chunk_wrapper_installed"] is False
    current = attention.attention_recompute_registration()
    current["counters"] = {key: value + 80 for key, value in current["counters"].items()}
    monkeypatch.setattr(runtime_v3, "attention_recompute_registration", lambda: current)
    assert adapter_module._rebalanced_binding(runtime) == initial
    current["registered"] = False
    with pytest.raises(ValueError, match="provenance differs"):
        adapter_module._rebalanced_binding(runtime)


def test_vjp_counters_are_observed_but_excluded_from_static_inference_identity(
    monkeypatch,
):
    runtime = _metadata_runtime()
    baseline = adapter_module._rebalanced_binding(runtime)
    counters = runtime_v7.vjp_counters()
    counters.update(
        receiver_backward_calls=7,
        receiver_leaf_groups=560,
        receiver_leaf_tensors=1120,
        cotangent_tensors_cpu=1120,
        mapper_replay_chunks=4096,
        mapper_vjp_calls=4096,
        max_live_mapper_chunks=1,
    )
    monkeypatch.setattr(runtime_v7, "vjp_counters", lambda: copy.deepcopy(counters))
    assert adapter_module._rebalanced_binding(runtime) == baseline
    assert "detached_cache_vjp_counters" not in baseline


@pytest.mark.parametrize("mutation,match", [
    (lambda r: r.target_device_map.update({"model.layers.0": 2}), "configuration binding"),
    (lambda r: setattr(next(r.source.parameters()), "device", torch.device("cuda:1")), "configuration binding"),
    (lambda r: setattr(next(r.target.parameters()), "device", torch.device("cuda:2")), "parameter placement"),
    (lambda r: setattr(next(r.target.parameters()), "dtype", torch.float32), "CUDA BF16"),
    (lambda r: setattr(r.target.model.layers[0].mlp, "_qwen_mlp_chunk_v1", {}), "original/hook"),
    (lambda r: setattr(r.target.model.layers[0].mlp._hf_hook, "execution_device", 2), "original/hook"),
])
def test_actual_binding_rejects_placement_or_mlp_numerics_drift(mutation, match):
    runtime = _metadata_runtime()
    mutation(runtime)
    with pytest.raises(ValueError, match=match):
        adapter_module._rebalanced_binding(runtime)


def test_provenance_is_defensive_and_live_counters_do_not_change_static_identity(monkeypatch):
    _, candidate = tiny_adapters(monkeypatch)
    before = candidate.runtime_provenance()
    candidate.evaluate_case(case(), "native")
    after = candidate.runtime_provenance()
    assert before["attention_registration"] == after["attention_registration"]
    assert before["runtime_binding"] == after["runtime_binding"]
    assert candidate.runtime.detached_cache_vjp_provenance == runtime_v7.vjp_policy()
    assert after["detached_cache_vjp_counters"] == runtime_v7.vjp_counters()
    assert after["attention_counters"]["wrapper_calls"] > before["attention_counters"]["wrapper_calls"]
    assert after["receiver_layer_counts"] == [10, 12, 12, 12, 12, 11, 11]
    assert after["production_admission_verified"] is False
    after["runtime_binding"].clear()
    assert candidate.runtime_provenance()["runtime_binding"]


def test_cache_helpers_and_scientific_method_bodies_are_unchanged():
    assert adapter_module.build_mapped_cache_chunked is runtime_v7.build_mapped_cache_chunked
    assert adapter_module.build_mapped_cache_chunked is runtime_v3.build_mapped_cache_chunked
    for name in ("_mapped_chunk_to_kv", "_dynamic_from_fresh_layers", "_unrotated_content_chunk"):
        assert getattr(adapter_module, name) is getattr(runtime_v3, name)
    before = ast.parse(inspect.getsource(previous.LongContextEvaluationAdapterV3))
    after = ast.parse(inspect.getsource(adapter_module.LongContextEvaluationAdapterV4))
    allowed = {"__init__", "_assert_runtime", "runtime_provenance"}

    timing_statements = {
        "self._assert_runtime()",
        "receipt = self.reset_cold_metadata(case['id'])",
        "self._sync()",
        "wall_started = self.clock()",
        "self._event('first_logit_timer_start')",
    }

    def method_dump(node):
        node = copy.deepcopy(node)
        if node.name == "evaluate_case":
            width = len(timing_statements)
            starts = [index for index in range(len(node.body) - width + 1)
                      if {ast.unparse(statement)
                          for statement in node.body[index:index + width]} == timing_statements]
            assert len(starts) == 1
            start = starts[0]
            node.body[start:start + width] = [ast.Pass()]
        return ast.dump(node, include_attributes=False)

    def methods(tree):
        return {node.name: method_dump(node)
                for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
                and node.name not in allowed}

    assert methods(before) == methods(after)
