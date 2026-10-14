from __future__ import annotations

import copy
import inspect
import sys
from pathlib import Path
from typing import Any, cast

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
CAMPAIGN = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "research"))
sys.path.insert(0, str(CAMPAIGN))

from transformers import Qwen2Config, Qwen2ForCausalLM  # noqa: E402
from transformers.masking_utils import AttentionMaskInterface  # noqa: E402
from transformers.modeling_utils import AttentionInterface  # noqa: E402
from router.research.real_kv_transfer.cross_family_prefill import CacheTranslator  # noqa: E402

import attention_recompute_v1 as attention  # noqa: E402
import canonical_mapper  # noqa: E402
import long_context_runtime_v2 as runtime_v2  # noqa: E402
import long_context_runtime_v3 as runtime_v3  # noqa: E402
import long_context_evaluation_adapter_v3 as adapter_module  # noqa: E402
import streamed_mapper  # noqa: E402
from audit_evaluation_v2 import validate_arm_trace  # noqa: E402
from long_context_evaluation_adapter_v2 import LongContextEvaluationAdapterV2  # noqa: E402
from long_context_evaluation_adapter_v3 import (  # noqa: E402
    ARMS,
    TRANSFER_ARMS,
    LongContextEvaluationAdapterV3,
)
from test_long_context_evaluation_adapter import TickClock, ToyTokenizer, case  # noqa: E402


class Tokenizer(ToyTokenizer):
    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return " ".join(
            self.inverse.get(token, f"token-{token}")
            for token in ids
            if not (skip_special_tokens and token == 2)
        )


def config(*, target: bool) -> Qwen2Config:
    result = Qwen2Config(
        vocab_size=16, hidden_size=16, intermediate_size=24,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=65536 if target else 131072,
        attention_dropout=0.0, eos_token_id=[2], pad_token_id=0,
        rope_scaling={"rope_type": "yarn", "factor": 2.0,
                      "original_max_position_embeddings": 32768} if target else None,
    )
    result._attn_implementation = "sdpa"
    return result


def adapters(mode: Any = "sparse", *, events: list[str] | None = None,
             dtype: torch.dtype = torch.float32):
    attention.register_attention_recompute()
    torch.manual_seed(731)
    source = cast(Any, Qwen2ForCausalLM(config(target=False))).to(dtype=dtype)
    target = cast(Any, Qwen2ForCausalLM(config(target=True))).to(dtype=dtype)
    cast(Any, target).hf_device_map = {
        "model.embed_tokens": "cpu", "model.layers.0": "cpu",
        "model.layers.1": "cpu", "model.norm": "cpu", "lm_head": "cpu",
    }
    mapper = CacheTranslator(2, 16, 2, 16, rank=3)
    with torch.no_grad():
        mapper.down.normal_(std=0.03)
        mapper.up.normal_(std=0.03)
    alias_target = copy.deepcopy(target)
    alias_target.config._attn_implementation = attention.ATTENTION_ALIAS
    old_runtime = runtime_v2.LongContextRuntime(source, target, mapper)
    new_runtime = runtime_v3.LongContextRuntime(
        copy.deepcopy(source), alias_target, copy.deepcopy(mapper))
    old = LongContextEvaluationAdapterV2(
        old_runtime, Tokenizer(), Tokenizer(), alignment_mode=mode,
        token_chunk_size=2, dense_target_chunk_size=2, clock=TickClock())
    new = LongContextEvaluationAdapterV3(
        new_runtime, Tokenizer(), Tokenizer(), alignment_mode=mode,
        token_chunk_size=2, dense_target_chunk_size=2, clock=TickClock(),
        event_hook=None if events is None else events.append)
    return old, new


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_actual_qwen_no_grad_alias_preserves_all_arm_outputs_and_geometry(
    arm: str, dtype: torch.dtype,
) -> None:
    events: list[str] = []
    old, new = adapters("dense" if arm == "dense" else "sparse", events=events, dtype=dtype)
    original = old.evaluate_case(case(), arm, instrument=arm not in {"native", "dense", "sparse"})
    before = attention.attention_recompute_counters()
    actual = new.evaluate_case(case(), arm, instrument=arm not in {"native", "dense", "sparse"})
    after = attention.attention_recompute_counters()
    assert actual["schema_version"] == adapter_module.SCHEMA_VERSION
    assert {key: value for key, value in actual.items() if key != "schema_version"} == {
        key: value for key, value in original.items() if key != "schema_version"}
    expected_calls = 2 * len(actual["target_forward_lengths"])
    assert after["wrapper_calls"] - before["wrapper_calls"] == expected_calls
    assert after["delegated_calls"] - before["delegated_calls"] == expected_calls
    for field in ("checkpointed_calls", "kernel_forward_calls", "kernel_recompute_calls"):
        assert after[field] == before[field]
    validate_arm_trace(
        actual, arm=arm,
        geometry={"source_tokens": 3, "wrong_source_tokens": 3,
                  "target_prefix_tokens": 3, "wrong_target_prefix_tokens": 3,
                  "suffix_tokens": 1, "empty_tokens": 1},
        max_new_tokens=8, expected_eos_ids=[2])
    assert events[:2] == ["cold_metadata_reset", "first_logit_timer_start"]
    assert events[-1] == "first_logit_ready"
    if arm in TRANSFER_ARMS:
        assert events[2:4] == ["source_capture_start", "source_capture_end"]
    else:
        assert "source_capture_start" not in events
    assert all(parameter.grad is None for model in (
        new.runtime.source, new.runtime.target, new.runtime.mapper)
        for parameter in model.parameters())
    assert new._case_metadata == {"receipt": actual["cold_metadata_receipt"]}


def test_actual_qwen_dense_sparse_and_native_split_terminal_parity() -> None:
    _, sparse = adapters()
    _, dense = adapters("dense")
    rows = {arm: adapter.evaluate_case(case(), arm)
            for arm, adapter in (("dense", dense), ("sparse", sparse),
                                 ("native", sparse), ("split_native", sparse))}
    for left, right in (("dense", "sparse"), ("native", "split_native")):
        for field in ("generated_ids", "generated_ids_with_terminal", "terminal_token_id",
                      "answer", "terminated"):
            assert rows[left][field] == rows[right][field]


@pytest.mark.parametrize("terminal_first", [False, True])
def test_actual_attention_keeps_explicit_terminal_trace(terminal_first: bool) -> None:
    _, adapter = adapters()
    calls = 0

    # Only the public tiny LM head is scripted. Actual attention/cache construction
    # still runs, exercising terminal-first and answer-then-terminal row geometry.
    def head_hook(_module, _inputs, output):
        nonlocal calls
        calls += 1
        logits = torch.full_like(output, -9.0)
        logits[..., 2 if terminal_first or calls > 1 else 7] = 9.0
        return logits

    handle = adapter.runtime.target.lm_head.register_forward_hook(head_hook)
    try:
        row = adapter.evaluate_case(case(), "sparse")
    finally:
        handle.remove()
    assert row["generated_ids"] == ([] if terminal_first else [7])
    assert row["generated_ids_with_terminal"] == ([2] if terminal_first else [7, 2])
    assert row["terminal_token_id"] == 2 and row["terminated"] is True
    assert row["target_forward_lengths"] == ([1] if terminal_first else [1, 1])
    assert row["final_cache_tokens"] == (4 if terminal_first else 5)


def test_cache_helpers_are_v3_canonical_without_legacy_mapper(monkeypatch) -> None:
    assert runtime_v3.iter_layer_chunks is canonical_mapper.iter_layer_chunks
    body = inspect.unwrap(LongContextEvaluationAdapterV3.evaluate_case).__globals__
    assert body["build_mapped_cache_chunked"] is runtime_v3.build_mapped_cache_chunked
    assert body["_mapped_chunk_to_kv"] is runtime_v3._mapped_chunk_to_kv
    assert body["_unrotated_content_chunk"] is runtime_v3._unrotated_content_chunk
    calls = []
    original = canonical_mapper.iter_layer_chunks

    def spy(*args, **kwargs):
        calls.append(True)
        yield from original(*args, **kwargs)

    def forbidden(*_args, **_kwargs):
        raise AssertionError("legacy mapper used")

    monkeypatch.setattr(runtime_v3, "iter_layer_chunks", spy)
    monkeypatch.setattr(streamed_mapper, "iter_layer_chunks", forbidden)
    for arm in ("dense", "sparse", "wrong_source", "source_zero", "target_zero"):
        _, adapter = adapters("dense" if arm == "dense" else "sparse")
        before = len(calls)
        row = adapter.evaluate_case(case(), arm)
        assert row["source_prefill_performed"] is True
        assert len(calls) - before == (0 if arm == "target_zero" else 1)


def test_cold_reset_and_fresh_source_are_repeated_without_retained_tensors() -> None:
    events = []
    _, adapter = adapters(events=events)
    source_inputs = []

    def capture(_module, _args, kwargs):
        assert not torch.is_grad_enabled()
        source_inputs.append(kwargs["input_ids"].tolist())
        assert events[-1] == "source_capture_start"

    handle = adapter.runtime.source.register_forward_pre_hook(capture, with_kwargs=True)
    try:
        one = adapter.evaluate_case(case(), "sparse")
        two = adapter.evaluate_case(case(), "wrong_source")
    finally:
        handle.remove()
    assert source_inputs == [[[3, 4, 5]], [[9, 10, 11]]]
    assert one["cold_metadata_receipt"]["generation"] == 1
    assert two["cold_metadata_receipt"]["generation"] == 2
    assert two["cold_metadata_receipt"]["previous_case_metadata_cleared"] is True
    assert adapter._case_metadata == {"receipt": two["cold_metadata_receipt"]}


@pytest.mark.parametrize("mutation,match", [
    (lambda a: setattr(a.runtime.source.config, "_attn_implementation", attention.ATTENTION_ALIAS), "source.*SDPA"),
    (lambda a: setattr(a.runtime.target.config, "_attn_implementation", "sdpa"), "receiver.*alias"),
    (lambda a: a.runtime.target.train(), "eval mode"),
    (lambda a: a.runtime.source.requires_grad_(True), "frozen"),
    (lambda a: setattr(a.runtime.target.config, "attention_dropout", 0.1), "dropout"),
    (lambda a: setattr(a.runtime.target.config, "max_position_embeddings", 32768), "configuration"),
    (lambda a: a.runtime.target.config.rope_scaling.update(factor=4.0), "configuration"),
    (lambda a: setattr(a.runtime.target.generation_config, "eos_token_id", [3]), "configuration"),
    (lambda a: a.runtime.target.hf_device_map.update(lm_head="meta"), "placement"),
])
def test_runtime_drift_refuses_before_timing_or_any_forward(mutation, match: str) -> None:
    events = []
    _, adapter = adapters(events=events)
    mutation(adapter)
    with pytest.raises(ValueError if match != "placement" else RuntimeError, match=match):
        adapter.evaluate_case(case(), "native")
    assert events == []


@pytest.mark.parametrize("registry", [AttentionInterface, AttentionMaskInterface])
def test_missing_or_replaced_alias_refused_without_repair(monkeypatch, registry) -> None:
    _, adapter = adapters()
    monkeypatch.setitem(registry._global_mapping, attention.ATTENTION_ALIAS, lambda: None)
    with pytest.raises(ValueError, match="exact registered attention and SDPA mask"):
        adapter.evaluate_case(case(), "native")


def test_post_forward_config_change_is_refused_before_row_export() -> None:
    _, adapter = adapters()

    def mutate(_module, _inputs, _output):
        adapter.runtime.target.config.max_position_embeddings = 32768

    handle = adapter.runtime.target.register_forward_hook(mutate)
    try:
        with pytest.raises(ValueError, match="configuration changed"):
            adapter.evaluate_case(case(), "native")
    finally:
        handle.remove()


def test_metadata_binds_actual_configs_method_and_no_admission_claim() -> None:
    _, adapter = adapters()
    proof = adapter.runtime_provenance()
    assert proof["production_admission_verified"] is False
    assert proof["evaluation_uses_no_grad"] is True
    assert proof["source_attention"] == "sdpa"
    assert proof["target_attention"] == attention.ATTENTION_ALIAS
    assert proof["attention_registration"]["mask_is_sdpa_mask"] is True
    assert proof["method_source_sha256"] == adapter_module.METHOD_SOURCE_SHA256
    assert proof["target_max_position_embeddings"] == 65536
    assert proof["target_rope_scaling"]["factor"] == 2.0
    assert proof["target_eos_token_ids"] == [2]
    proof["target_rope_scaling"]["factor"] = 4
    assert adapter.runtime_provenance()["target_rope_scaling"]["factor"] == 2.0


def test_old_runtime_cannot_silently_enter_v3() -> None:
    old, _ = adapters()
    with pytest.raises(ValueError, match="runtime-v3 instance"):
        LongContextEvaluationAdapterV3(cast(Any, old.runtime), Tokenizer(), Tokenizer(), alignment_mode="sparse")


def test_relocated_or_modified_method_file_refused(monkeypatch, tmp_path: Path) -> None:
    old, adapter = adapters()
    relocated = tmp_path / "canonical_mapper.py"
    relocated.write_bytes(Path(canonical_mapper.__file__).read_bytes())
    monkeypatch.setattr(canonical_mapper, "__file__", str(relocated))
    with pytest.raises(ValueError, match="source origin/hash"):
        adapter.runtime_provenance()
    # A current v3 runtime still cannot bypass source admission at construction.
    with pytest.raises(ValueError, match="source origin/hash"):
        LongContextEvaluationAdapterV3(adapter.runtime, old.source_tokenizer,
                                       old.target_tokenizer, alignment_mode="sparse")


def test_reviewed_method_digest_mismatch_is_refused(monkeypatch) -> None:
    _, adapter = adapters()
    monkeypatch.setitem(adapter_module.METHOD_SOURCE_SHA256, "canonical_mapper.py", "0" * 64)
    with pytest.raises(ValueError, match="source origin/hash"):
        adapter.runtime_provenance()


@pytest.mark.parametrize("registry", [AttentionInterface, AttentionMaskInterface])
def test_standard_sdpa_cannot_be_replaced_even_if_alias_is_consistent(monkeypatch, registry) -> None:
    _, adapter = adapters()
    def replacement():
        return None
    monkeypatch.setitem(registry._global_mapping, "sdpa", replacement)
    if registry is AttentionMaskInterface:
        monkeypatch.setitem(registry._global_mapping, attention.ATTENTION_ALIAS, replacement)
    with pytest.raises(ValueError, match="original SDPA attention and mask"):
        adapter.evaluate_case(case(), "native")
