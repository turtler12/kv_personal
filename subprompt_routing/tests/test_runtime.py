# pyright: reportMissingImports=false
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from subprompt_routing.runtime import Backend, ModelSpec, Transfer, synchronize


class TinyTokenizer:
    eos_token_id = 63
    special_tokens_map = {"eos_token": "<eos>"}

    def get_vocab(self) -> dict[str, int]:
        return {str(index): index for index in range(64)}

    def decode(self, ids: list[int], *, skip_special_tokens: bool) -> str:
        del skip_special_tokens
        return " ".join(str(item) for item in ids)

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        del add_special_tokens
        parts = text.split()
        return [int(part) for part in parts]


def test_synchronization_does_not_touch_unselected_devices(monkeypatch):
    synchronized = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: synchronized.append(str(device)))
    monkeypatch.setattr(torch.mps, "synchronize", lambda: synchronized.append("mps"))
    synchronize("cuda:2", "cuda:2", "cpu")
    assert synchronized == ["cuda:2"]


def _backend(*, model_id: str = "tiny/qwen", revision: str = "a" * 40,
             attention_implementation: str = "sdpa") -> Backend:
    torch.manual_seed(7)
    config = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=128,
        rope_theta=1_000_000.0,
        eos_token_id=63,
    )
    model = Qwen3ForCausalLM(config)
    return Backend(
        ModelSpec(model_id, revision),
        "cpu",
        dtype="float32",
        attention_implementation=attention_implementation,
        model=model,
        tokenizer=TinyTokenizer(),
    )


@pytest.mark.parametrize("implementation", ["sdpa", "eager"])
def test_attention_backend_selection_is_applied_to_injected_model(implementation: str) -> None:
    backend = _backend(attention_implementation=implementation)
    assert backend.attention_implementation == implementation
    assert backend.model.config._attn_implementation == implementation
    backend.prefill([1, 2, 3])


def test_invalid_attention_backend_is_rejected_before_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    monkeypatch.setattr(
        "transformers.AutoTokenizer.from_pretrained",
        lambda *_args, **_kwargs: calls.append("tokenizer"),
    )
    monkeypatch.setattr(
        "transformers.AutoModelForCausalLM.from_pretrained",
        lambda *_args, **_kwargs: calls.append("model"),
    )
    with pytest.raises(ValueError, match="attention_implementation"):
        Backend(ModelSpec("tiny/qwen", "a" * 40), "cpu",
                dtype="float32", attention_implementation="flash_attention_2")
    assert calls == []


def test_attention_backend_is_forwarded_during_checkpoint_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded = []
    torch.manual_seed(7)
    model = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
    ))
    monkeypatch.setattr(
        "transformers.AutoTokenizer.from_pretrained",
        lambda *_args, **_kwargs: TinyTokenizer(),
    )

    def load_model(*_args, **kwargs):
        loaded.append(kwargs)
        model.set_attn_implementation(kwargs["attn_implementation"])
        return model

    monkeypatch.setattr("transformers.AutoModelForCausalLM.from_pretrained", load_model)
    backend = Backend(
        ModelSpec("tiny/qwen", "a" * 40), "cpu", dtype="float32",
        attention_implementation="eager",
    )
    assert loaded[0]["attn_implementation"] == "eager"
    assert backend.attention_implementation == "eager"


def test_checkpoint_load_rejects_attention_backend_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
    ))
    monkeypatch.setattr(
        "transformers.AutoTokenizer.from_pretrained",
        lambda *_args, **_kwargs: TinyTokenizer(),
    )
    monkeypatch.setattr(
        "transformers.AutoModelForCausalLM.from_pretrained",
        lambda *_args, **_kwargs: model,
    )
    with pytest.raises(ValueError, match="loader selected attention implementation"):
        Backend(
            ModelSpec("tiny/qwen", "a" * 40), "cpu", dtype="float32",
            attention_implementation="eager",
        )


def _make_forward_nonfinite(
    backend: Backend,
    monkeypatch: pytest.MonkeyPatch,
    *,
    on_call: int,
    vocab_index: int = 0,
) -> None:
    original = backend.model.forward
    calls = 0

    def forward(*args, **kwargs):
        nonlocal calls
        calls += 1
        outputs = original(*args, **kwargs)
        if calls == on_call:
            logits = outputs.logits.clone()
            logits[0, -1, vocab_index] = torch.nan
            outputs.logits = logits
        return outputs

    monkeypatch.setattr(backend.model, "forward", forward)


def test_prefill_rejects_nonfinite_last_position_logits(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = _backend()
    _make_forward_nonfinite(backend, monkeypatch, on_call=1)
    with pytest.raises(FloatingPointError, match="non-finite last-position logits"):
        backend.prefill([1, 2, 3])


def test_generate_rejects_nonfinite_first_logits(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = _backend()
    prefix = backend.prefill([1, 2, 3])
    _make_forward_nonfinite(backend, monkeypatch, on_call=1)
    with pytest.raises(FloatingPointError, match="past_length=3"):
        backend.generate(prefix, [4], max_new_tokens=2)


def test_generate_rejects_nonfinite_late_logits(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = _backend()
    prefix = backend.prefill([1, 2, 3])
    _make_forward_nonfinite(backend, monkeypatch, on_call=2)
    with pytest.raises(FloatingPointError, match="input_tokens=1"):
        backend.generate(prefix, [4], max_new_tokens=3)


def test_choice_rejects_nonfinite_logits_outside_selected_options(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = _backend()
    prefix = backend.prefill([1, 2, 3])
    _make_forward_nonfinite(backend, monkeypatch, on_call=1, vocab_index=0)
    with pytest.raises(FloatingPointError, match="attention=sdpa"):
        backend.choose(prefix, [4], ["7", "8"])


def test_forks_share_prefix_then_advance_without_mutating_siblings() -> None:
    backend = _backend()
    snapshot = backend.prefill([1, 2, 3, 4])
    left = snapshot.fork()
    right = snapshot.fork()
    left_pairs_before = left.to_legacy_cache()
    right_pairs_before = right.to_legacy_cache()

    assert left_pairs_before[0][0].data_ptr() == snapshot.pairs[0][0].data_ptr()
    assert right_pairs_before[0][0].data_ptr() == snapshot.pairs[0][0].data_ptr()
    key = torch.zeros(1, 2, 1, 8)
    value = torch.zeros(1, 2, 1, 8)
    left.update(key, value, 0)

    assert left.get_seq_length(0) == 5
    assert right.get_seq_length(0) == 4
    assert snapshot.pairs[0][0].shape[-2] == 4
    assert right.to_legacy_cache()[0][0].data_ptr() == snapshot.pairs[0][0].data_ptr()


def test_cached_generation_matches_full_context_and_has_no_off_by_one() -> None:
    backend = _backend()
    prefix_ids = [1, 2, 3, 4]
    suffix_ids = [5, 6]
    snapshot = backend.prefill(prefix_ids)
    cached = backend.generate(snapshot, suffix_ids, max_new_tokens=4)

    full_snapshot = backend.prefill(prefix_ids + suffix_ids)
    # The final suffix token must be supplied once to turn the full-prefix cache
    # into the same first-token prediction point as cached generation.
    reference_prefix = backend.prefill(prefix_ids + suffix_ids[:-1])
    full = backend.generate(reference_prefix, [suffix_ids[-1]], max_new_tokens=4)

    assert cached["token_ids"] == full["token_ids"]
    assert cached["generated_tokens"] == 4
    assert cached["cache_length"] == len(prefix_ids) + len(suffix_ids) + 3
    assert full_snapshot.length == len(prefix_ids) + len(suffix_ids)


def test_generate_one_token_does_not_consume_emitted_token() -> None:
    backend = _backend()
    snapshot = backend.prefill([1, 2, 3])
    result = backend.generate(snapshot, [4, 5], max_new_tokens=1)

    assert result["generated_tokens"] == 1
    assert result["cache_length"] == 5
    assert result["consumed_tokens"] == 2
    assert result["pending_token_id"] == result["token_ids"][-1]
    assert isinstance(result["first_token_at"], float)
    assert result["first_token_at"] > 0
    assert result["truncated"] is True
    assert result["stopped_on_eos"] is False


def test_zero_generation_does_not_run_or_claim_truncation() -> None:
    backend = _backend()
    snapshot = backend.prefill([1, 2, 3])
    calls_before = backend.metrics()["forward_calls"]
    result = backend.generate(snapshot, [4], max_new_tokens=0)

    assert result["token_ids"] == []
    assert result["pending_token_id"] is None
    assert result["first_token_at"] is None
    assert result["truncated"] is False
    assert result["stopped_on_eos"] is False
    assert backend.metrics()["forward_calls"] == calls_before


def test_empty_prefill_supports_no_context_control() -> None:
    backend = _backend()
    empty = backend.prefill([])
    result = backend.generate(empty, [4, 5], max_new_tokens=2)

    assert empty.length == 0
    assert empty.pairs == ()
    assert result["cache_length"] == 3


def test_transfer_rejects_mapper_identity_before_packing(monkeypatch: pytest.MonkeyPatch) -> None:
    source = _backend(model_id="source/qwen", revision="1" * 40)
    target = _backend(model_id="target/qwen", revision="2" * 40)
    artifact = SimpleNamespace(
        source_model_id="wrong/qwen",
        source_revision="1" * 40,
        target_model_id="target/qwen",
        target_revision="2" * 40,
    )
    monkeypatch.setattr("subprompt_routing.runtime.load_mapper_artifact", lambda *args, **kwargs: artifact)

    with pytest.raises(ValueError, match="source identity"):
        Transfer(source, target, "/tmp/not-read.safetensors")


def test_direct_approximate_transfer_is_explicit_and_flops_are_recorded() -> None:
    source = _backend(model_id="source/qwen", revision="1" * 40)
    target = _backend(model_id="target/qwen", revision="2" * 40)
    prefix = source.prefill([1, 2, 3])
    edge = Transfer(source, target, None)
    mapped = edge.apply(prefix)
    result = target.generate(mapped, [4], max_new_tokens=2)

    assert mapped.identity.cache_kind == "direct_approximate"
    assert mapped.identity.model_id == "target/qwen"
    assert result["generated_tokens"] == 2
    assert source.metrics()["model_forward_flops"] > 0
    assert target.metrics()["model_forward_flops"] > 0
    assert edge.metrics()["applications"] == 1


def test_same_checkpoint_direct_reuse_is_labeled_exact_and_chaining_is_rejected() -> None:
    source = _backend(model_id="same/qwen", revision="3" * 40)
    target = _backend(model_id="same/qwen", revision="3" * 40)
    edge = Transfer(source, target, None)
    native = source.prefill([1, 2, 3])
    transferred = edge.apply(native)

    assert transferred.identity.cache_kind == "exact_same_checkpoint"
    with pytest.raises(ValueError, match="chaining is disabled"):
        edge.apply(transferred)


def test_closed_choice_selects_only_labels_and_preserves_prefix() -> None:
    source = _backend(model_id="same/qwen", revision="4" * 40)
    target = _backend(model_id="same/qwen", revision="4" * 40)
    native = source.prefill([1, 2, 3])
    original_pointers = tuple(key.data_ptr() for key, _ in native.pairs)

    native_result = source.choose(native, [4, 5], ["7", "8", "9"])
    transferred = Transfer(source, target, None).apply(native)
    transferred_result = target.choose(transferred, [4, 5], ["7", "8", "9"])

    assert native_result["text"] in {"7", "8", "9"}
    assert set(native_result["choice_scores"]) == {"7", "8", "9"}
    assert native_result["token_ids"] == [int(native_result["text"])]
    assert native_result["cache_length"] == 5
    assert native_result["consumed_tokens"] == 2
    assert native_result["pending_token_id"] == native_result["token_ids"][0]
    assert native_result["stop_reason"] == "choice_complete"
    assert native_result["truncated"] is False
    assert transferred_result["text"] == native_result["text"]
    assert tuple(key.data_ptr() for key, _ in native.pairs) == original_pointers
    assert all(key.shape[-2] == 3 for key, _ in native.pairs)


def test_closed_choice_requires_unique_single_token_labels() -> None:
    backend = _backend()
    prefix = backend.prefill([1, 2, 3])

    with pytest.raises(ValueError, match="unique"):
        backend.choose(prefix, [4], ["7", "7"])
    with pytest.raises(ValueError, match="exactly one token"):
        backend.choose(prefix, [4], ["7 8", "9"])
