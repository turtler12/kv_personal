from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch

from dense_latent_replication.modeling import cache_to_legacy
from dense_latent_replication.runtime import (
    PROMPT_VERSION,
    content_to_cache,
    greedy_generate,
    load_model,
    native_controls,
    prefill_content,
    receiver_ids,
    source_ids,
    suffix_hidden,
    trace_prompt_ids,
)


class RecordingTokenizer:
    eos_token_id = None

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def apply_chat_template(self, messages: list[dict[str, str]], **kwargs: Any) -> torch.Tensor:
        self.calls.append({"messages": messages, **kwargs})
        text = " ".join(message["content"] for message in messages)
        values = [1 + sum(word.encode("utf-8")) % 38 for word in text.split()]
        if kwargs.get("add_generation_prompt"):
            values.append(2)
        return torch.tensor([values], dtype=torch.long)

    def decode(self, ids: list[int], **_: Any) -> str:
        return " ".join(str(value) for value in ids)


@pytest.fixture()
def tiny_qwen() -> Any:
    transformers = pytest.importorskip("transformers")
    config = transformers.Qwen3Config(
        vocab_size=41,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        max_position_embeddings=128,
        rope_theta=1_000_000.0,
    )
    torch.manual_seed(11)
    model = transformers.Qwen3ForCausalLM(config).eval()
    model.requires_grad_(False)
    return model


def test_prefill_reinjection_matches_native_and_preserves_cache_gradients(tiny_qwen: Any) -> None:
    prefix = torch.tensor([[1, 5, 9, 4]])
    suffix = torch.tensor([[7, 3]])
    with torch.no_grad():
        native_cache = tiny_qwen.model(input_ids=prefix, use_cache=True).past_key_values
        expected = suffix_hidden(tiny_qwen, suffix, native_cache)

    content = prefill_content(tiny_qwen, prefix)
    assert not content[0][0].is_inference()
    rebuilt = content_to_cache(tiny_qwen, content)
    original_length = rebuilt.get_seq_length()
    actual = suffix_hidden(tiny_qwen, suffix, rebuilt)
    assert rebuilt.get_seq_length() == original_length
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)

    trainable_content = tuple(
        (
            key.detach().clone().requires_grad_(True),
            value.detach().clone().requires_grad_(True),
        )
        for key, value in content
    )
    differentiable_cache = content_to_cache(tiny_qwen, trainable_content)
    loss = suffix_hidden(tiny_qwen, suffix, differentiable_cache).square().mean()
    loss.backward()
    for key, value in trainable_content:
        assert key.grad is not None and key.grad.abs().sum() > 0
        assert value.grad is not None and value.grad.abs().sum() > 0


@pytest.mark.parametrize(
    "suffix",
    [
        pytest.param([3, 5, 7, 9, 11, 13, 15, 17], id="aware"),
        pytest.param([2, 6, 10, 14, 18, 22, 26, 30, 34, 38], id="unaware"),
    ],
)
def test_layer_checkpointing_matches_output_cache_gradients_and_fresh_recompute(
    tiny_qwen: Any, suffix: list[int]
) -> None:
    prefix = torch.tensor([[1, 4, 8, 6]])
    base_content = prefill_content(tiny_qwen, prefix)

    def run(checkpoint_layers: bool) -> tuple[torch.Tensor, list[torch.Tensor], list[list[int]]]:
        content = tuple(
            (
                key.detach().clone().requires_grad_(True),
                value.float().detach().clone().requires_grad_(True),
            )
            for key, value in base_content
        )
        cache = content_to_cache(tiny_qwen, content)
        before = tuple(
            (key.detach().clone(), value.detach().clone())
            for key, value in cache_to_legacy(cache)
        )
        lengths: list[list[int]] = [[] for _ in tiny_qwen.model.layers]
        handles = []
        if checkpoint_layers:
            for index, layer in enumerate(tiny_qwen.model.layers):
                def record_length(
                    _module: Any,
                    _args: tuple[Any, ...],
                    kwargs: dict[str, Any],
                    *,
                    layer_index: int = index,
                ) -> None:
                    lengths[layer_index].append(
                        int(kwargs["past_key_values"].get_seq_length(layer_index))
                    )

                handles.append(layer.register_forward_pre_hook(record_length, with_kwargs=True))
        try:
            hidden = suffix_hidden(
                tiny_qwen,
                torch.tensor([suffix]),
                cache,
                checkpoint_layers=checkpoint_layers,
            )
            weights = torch.linspace(0.5, 1.5, hidden.shape[1])[None, :, None]
            loss = (hidden.float().square() * weights).mean()
            tensors = [tensor for pair in content for tensor in pair]
            gradients = list(torch.autograd.grad(loss, tensors))
        finally:
            for handle in handles:
                handle.remove()
        for (old_key, old_value), (key, value) in zip(
            before, cache_to_legacy(cache), strict=True
        ):
            torch.testing.assert_close(key, old_key, rtol=0, atol=0)
            torch.testing.assert_close(value, old_value, rtol=0, atol=0)
        return hidden.detach(), gradients, lengths

    ordinary_hidden, ordinary_gradients, _ = run(False)
    checkpointed_hidden, checkpointed_gradients, recompute_lengths = run(True)
    torch.testing.assert_close(checkpointed_hidden, ordinary_hidden, rtol=1e-5, atol=1e-6)
    for actual, expected in zip(checkpointed_gradients, ordinary_gradients, strict=True):
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
    # One original forward plus one backward recomputation per layer. Every
    # invocation sees the untouched prefix length, never prefix+suffix.
    assert recompute_lengths == [[prefix.shape[1], prefix.shape[1]]] * len(
        tiny_qwen.model.layers
    )


def test_prompt_protocol_prevents_unaware_question_and_answer_leakage() -> None:
    tokenizer = RecordingTokenizer()
    secret = "SECRET_OPTION_ZEBRA"
    ids = source_ids(tokenizer, secret)
    assert isinstance(ids, list) and all(isinstance(token, int) for token in ids)
    source_call = tokenizer.calls[-1]
    assert source_call["add_generation_prompt"] is False
    assert source_call["messages"] == [{"role": "user", "content": secret}]

    receiver_ids(tokenizer, None, "arc_challenge")
    unaware = tokenizer.calls[-1]
    unaware_text = " ".join(message["content"] for message in unaware["messages"])
    assert secret not in unaware_text
    assert "gold" not in unaware_text.casefold()
    assert PROMPT_VERSION in unaware_text
    assert unaware["add_generation_prompt"] is True

    receiver_ids(tokenizer, secret, "arc_challenge")
    aware_text = " ".join(
        message["content"] for message in tokenizer.calls[-1]["messages"]
    )
    assert secret in aware_text

    trace_prompt_ids(
        tokenizer,
        {"task": "arc_challenge", "question": secret, "gold_answer": "B"},
    )
    trace_text = " ".join(
        message["content"] for message in tokenizer.calls[-1]["messages"]
    )
    assert secret in trace_text
    assert "Known correct final answer:\nB" in trace_text
    assert "step by step" in trace_text
    assert "Answer: <answer>" in trace_text


def test_short_greedy_decode_is_deterministic_and_does_not_mutate_prefix(tiny_qwen: Any) -> None:
    tokenizer = RecordingTokenizer()
    content = prefill_content(tiny_qwen, torch.tensor([[2, 6, 8]]))
    cache = content_to_cache(tiny_qwen, content)
    before = tuple((key.clone(), value.clone()) for key, value in cache_to_legacy(cache))

    first = greedy_generate(
        tiny_qwen, tokenizer, cache, torch.tensor([[3, 4]]), max_new_tokens=3
    )
    second = greedy_generate(
        tiny_qwen, tokenizer, cache, torch.tensor([[3, 4]]), max_new_tokens=3
    )
    assert first["token_ids"] == second["token_ids"]
    assert first["text"] == second["text"]
    assert first["forward_lengths"] == [2, 1, 1]
    assert first["truncated"] is True and first["eos"] is False
    assert len(first["timing"]["forward_seconds"]) == 3
    assert first["timing"]["cache_clone_seconds"] >= 0
    assert first["timing"]["first_token_seconds"] >= first["timing"]["cache_clone_seconds"]
    assert first["timing"]["total_seconds"] >= first["timing"]["first_token_seconds"]
    for (old_key, old_value), (key, value) in zip(
        before, cache_to_legacy(cache), strict=True
    ):
        torch.testing.assert_close(key, old_key, rtol=0, atol=0)
        torch.testing.assert_close(value, old_value, rtol=0, atol=0)


def test_greedy_decode_accepts_token_list_and_no_prefix_cache(tiny_qwen: Any) -> None:
    tokenizer = RecordingTokenizer()
    result = greedy_generate(
        tiny_qwen,
        tokenizer,
        prefix_cache=None,
        suffix_ids=[3, 4],
        max_new_tokens=2,
    )
    assert len(result["token_ids"]) == 2
    assert result["forward_lengths"] == [2, 1]
    assert result["truncated"] is True


def test_content_cache_casts_fp32_adapter_outputs_to_bfloat16_with_gradients(
    tiny_qwen: Any,
) -> None:
    tiny_qwen.to(dtype=torch.bfloat16)
    content = prefill_content(tiny_qwen, torch.tensor([[1, 5, 9]]))
    assert content[0][0].dtype == torch.float32
    mixed = tuple(
        (
            key.detach().clone().requires_grad_(True),
            value.float().detach().clone().requires_grad_(True),
        )
        for key, value in content
    )
    cache = content_to_cache(tiny_qwen, mixed)
    assert all(
        key.dtype == torch.bfloat16 and value.dtype == torch.bfloat16
        for key, value in cache_to_legacy(cache)
    )
    hidden = suffix_hidden(tiny_qwen, torch.tensor([[7]]), cache)
    assert hidden.dtype == torch.bfloat16
    hidden.float().square().mean().backward()
    for key, value in mixed:
        assert key.grad is not None and key.grad.abs().sum() > 0
        assert value.grad is not None and value.grad.abs().sum() > 0


def test_native_controls_run_real_tiny_qwen_paths(tiny_qwen: Any) -> None:
    report = native_controls(tiny_qwen, RecordingTokenizer())
    assert report["passed"] is True
    assert report["tokens"] > report["split"] > 0
    assert set(report["errors"]) == {
        "full_split_hidden_max_abs",
        "native_reinsert_hidden_max_abs",
        "strip_reapply_key_max_abs",
        "strip_reapply_hidden_max_abs",
    }
    assert report["finite"] is True
    assert report["native_reinsert_cache_max_abs"] == 0
    assert report["strip_reapply_key_relative_max"] < 1e-3
    assert (
        report["native_reinsertion_kl"]
        <= report["exact_reinsertion_kl_tolerance"]
    )
    assert report["restoration_kl_bound"] == pytest.approx(
        report["native_full_split_kl"] + report["restoration_kl_margin"]
    )
    assert report["restoration_full_kl"] <= report["restoration_kl_bound"]
    assert report["forward_audit"] == {
        "full": [report["tokens"]],
        "split": [report["split"], report["tokens"] - report["split"]],
    }


def test_native_controls_separate_bfloat16_baseline_from_transfer_gate(
    tiny_qwen: Any,
) -> None:
    tiny_qwen.to(dtype=torch.bfloat16)
    report = native_controls(tiny_qwen, RecordingTokenizer())
    assert report["dtype"] == "bfloat16"
    assert report["passed"] is True
    # Full versus split is an observed native numerical baseline. It is not an
    # arbitrary hidden-state threshold in the transfer acceptance decision.
    assert report["restoration_kl_bound"] == pytest.approx(
        report["native_full_split_kl"] + 1e-3
    )
    assert report["native_reinsert_cache_max_abs"] == 0
    assert report["strip_reapply_key_relative_max"] < 1e-3


def test_load_model_requires_local_pinned_manifest_and_freezes_cpu_model(
    tiny_qwen: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    transformers = pytest.importorskip("transformers")
    checkpoint = tmp_path / "snapshots" / "abc123"
    checkpoint.mkdir(parents=True)
    tokenizer = object()
    model_calls: list[dict[str, Any]] = []
    tokenizer_calls: list[dict[str, Any]] = []

    def fake_tokenizer(path: Path, **kwargs: Any) -> object:
        tokenizer_calls.append({"path": path, **kwargs})
        return tokenizer

    def fake_model(path: Path, **kwargs: Any) -> Any:
        model_calls.append({"path": path, **kwargs})
        return tiny_qwen

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", fake_tokenizer)
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", fake_model)
    loaded_model, loaded_tokenizer = load_model(
        {"Qwen/test": {"revision": "abc123", "path": str(checkpoint)}},
        "Qwen/test",
        device="cpu",
    )
    assert loaded_model is tiny_qwen and loaded_tokenizer is tokenizer
    assert all(not parameter.requires_grad for parameter in loaded_model.parameters())
    assert loaded_model.training is False
    assert model_calls[0]["torch_dtype"] == torch.float32
    assert model_calls[0]["attn_implementation"] == "sdpa"
    assert model_calls[0]["local_files_only"] is True
    assert tokenizer_calls[0]["local_files_only"] is True
