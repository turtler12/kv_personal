from __future__ import annotations

from typing import Any

import pytest
import torch
import torch.nn.functional as F

from dense_latent_replication.modeling import DenseLatentAdapter, DenseLatentGeometry
from dense_latent_replication.runtime import (
    content_to_cache,
    prefill_content,
    receiver_ids,
    source_ids,
    suffix_hidden,
)
from dense_latent_replication.train import reconstruction_loss, trace_cross_entropy


@pytest.fixture()
def tiny_qwen() -> Any:
    transformers = pytest.importorskip("transformers")
    config = transformers.Qwen3Config(
        vocab_size=43,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        max_position_embeddings=128,
        rope_theta=1_000_000.0,
    )
    torch.manual_seed(23)
    model = transformers.Qwen3ForCausalLM(config).eval()
    model.requires_grad_(False)
    return model


def _geometry(model: Any) -> DenseLatentGeometry:
    config = model.config
    return DenseLatentGeometry(
        config.num_hidden_layers,
        config.num_hidden_layers,
        config.num_key_value_heads,
        config.num_key_value_heads,
        config.head_dim,
        config.head_dim,
    )


def test_trace_cross_entropy_matches_manual_shift_and_includes_eos(tiny_qwen: Any) -> None:
    prompt = [3, 5, 7]
    eos = 2
    trace = [11, 13, eos]
    # Teacher input ends immediately before EOS.  Its final hidden state must
    # predict EOS, while the last prompt hidden state predicts trace[0].
    teacher = torch.tensor([prompt + trace[:-1]])
    with torch.no_grad():
        hidden = tiny_qwen.model(input_ids=teacher, use_cache=False).last_hidden_state

    actual = trace_cross_entropy(
        tiny_qwen, hidden, prompt_length=len(prompt), trace_ids=trace, chunk_size=2
    )
    selected = hidden[:, len(prompt) - 1 :]
    logits = tiny_qwen.lm_head(selected).float()
    labels = torch.tensor(trace)
    manual = F.cross_entropy(logits[0], labels)
    torch.testing.assert_close(actual, manual, rtol=0, atol=0)

    without_eos = F.cross_entropy(logits[0, :-1], labels[:-1])
    assert not torch.isclose(actual, without_eos)
    with pytest.raises(ValueError, match="teacher forcing position mismatch"):
        trace_cross_entropy(tiny_qwen, hidden[:, :-1], len(prompt), trace)


def test_phase1_reconstruction_loss_backpropagates_to_all_adapter_components(
    tiny_qwen: Any,
) -> None:
    ids = torch.tensor([[1, 4, 8, 6]])
    source = prefill_content(tiny_qwen, ids)
    native = prefill_content(tiny_qwen, ids)
    adapter = DenseLatentAdapter(_geometry(tiny_qwen), layer_chunk_size=1, group_chunk_size=1)

    mapped = adapter(source)
    loss = reconstruction_loss(mapped, native, tiny_qwen)
    assert loss.requires_grad and torch.isfinite(loss)
    loss.backward()

    for name, parameter in adapter.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        assert parameter.grad.abs().sum() > 0, name
    assert all(parameter.grad is None for parameter in tiny_qwen.parameters())


def test_phase2_suffix_only_ce_reaches_cache_adapter_with_frozen_receiver(
    tiny_qwen: Any,
) -> None:
    source = prefill_content(tiny_qwen, torch.tensor([[1, 4, 8, 6]]))
    adapter = DenseLatentAdapter(_geometry(tiny_qwen), layer_chunk_size=1)
    prompt = [3, 5, 7]
    trace = [11, 13, 2]
    teacher = torch.tensor([prompt + trace[:-1]])

    cache = content_to_cache(tiny_qwen, adapter(source))
    source_cache_length = cache.get_seq_length()
    hidden = suffix_hidden(tiny_qwen, teacher, cache, checkpoint_layers=True)
    assert hidden.shape[:2] == (1, len(prompt) + len(trace) - 1)
    assert cache.get_seq_length() == source_cache_length
    loss = trace_cross_entropy(tiny_qwen, hidden, len(prompt), trace)
    loss.backward()

    for name, parameter in adapter.named_parameters():
        assert parameter.grad is not None, name
        assert parameter.grad.abs().sum() > 0, name
    assert all(not parameter.requires_grad for parameter in tiny_qwen.parameters())
    assert all(parameter.grad is None for parameter in tiny_qwen.parameters())


class BoundaryTokenizer:
    """Expose the secret question as a sentinel token for leakage checks."""

    secret = "SECRET_QUESTION_WITH_OPTIONS"

    def apply_chat_template(self, messages: list[dict[str, str]], **kwargs: Any) -> torch.Tensor:
        text = " ".join(message["content"] for message in messages)
        ids = [41] if self.secret in text else [5, 6]
        if kwargs.get("add_generation_prompt"):
            ids.append(7)
        return torch.tensor([ids])


def test_unaware_teacher_boundary_contains_no_source_and_excludes_final_label() -> None:
    tokenizer = BoundaryTokenizer()
    source = source_ids(tokenizer, tokenizer.secret)
    unaware_prompt = receiver_ids(tokenizer, None, "arc_challenge")
    trace = [17, 19, 2]
    teacher = unaware_prompt + trace[:-1]

    assert 41 in source
    assert 41 not in unaware_prompt
    assert teacher[: len(unaware_prompt)] == unaware_prompt
    assert teacher[len(unaware_prompt) :] == trace[:-1]
    assert trace[-1] not in teacher
    assert len(teacher) == len(unaware_prompt) + len(trace) - 1
