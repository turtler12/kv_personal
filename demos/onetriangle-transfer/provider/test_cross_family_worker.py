"""CPU contract tests for the source-only cross-family prefill worker."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import cross_family_worker as worker_module
from cross_family_worker import (
    ASSISTANT_ACKNOWLEDGEMENT,
    CrossFamilyPrefillWorker,
    SYSTEM_PROMPT,
    _checkpoint_state,
    _render_prompt,
    _validate_config,
)
from profiles import get_profile
from research.router.research.real_kv_transfer.cross_family_alignment_fast import (
    apply_alignment,
    token_overlap_plan,
)


class SpanTokenizer:
    def __init__(self, width: int, *, chat: bool = False) -> None:
        self.width = width
        self.chat = chat

    def apply_chat_template(
        self,
        messages,
        *,
        tokenize: bool,
        add_generation_prompt: bool,
        enable_thinking: bool,
    ) -> str:
        assert self.chat and not tokenize and not enable_thinking
        rendered = "".join(
            f"<|im_start|>{item['role']}\n{item['content']}<|im_end|>\n"
            for item in messages
        )
        if add_generation_prompt:
            rendered += "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        return rendered

    def __call__(
        self, text: str, *, add_special_tokens: bool, return_offsets_mapping: bool
    ) -> dict[str, object]:
        assert not add_special_tokens and return_offsets_mapping
        offsets = [
            (start, min(start + self.width, len(text)))
            for start in range(0, len(text), self.width)
        ]
        return {
            "input_ids": [
                10 + sum(map(ord, text[start:stop])) % 1000
                for start, stop in offsets
            ],
            "offset_mapping": offsets,
        }

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        assert not add_special_tokens
        return [
            10 + sum(map(ord, text[start : start + self.width])) % 1000
            for start in range(0, len(text), self.width)
        ]


def _config(profile, **changes):
    values = {
        "model_type": profile.target_type,
        "num_hidden_layers": profile.layers,
        "num_key_value_heads": profile.kv_heads,
        "head_dim": profile.head_dim,
        "hidden_size": profile.kv_heads * profile.head_dim,
        "num_attention_heads": profile.kv_heads,
        "vocab_size": profile.vocab_size,
        "max_position_embeddings": profile.max_position_embeddings,
        "rope_theta": profile.rope_theta,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": profile.rope_theta,
        },
        "partial_rotary_factor": 1.0,
        "use_sliding_window": False,
        "layer_types": ["full_attention"] * profile.layers,
    }
    values.update(changes)
    return SimpleNamespace(**values)


def test_encode_uses_target_stable_history_and_exact_prompt_boundary() -> None:
    profile = get_profile("llama8b-to-qwen14b")
    target = SpanTokenizer(1, chat=True)
    source = SpanTokenizer(2)
    instance = CrossFamilyPrefillWorker.__new__(CrossFamilyPrefillWorker)
    instance.profile = profile
    instance.tokenizer = target
    instance.source_tokenizer = source

    context = "Box records:\nThe cedar box is red."
    query = "What color is the cedar box?"
    prefix, whole = _render_prompt(target, context, query)
    context_ids, prompt_ids = instance.encode(context, query, 8)

    assert SYSTEM_PROMPT in prefix
    assert ASSISTANT_ACKNOWLEDGEMENT in prefix
    assert query not in prefix and query in whole
    assert prefix.endswith("<|im_end|>\n")
    assert context_ids == target.encode(prefix, add_special_tokens=False)
    assert prompt_ids == target.encode(whole, add_special_tokens=False)


def test_different_tokenizers_use_sparse_character_overlap_without_dropping_rows() -> None:
    text = "abcdefghij"
    source = SpanTokenizer(2)(
        text, add_special_tokens=False, return_offsets_mapping=True
    )
    target = SpanTokenizer(3)(
        text, add_special_tokens=False, return_offsets_mapping=True
    )
    plan = token_overlap_plan(
        source["offset_mapping"], target["offset_mapping"], text_length=len(text)
    )
    features = torch.arange(2 * 5 * 4, dtype=torch.float32).reshape(2, 5, 4)
    result = apply_alignment(features, plan)
    assert result.shape == (2, 4, 4)
    torch.testing.assert_close(
        plan.to_dense().sum(dim=1), torch.ones(4), rtol=0, atol=0
    )


def test_wrong_target_geometry_and_rope_are_rejected() -> None:
    profile = get_profile("llama8b-to-qwen72b")
    with pytest.raises(ValueError, match="geometry"):
        _validate_config(
            _config(profile, num_hidden_layers=profile.layers - 1),
            profile,
            source=False,
        )
    with pytest.raises(ValueError, match="RoPE"):
        _validate_config(
            _config(
                profile,
                rope_theta=10_000,
                rope_parameters={"rope_type": "default", "rope_theta": 10_000},
            ),
            profile,
            source=False,
        )


def test_checkpoint_requires_profile_hash_finite_state_and_consistent_rank(
    monkeypatch, tmp_path: Path
) -> None:
    profile = get_profile("llama8b-to-qwen14b")
    checkpoint = tmp_path / "mapper.pt"
    checkpoint.write_bytes(b"checkpoint")
    monkeypatch.setattr(worker_module, "digest_file", lambda _: "wrong")
    with pytest.raises(ValueError, match="SHA256"):
        _checkpoint_state(checkpoint, profile)

    monkeypatch.setattr(worker_module, "digest_file", lambda _: profile.mapper_sha256)
    monkeypatch.setattr(
        torch,
        "load",
        lambda *args, **kwargs: {
            "alignment": "overlap",
            "rank": 3,
            "state_dict": {"down": torch.zeros(1, 2, 4)},
        },
    )
    with pytest.raises(ValueError, match="rank metadata"):
        _checkpoint_state(checkpoint, profile)

    monkeypatch.setattr(
        torch,
        "load",
        lambda *args, **kwargs: {
            "alignment": "overlap",
            "rank": 1,
            "state_dict": {"down": torch.tensor([[[float("nan")]]])},
        },
    )
    with pytest.raises(ValueError, match="non-finite"):
        _checkpoint_state(checkpoint, profile)


def test_constructor_loads_source_model_only(monkeypatch, tmp_path: Path) -> None:
    profile = get_profile("llama8b-to-qwen14b")
    source_config = SimpleNamespace(
        model_type="llama",
        num_hidden_layers=32,
        num_key_value_heads=8,
        head_dim=128,
        hidden_size=4096,
        num_attention_heads=32,
    )
    target_config = _config(profile)
    loaded_models: list[str] = []

    class FakeSource:
        def to(self, device):
            return self

        def eval(self):
            return self

        def requires_grad_(self, value):
            return self

    class FakeAutoConfig:
        @staticmethod
        def from_pretrained(path, **kwargs):
            return source_config if path == "source" else target_config

    class FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(path, **kwargs):
            return SpanTokenizer(2 if path == "source" else 1, chat=path == "target")

    class FakeAutoModel:
        @staticmethod
        def from_pretrained(path, **kwargs):
            loaded_models.append(path)
            return FakeSource()

    class FakeMapper:
        def load_state_dict(self, state, strict):
            assert strict

        def to(self, device):
            return self

        def eval(self):
            return self

    class FakeRotary:
        def __init__(self, config, device):
            self.config = config

    monkeypatch.setattr(
        worker_module,
        "_resolve_snapshot",
        lambda model, revision, override, **kwargs: (
            "source" if model == profile.source_model else "target"
        ),
    )
    monkeypatch.setattr(
        worker_module,
        "_checkpoint_state",
        lambda checkpoint, selected: ({"down": torch.zeros(1, 1, 2)}, 2),
    )
    monkeypatch.setattr(
        worker_module,
        "_transformer_classes",
        lambda: (FakeAutoConfig, FakeAutoModel, FakeAutoTokenizer),
    )
    monkeypatch.setattr(
        worker_module,
        "_mapper_types",
        lambda: (lambda *args, **kwargs: FakeMapper(), lambda mapper, *args, **kwargs: mapper),
    )
    monkeypatch.setattr(
        worker_module,
        "_target_rotary",
        lambda config, target_type, device: FakeRotary(config, device),
    )

    instance = CrossFamilyPrefillWorker(
        tmp_path / "mapper.pt", profile=profile, device="cpu"
    )
    assert loaded_models == ["source"]
    assert instance.profile is profile
    assert instance.target_geometry.config is target_config


def test_export_binds_profile_identity_and_decoder_consumer_count(
    monkeypatch, tmp_path: Path
) -> None:
    profile = get_profile("llama8b-to-qwen72b")
    instance = CrossFamilyPrefillWorker.__new__(CrossFamilyPrefillWorker)
    instance.profile = profile
    instance.device = torch.device("cpu")
    instance.transport = "filesystem"
    instance.decoder_tp = 4
    instance.ipc_owners = {}
    instance.mapper_digest = profile.mapper_sha256
    source_encoding = {"input_ids": [7] * 18, "offset_mapping": [(0, 1)] * 18}
    target_encoding = {"input_ids": list(range(18)), "offset_mapping": [(0, 1)] * 18}
    monkeypatch.setattr(
        instance,
        "_encoded",
        lambda context, query, max_tokens: (
            "prefix",
            source_encoding,
            target_encoding,
            list(range(22)),
        ),
    )
    monkeypatch.setattr(instance, "_mapped_pairs", lambda *args: ((torch.empty(0), torch.empty(0)),))
    observed = {}

    def fake_publish(root, context_ids, mapped, **kwargs):
        observed.update(root=root, context_ids=context_ids, mapped=mapped, **kwargs)
        return {"cache_id": "a" * 32, "prefix_length": 16}

    monkeypatch.setattr(worker_module, "publish_cache", fake_publish)
    result = instance.export("context", "query", tmp_path, max_tokens=8)

    assert observed["identity"] == profile.identity
    assert observed["consumer_count"] == 4
    assert observed["ipc_owners"] is None
    assert result["target_weights_loaded"] is False
    assert result["context_tail_tokens"] == 2
    assert result["target_prompt_tokens"] == 6
