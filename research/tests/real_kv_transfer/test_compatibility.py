"""Tests for compatibility manifests built from fakes, not downloads."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import pytest
from router.research.real_kv_transfer.artifacts import sha256_file
from router.research.real_kv_transfer.compatibility import (
    apply_compatibility_policy,
    CompatibilityManifest,
    assert_compatible,
    build_compatibility_manifest,
    compare_compatibility,
    manifest_sha256,
)

PIN_A = "a" * 40
PIN_B = "b" * 40


@dataclass(frozen=True, slots=True)
class FakeConfig:
    architectures: tuple[str, ...] = ("Qwen3ForCausalLM",)
    model_type: str = "qwen3"
    hidden_size: int = 16
    num_hidden_layers: int = 4
    num_attention_heads: int = 4
    num_key_value_heads: int = 2
    head_dim: int = 4
    rope_theta: float = 1_000_000.0
    rope_scaling: Mapping[str, str] | None = None
    rope_type: str | None = None
    max_position_embeddings: int = 32768
    use_sliding_window: bool = False
    sliding_window: int | None = None


@dataclass(frozen=True, slots=True)
class FakeTokenizer:
    vocab: Mapping[str, int] = field(
        default_factory=lambda: {"K": 1, "V": 2, " ": 3, ".": 4, "S": 5, "U": 6, "a": 7}
    )
    special_tokens_map: Mapping[str, str] = field(default_factory=lambda: {"eos_token": "<eos>"})
    chat_template: str = "{% for message in messages %}{{ message.content }}{% endfor %}"
    offset: int = 0

    def get_vocab(self) -> Mapping[str, int]:
        return self.vocab

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [self.vocab.get(character, 99) + self.offset for character in text[:12]]


def _snapshot(tmp_path: Path, name: str, text: str) -> Path:
    root = tmp_path / name
    nested = root / "nested"
    nested.mkdir(parents=True)
    (root / "config.json").write_text(text, encoding="utf-8")
    (root / "tokenizer.json").write_text("shared-tokenizer", encoding="utf-8")
    (root / "vocab.json").write_text("shared-vocab", encoding="utf-8")
    (root / "merges.txt").write_text("shared-merges", encoding="utf-8")
    (nested / "model.safetensors").write_bytes(text.encode("utf-8"))
    return root


def _manifest(tmp_path: Path, **overrides: Any) -> CompatibilityManifest:
    source_snapshot = _snapshot(tmp_path, "source", "source-bytes")
    target_snapshot = _snapshot(tmp_path, "target", "target-bytes")
    params: dict[str, Any] = {
        "source_model_id": "Qwen/Qwen3-source",
        "source_revision": PIN_A,
        "source_config": FakeConfig(),
        "source_tokenizer": FakeTokenizer(),
        "source_snapshot_path": source_snapshot,
        "target_model_id": "local/qwen3-target",
        "target_revision": PIN_B,
        "target_config": FakeConfig(),
        "target_tokenizer": FakeTokenizer(),
        "target_snapshot_path": target_snapshot,
        "token_id_probes": {"probe": "KV sample"},
        "batch_size": 2,
        "sequence_length": 128,
    }
    params.update(overrides)
    return build_compatibility_manifest(**params)


def test_manifest_hashes_local_artifacts_and_allows_shape_compatible_pair(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)

    assert compare_compatibility(manifest) == ()
    assert_compatible(manifest)
    assert manifest.source.transformer.cache_shape.key == (2, 2, 128, 4)
    assert {artifact.relative_path for artifact in manifest.source.artifacts} == {
        "config.json",
        "merges.txt",
        "nested/model.safetensors",
        "tokenizer.json",
        "vocab.json",
    }
    config_digest = next(
        artifact
        for artifact in manifest.source.artifacts
        if artifact.relative_path == "config.json"
    )
    assert config_digest.sha256 == sha256_file(tmp_path / "source" / "config.json")
    assert manifest_sha256(manifest) == manifest_sha256(manifest)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"target_tokenizer": FakeTokenizer(offset=1)}, "token IDs"),
        ({"target_tokenizer": FakeTokenizer(vocab={"K": 2})}, "tokenizer vocabulary"),
        (
            {"target_config": replace(FakeConfig(), architectures=("OtherForCausalLM",))},
            "architectures",
        ),
        ({"target_config": replace(FakeConfig(), num_key_value_heads=1)}, "num_key_value_heads"),
        ({"target_config": replace(FakeConfig(), rope_theta=10_000.0)}, "rope"),
        ({"target_config": replace(FakeConfig(), use_sliding_window=True)}, "sliding-window"),
    ],
)
def test_compare_compatibility_reports_exact_mismatches(
    tmp_path: Path,
    override: Mapping[str, object],
    message: str,
) -> None:
    reasons = compare_compatibility(_manifest(tmp_path, **override))

    assert any(message in reason for reason in reasons)


def test_manifest_rejects_unpinned_revision(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="pinned"):
        _manifest(tmp_path, target_revision="main")


def test_cross_size_hidden_width_and_depth_are_recorded_but_allowed(tmp_path: Path) -> None:
    manifest = _manifest(
        tmp_path,
        target_config=replace(
            FakeConfig(), hidden_size=32, num_hidden_layers=5, num_attention_heads=8
        ),
    )

    assert compare_compatibility(manifest) == ()


def test_chat_template_waiver_requires_identical_raw_tokenizer_artifacts(
    tmp_path: Path,
) -> None:
    manifest = _manifest(
        tmp_path,
        target_tokenizer=replace(FakeTokenizer(), chat_template="different-template"),
    )

    strict_reasons = compare_compatibility(manifest)
    reasons, waivers = apply_compatibility_policy(
        manifest,
        allow_chat_template_mismatch_for_raw_tokens=True,
    )

    assert strict_reasons == ("tokenizer chat template differs",)
    assert reasons == ()
    assert len(waivers) == 1
    assert waivers[0]["scope"] == "already-rendered raw token sequences only"

    target_artifacts = tuple(
        replace(artifact, sha256="0" * 64)
        if artifact.relative_path == "tokenizer.json"
        else artifact
        for artifact in manifest.target.artifacts
    )
    mismatched = replace(
        manifest,
        target=replace(manifest.target, artifacts=target_artifacts),
    )
    reasons, waivers = apply_compatibility_policy(
        mismatched,
        allow_chat_template_mismatch_for_raw_tokens=True,
    )
    assert reasons == ("tokenizer chat template differs",)
    assert waivers == ()


def test_chat_template_waiver_accepts_lossless_qwen_merge_serialization(
    tmp_path: Path,
) -> None:
    manifest = _manifest(
        tmp_path,
        target_tokenizer=replace(FakeTokenizer(), chat_template="different-template"),
    )
    source_path = Path(manifest.source.snapshot_path) / "tokenizer.json"
    target_path = Path(manifest.target.snapshot_path) / "tokenizer.json"
    source_path.write_text(
        '{"model":{"type":"BPE","merges":[["a","b"]],"ignore_merges":false}}',
        encoding="utf-8",
    )
    target_path.write_text(
        '{"model":{"type":"BPE","merges":["a b"]}}',
        encoding="utf-8",
    )

    def refreshed_artifacts(model: Any) -> tuple[Any, ...]:
        return tuple(
            replace(artifact, sha256=sha256_file(Path(model.snapshot_path) / "tokenizer.json"))
            if artifact.relative_path == "tokenizer.json"
            else artifact
            for artifact in model.artifacts
        )

    manifest = replace(
        manifest,
        source=replace(manifest.source, artifacts=refreshed_artifacts(manifest.source)),
        target=replace(manifest.target, artifacts=refreshed_artifacts(manifest.target)),
    )
    reasons, waivers = apply_compatibility_policy(
        manifest,
        allow_chat_template_mismatch_for_raw_tokens=True,
    )

    assert reasons == ()
    assert len(waivers) == 1


def test_explicit_qwen3_head_dimension_can_exceed_hidden_size_per_query_head(
    tmp_path: Path,
) -> None:
    """Qwen3-0.6B uses a 128-wide head despite a 1024 / 16 residual ratio."""

    manifest = _manifest(
        tmp_path,
        source_config=replace(
            FakeConfig(),
            hidden_size=1024,
            num_attention_heads=16,
            num_key_value_heads=8,
            head_dim=128,
        ),
        target_config=replace(
            FakeConfig(),
            hidden_size=2048,
            num_attention_heads=16,
            num_key_value_heads=8,
            head_dim=128,
        ),
    )

    assert manifest.source.transformer.cache_shape.key == (2, 8, 128, 128)
    assert manifest.target.transformer.cache_shape.key == (2, 8, 128, 128)
    assert compare_compatibility(manifest) == ()
