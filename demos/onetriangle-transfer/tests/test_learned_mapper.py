from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM


DEMO = Path(__file__).parents[1]
sys.path.insert(0, str(DEMO))

from learned_mapper import LoadedMapper, checkpoint_metadata  # noqa: E402
from router.research.real_kv_transfer.cross_family_prefill import (  # noqa: E402
    CacheTranslator,
)


def _model(layers: int, seed: int) -> Qwen3ForCausalLM:
    torch.manual_seed(seed)
    config = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=128,
    )
    model = Qwen3ForCausalLM(config).eval()
    # A local snapshot path must never be used as checkpoint identity.
    model.config._name_or_path = f"/tmp/local-snapshot-{seed}"
    return model


def _checkpoint(path: Path, source, target, **metadata_overrides) -> Path:
    source_width = 2 * source.config.num_key_value_heads * source.config.head_dim
    target_width = 2 * target.config.num_key_value_heads * target.config.head_dim
    mapper = CacheTranslator(
        source.config.num_hidden_layers,
        source_width,
        target.config.num_hidden_layers,
        target_width,
        rank=4,
    )
    metadata = checkpoint_metadata(
        source_model_id="Qwen/tiny-source",
        source_revision="a" * 40,
        target_model_id="Qwen/tiny-target",
        target_revision="b" * 40,
        source_layers=source.config.num_hidden_layers,
        source_width=source_width,
        target_layers=target.config.num_hidden_layers,
        target_width=target_width,
        rank=4,
        normalize_keys=False,
    )
    metadata.update(metadata_overrides)
    torch.save({"state_dict": mapper.state_dict(), "metadata": metadata}, path)
    return path


def test_tiny_one_to_three_layer_mapping_strips_and_reapplies_rope(
    tmp_path: Path,
) -> None:
    source = _model(1, 1)
    target = _model(3, 2)
    path = _checkpoint(tmp_path / "mapper.pt", source, target)
    loaded = LoadedMapper(
        path,
        source,
        target,
        "cpu",
        source_identity=("Qwen/tiny-source", "a" * 40),
        target_identity=("Qwen/tiny-target", "b" * 40),
        layer_chunk_size=2,
    )
    with torch.inference_mode():
        cache = source(
            input_ids=torch.tensor([[1, 2, 3, 4]]), use_cache=True
        ).past_key_values
    mapped = loaded.map(cache)

    assert len(mapped) == 3
    assert all(key.shape == (1, 2, 4, 8) for key, _ in mapped)
    assert all(key.dtype == target.dtype for key, _ in mapped)
    assert loaded.mapper.compute_dtype == torch.bfloat16
    assert loaded.mapper.layer_chunk_size == 2


@pytest.mark.parametrize(
    ("identity_kind", "source_identity", "target_identity"),
    [
        ("source", ("Qwen/wrong", "a" * 40), ("Qwen/tiny-target", "b" * 40)),
        ("source", ("Qwen/tiny-source", "c" * 40), ("Qwen/tiny-target", "b" * 40)),
        ("target", ("Qwen/tiny-source", "a" * 40), ("Qwen/wrong", "b" * 40)),
        ("target", ("Qwen/tiny-source", "a" * 40), ("Qwen/tiny-target", "c" * 40)),
    ],
)
def test_rejects_mismatched_pinned_identity(
    tmp_path: Path,
    identity_kind: str,
    source_identity: tuple[str, str],
    target_identity: tuple[str, str],
) -> None:
    source = _model(1, 1)
    target = _model(3, 2)
    path = _checkpoint(tmp_path / "mapper.pt", source, target)
    with pytest.raises(
        ValueError, match=f"{identity_kind} checkpoint identity mismatch"
    ):
        LoadedMapper(
            path,
            source,
            target,
            "cpu",
            source_identity=source_identity,
            target_identity=target_identity,
        )


def test_rejects_metadata_geometry_and_dtype_mismatch(tmp_path: Path) -> None:
    source = _model(1, 1)
    target = _model(3, 2)
    path = _checkpoint(tmp_path / "bad-geometry.pt", source, target, target_layers=4)
    with pytest.raises(ValueError, match="target geometry mismatch"):
        LoadedMapper(
            path,
            source,
            target,
            "cpu",
            source_identity=("Qwen/tiny-source", "a" * 40),
            target_identity=("Qwen/tiny-target", "b" * 40),
        )

    path = _checkpoint(
        tmp_path / "bad-dtype.pt", source, target, inference_dtype="float32"
    )
    with pytest.raises(ValueError, match="inference_dtype must be bfloat16"):
        LoadedMapper(
            path,
            source,
            target,
            "cpu",
            source_identity=("Qwen/tiny-source", "a" * 40),
            target_identity=("Qwen/tiny-target", "b" * 40),
        )
