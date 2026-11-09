from __future__ import annotations

import json
from pathlib import Path

import pytest
from unittest.mock import patch

from mapper_builder.core import (
    TARGET_GEOMETRY, fingerprint_tree, validate_config_dict,
    validate_target_files, validate_tokenizer_compatibility,
)


def config(geometry=TARGET_GEOMETRY):
    types = ["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(geometry.layers)]
    return {"model_type": "qwen3_5", "text_config": {
        "model_type": "qwen3_5_text", "num_hidden_layers": geometry.layers,
        "hidden_size": geometry.hidden_size, "num_attention_heads": geometry.attention_heads,
        "num_key_value_heads": geometry.kv_heads, "head_dim": geometry.head_dim,
        "linear_num_key_heads": geometry.linear_num_key_heads,
        "linear_num_value_heads": geometry.linear_num_value_heads,
        "linear_key_head_dim": geometry.linear_key_head_dim,
        "linear_value_head_dim": geometry.linear_value_head_dim,
        "linear_conv_kernel_dim": geometry.linear_conv_kernel_dim,
        "max_position_embeddings": geometry.max_position_embeddings,
        "vocab_size": geometry.vocab_size, "layer_types": types,
        "rope_parameters": {"rope_theta": geometry.rope_theta, "partial_rotary_factor": 0.25},
    }}


def checkpoint(tmp_path: Path) -> Path:
    root = tmp_path / "target"; root.mkdir()
    (root / "config.json").write_text(json.dumps(config()))
    (root / "model.safetensors").write_bytes(b"synthetic-not-weights")
    return root


def test_geometry_accepts_exact_target():
    validate_config_dict(config(), TARGET_GEOMETRY, "target")


def test_geometry_fails_closed_on_architecture_change():
    bad = config(); bad["text_config"]["hidden_size"] += 1
    with pytest.raises(ValueError, match="hidden_size mismatch"):
        validate_config_dict(bad, TARGET_GEOMETRY, "target")


def test_fingerprint_is_deterministic_and_omits_contents(tmp_path):
    root = checkpoint(tmp_path)
    first = fingerprint_tree(root); second = fingerprint_tree(root)
    assert first == second
    assert len(first["digest"]) == 64
    assert "synthetic-not-weights" not in json.dumps(first)


def test_target_and_lora_preflight(tmp_path):
    root = checkpoint(tmp_path)
    adapter = tmp_path / "adapter"; adapter.mkdir()
    (adapter / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "base_model_name_or_path": str(root)}))
    (adapter / "adapter_model.safetensors").write_bytes(b"adapter")
    result = validate_target_files(root, adapter)
    assert result["adapter_base_model_name_or_path"] == str(root)
    assert result["target"]["digest"] != result["adapter"]["digest"]


def test_rejects_non_lora_adapter(tmp_path):
    root = checkpoint(tmp_path)
    adapter = tmp_path / "adapter"; adapter.mkdir()
    (adapter / "adapter_config.json").write_text(json.dumps({"peft_type": "PREFIX_TUNING"}))
    (adapter / "adapter_model.safetensors").write_bytes(b"adapter")
    with pytest.raises(ValueError, match="LoRA"):
        validate_target_files(root, adapter)


def test_tokenizer_comparison(tmp_path):
    target = checkpoint(tmp_path)
    canonical = tmp_path / "canonical"; canonical.mkdir()
    for root in (target, canonical): (root / "tokenizer.json").write_bytes(b"same")
    from mapper_builder.core import sha256_file
    pinned = {"tokenizer.json": sha256_file(canonical / "tokenizer.json")}
    with patch("mapper_builder.core.PINNED_TOKENIZER_SHA256", pinned):
        assert validate_tokenizer_compatibility(target, canonical)["canonical_comparison"] == "identical"
        (target / "tokenizer.json").write_bytes(b"different")
        with pytest.raises(ValueError, match="incompatible"):
            validate_tokenizer_compatibility(target, canonical)


def test_rejects_unpinned_canonical_tokenizer(tmp_path):
    target = checkpoint(tmp_path)
    canonical = tmp_path / "canonical"; canonical.mkdir()
    for root in (target, canonical): (root / "tokenizer.json").write_bytes(b"not-pinned")
    with pytest.raises(ValueError, match="does not match the pinned"):
        validate_tokenizer_compatibility(target, canonical)
