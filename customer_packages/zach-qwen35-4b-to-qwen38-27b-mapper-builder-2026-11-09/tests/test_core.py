from __future__ import annotations

import json
from pathlib import Path

import pytest
from unittest.mock import patch

from mapper_builder.core import (
    FULL_FINETUNE_BASE_FINGERPRINT_FIELD, SOURCE_MODEL_ID, SOURCE_REVISION,
    TARGET_GEOMETRY, fingerprint_tree, sha256_file, validate_base_mapper, validate_config_dict,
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


def base_mapper(tmp_path: Path, target: Path) -> Path:
    root = tmp_path / "general-mapper"; root.mkdir()
    mapper = root / "mapper.safetensors"; mapper.write_bytes(b"general-map")
    target_fp = fingerprint_tree(target)
    (root / "manifest.json").write_text(json.dumps({
        "format": "qwen35-onprem-mapper-manifest-v2",
        "builder_version": "0.1.0",
        "source": {"model_id": SOURCE_MODEL_ID, "revision": SOURCE_REVISION},
        "target": {"revision": target_fp["digest"]},
        "adapter": None,
        "fingerprints": {"target": target_fp},
        "mapper": {"path": "mapper.safetensors", "sha256": sha256_file(mapper)},
    }))
    return mapper


def test_base_mapper_accepts_lora_on_exact_original_target(tmp_path):
    target = checkpoint(tmp_path); mapper = base_mapper(tmp_path, target)
    adapter = tmp_path / "adapter"; adapter.mkdir()
    (adapter / "adapter_config.json").write_text(json.dumps({
        "peft_type": "LORA", "base_model_name_or_path": str(target.resolve()),
    }))
    (adapter / "adapter_model.safetensors").write_bytes(b"adapter")
    fingerprints = validate_target_files(target, adapter)
    provenance = validate_base_mapper(mapper, fingerprints, config(), target)
    assert provenance["lineage"] == "lora"
    assert provenance["original_target_revision"] == fingerprints["target"]["digest"]


def test_base_mapper_rejects_wrong_source_and_checksum(tmp_path):
    target = checkpoint(tmp_path); mapper = base_mapper(tmp_path, target)
    manifest_path = mapper.parent / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["source"]["revision"] = "wrong"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="pinned source"):
        validate_base_mapper(mapper, validate_target_files(target), config(), target)
    manifest["source"]["revision"] = SOURCE_REVISION
    manifest_path.write_text(json.dumps(manifest)); mapper.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="checksum"):
        validate_base_mapper(mapper, validate_target_files(target), config(), target)


def test_base_mapper_requires_full_finetune_lineage_marker(tmp_path):
    base = checkpoint(tmp_path); mapper = base_mapper(tmp_path, base)
    custom = tmp_path / "custom"; custom.mkdir()
    custom_config = config()
    (custom / "config.json").write_text(json.dumps(custom_config))
    (custom / "model.safetensors").write_bytes(b"fine-tuned")
    with pytest.raises(ValueError, match=FULL_FINETUNE_BASE_FINGERPRINT_FIELD):
        validate_base_mapper(mapper, validate_target_files(custom), custom_config, custom)
    custom_config[FULL_FINETUNE_BASE_FINGERPRINT_FIELD] = fingerprint_tree(base)["digest"]
    (custom / "config.json").write_text(json.dumps(custom_config))
    provenance = validate_base_mapper(mapper, validate_target_files(custom), custom_config, custom)
    assert provenance["lineage"] == "full_finetune"
