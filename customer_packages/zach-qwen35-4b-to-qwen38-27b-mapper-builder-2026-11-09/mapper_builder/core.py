from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

SOURCE_NAME = "customer-qwen35-4b-source"
TARGET_NAME = "customer-qwen38-27b-target"
SOURCE_MODEL_ID = "Qwen/Qwen3.5-4B"
SOURCE_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
TOKENIZER_MODEL_ID = "Qwen/Qwen3.8-27B"
TOKENIZER_REVISION = "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
FULL_FINETUNE_BASE_FINGERPRINT_FIELD = "kv_mapper_base_target_fingerprint"

@dataclass(frozen=True)
class Geometry:
    layers: int
    hidden_size: int
    attention_heads: int
    kv_heads: int
    head_dim: int
    linear_num_key_heads: int
    linear_num_value_heads: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_conv_kernel_dim: int
    max_position_embeddings: int
    vocab_size: int
    rope_theta: float
    rotary_dim: int

SOURCE_GEOMETRY = Geometry(32, 2560, 16, 4, 256, 16, 32, 128, 128, 4, 262144, 248320, 10_000_000.0, 64)
TARGET_GEOMETRY = Geometry(64, 5120, 24, 4, 256, 16, 48, 128, 128, 4, 262144, 248320, 10_000_000.0, 64)

FINGERPRINT_SUFFIXES = {
    ".json", ".safetensors", ".bin", ".model", ".txt", ".jinja", ".py",
}

PINNED_TOKENIZER_SHA256 = {
    "tokenizer.json": "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3",
    "tokenizer_config.json": "b11349aafa7cdc6a320767cf7ceb29ed82f7eda5d65e8e0819e76f0ce947bf27",
    "vocab.json": "ce99b4cb2983d118806ce0a8b777a35b093e2000a503ebde25853284c9dfa003",
    "merges.txt": "a9d356d7bdf1ef4949e3e748e95b8e10ad9d4e2e838eddc38a0a7b6b94d1db8d",
    "chat_template.jinja": "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041",
}


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint_tree(root: Path) -> dict[str, Any]:
    root = root.resolve()
    if not root.is_dir():
        raise ValueError(f"checkpoint path is not a directory: {root}")
    files = []
    aggregate = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file() and p.suffix in FINGERPRINT_SUFFIXES):
        relative = path.relative_to(root).as_posix()
        size = path.stat().st_size
        digest = sha256_file(path)
        files.append({"path": relative, "size": size, "sha256": digest})
        aggregate.update(relative.encode())
        aggregate.update(b"\0")
        aggregate.update(str(size).encode())
        aggregate.update(b"\0")
        aggregate.update(digest.encode())
        aggregate.update(b"\n")
    if not files:
        raise ValueError(f"no checkpoint files found under {root}")
    return {"algorithm": "sha256-tree-v1", "digest": aggregate.hexdigest(), "files": files}


def _text_config(data: dict[str, Any]) -> dict[str, Any]:
    if data.get("model_type") == "qwen3_5_text":
        return data
    text = data.get("text_config")
    if not isinstance(text, dict):
        raise ValueError("config.json must be qwen3_5_text or expose text_config")
    return text


def validate_config_dict(data: dict[str, Any], expected: Geometry, label: str) -> None:
    text = _text_config(data)
    if text.get("model_type") != "qwen3_5_text":
        raise ValueError(f"{label}: model_type must be 'qwen3_5_text'")
    rope = text.get("rope_parameters")
    if not isinstance(rope, dict):
        raise ValueError(f"{label}: rope_parameters is required")
    partial = float(rope.get("partial_rotary_factor", 1.0))
    actual = {
        "layers": text.get("num_hidden_layers"),
        "hidden_size": text.get("hidden_size"),
        "attention_heads": text.get("num_attention_heads"),
        "kv_heads": text.get("num_key_value_heads"),
        "head_dim": text.get("head_dim"),
        "linear_num_key_heads": text.get("linear_num_key_heads"),
        "linear_num_value_heads": text.get("linear_num_value_heads"),
        "linear_key_head_dim": text.get("linear_key_head_dim"),
        "linear_value_head_dim": text.get("linear_value_head_dim"),
        "linear_conv_kernel_dim": text.get("linear_conv_kernel_dim"),
        "max_position_embeddings": text.get("max_position_embeddings"),
        "vocab_size": text.get("vocab_size"),
        "rope_theta": float(rope.get("rope_theta", 0.0)),
        "rotary_dim": int(int(text.get("head_dim", 0)) * partial),
    }
    for name, wanted in asdict(expected).items():
        if actual[name] != wanted:
            raise ValueError(f"{label}: {name} mismatch, expected {wanted}, got {actual[name]}")
    layer_types = text.get("layer_types")
    wanted_types = ["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(expected.layers)]
    if layer_types != wanted_types:
        raise ValueError(f"{label}: layer_types must use the 3 linear + 1 full attention pattern")


def load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text())
    except FileNotFoundError:
        raise ValueError(f"required file not found: {path}") from None
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def validate_target_files(target: Path, adapter: Path | None = None) -> dict[str, Any]:
    target = target.resolve()
    validate_config_dict(load_json(target / "config.json"), TARGET_GEOMETRY, "target")
    weight_files = [
        path for path in target.rglob("*")
        if path.is_file() and path.suffix in {".safetensors", ".bin"}
    ]
    if not weight_files:
        raise ValueError("target checkpoint contains no .safetensors or .bin weight files")
    target_fp = fingerprint_tree(target)
    result: dict[str, Any] = {"target": target_fp}
    if adapter is not None:
        adapter = adapter.resolve()
        config = load_json(adapter / "adapter_config.json")
        if config.get("peft_type") not in {"LORA", "ADALORA"}:
            raise ValueError("adapter must be a PEFT LoRA/AdaLoRA adapter")
        if not any((adapter / name).is_file() for name in ("adapter_model.safetensors", "adapter_model.bin")):
            raise ValueError("adapter weights not found")
        result["adapter"] = fingerprint_tree(adapter)
        result["adapter_base_model_name_or_path"] = config.get("base_model_name_or_path")
    return result


def validate_base_mapper(
    mapper: Path,
    current_fingerprints: dict[str, Any],
    target_config: dict[str, Any],
    target_path: Path,
) -> dict[str, Any]:
    """Validate a prior builder artifact and prove the customized target's lineage."""
    mapper = mapper.resolve()
    if not mapper.is_file():
        raise ValueError(f"base mapper artifact not found: {mapper}")
    manifest_path = mapper.parent / "manifest.json"
    manifest = load_json(manifest_path)
    if manifest.get("format") != "qwen35-onprem-mapper-manifest-v2":
        raise ValueError("base mapper manifest has an unsupported format")
    source = manifest.get("source")
    if source != {"model_id": SOURCE_MODEL_ID, "revision": SOURCE_REVISION}:
        raise ValueError("base mapper source does not match the pinned source")
    if manifest.get("adapter") is not None:
        raise ValueError("base mapper must be a general mapper built without an adapter")
    original_revision = manifest.get("target", {}).get("revision")
    original_target_fp = manifest.get("fingerprints", {}).get("target", {}).get("digest")
    if not isinstance(original_revision, str) or original_revision != original_target_fp:
        raise ValueError("base mapper manifest does not contain a consistent original target fingerprint")
    mapper_row = manifest.get("mapper")
    if not isinstance(mapper_row, dict) or mapper_row.get("sha256") != sha256_file(mapper):
        raise ValueError("base mapper checksum does not match its manifest")

    adapter_fp = current_fingerprints.get("adapter")
    if adapter_fp is not None:
        if current_fingerprints["target"]["digest"] != original_revision:
            raise ValueError("LoRA base checkpoint does not match the base mapper target fingerprint")
        declared_base = current_fingerprints.get("adapter_base_model_name_or_path")
        accepted_bases = {
            str(target_path.resolve()),
            target_config.get("_name_or_path"),
            target_config.get("name_or_path"),
        }
        accepted_bases.discard(None)
        if declared_base not in accepted_bases:
            raise ValueError("LoRA adapter does not declare the supplied target checkpoint as its base model")
        lineage = "lora"
    else:
        declared_base = target_config.get(FULL_FINETUNE_BASE_FINGERPRINT_FIELD)
        if declared_base != original_revision:
            raise ValueError(
                "full fine-tune config.json must declare "
                f"{FULL_FINETUNE_BASE_FINGERPRINT_FIELD}={original_revision}"
            )
        if current_fingerprints["target"]["digest"] == original_revision:
            raise ValueError("warm-start target must be a customized checkpoint, not the original base target")
        lineage = "full_finetune"

    return {
        "path": str(mapper),
        "sha256": mapper_row["sha256"],
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "manifest_format": manifest["format"],
        "builder_version": manifest.get("builder_version"),
        "source": source,
        "original_target_revision": original_revision,
        "lineage": lineage,
        "prior_base_mapper": manifest.get("base_mapper"),
    }


def _tokenizer_file_digests(path: Path) -> dict[str, str]:
    names = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "chat_template.jinja")
    return {name: sha256_file(path / name) for name in names if (path / name).is_file()}


def validate_tokenizer_compatibility(target: Path, canonical_tokenizer: Path | None) -> dict[str, Any]:
    local = _tokenizer_file_digests(target)
    if not local:
        return {"target_tokenizer_files": "absent", "canonical_comparison": "not_required"}
    if canonical_tokenizer is None:
        raise ValueError("target contains tokenizer files, so --canonical-tokenizer-dir is required for fail-closed comparison")
    canonical = _tokenizer_file_digests(canonical_tokenizer.resolve())
    if canonical != PINNED_TOKENIZER_SHA256:
        differing = sorted(set(canonical) | set(PINNED_TOKENIZER_SHA256))
        differing = [name for name in differing if canonical.get(name) != PINNED_TOKENIZER_SHA256.get(name)]
        raise ValueError(f"canonical tokenizer directory does not match the pinned Qwen3.8 tokenizer; differing files: {differing}")
    if local != canonical:
        differing = sorted(set(local) | set(canonical))
        differing = [name for name in differing if local.get(name) != canonical.get(name)]
        raise ValueError(f"target tokenizer is incompatible with pinned Qwen3.8 tokenizer; differing files: {differing}")
    return {"target_tokenizer_files": local, "canonical_comparison": "identical"}


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)
