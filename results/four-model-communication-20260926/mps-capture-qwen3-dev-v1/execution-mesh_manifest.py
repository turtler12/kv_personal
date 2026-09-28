"""Cryptographically bind a model identity to one local HF snapshot."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any


SCHEMA_VERSION = "mesh-model-artifacts/v1"
ARTIFACT_MANIFEST_KEY = "artifact_manifest"
_REQUIRED_SPEC_KEYS = ("repo", "revision", "identity", "model_type", "path")
_REVISION = re.compile(r"^[0-9a-fA-F]{40}(?:[0-9a-fA-F]{24})?$")
_WEIGHT = re.compile(
    r"^(?:model(?:-\d{5}-of-\d{5})?\.safetensors|"
    r"pytorch_model(?:-\d{5}-of-\d{5})?\.bin)$"
)
_INDEX_NAMES = {"model.safetensors.index.json", "pytorch_model.bin.index.json"}
_TOKENIZER_NAMES = {
    "added_tokens.json",
    "merges.txt",
    "sentencepiece.bpe.model",
    "special_tokens_map.json",
    "spiece.model",
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "vocab.json",
    "vocab.txt",
}
_HASH_CACHE: dict[tuple[str, int, int, int, int, int], str] = {}


def _validated_spec(spec: Mapping[str, Any]) -> tuple[dict[str, Any], Path]:
    if not isinstance(spec, Mapping):
        raise TypeError("model spec must be a mapping")
    missing = [key for key in _REQUIRED_SPEC_KEYS if key not in spec]
    if missing:
        raise ValueError(f"model spec is missing required keys: {missing}")
    values = {key: spec[key] for key in _REQUIRED_SPEC_KEYS}
    if any(not isinstance(value, str) or not value for value in values.values()):
        raise ValueError("model spec identity, type, and path fields must be non-empty strings")
    repo = values["repo"]
    revision = values["revision"]
    if "/" not in repo or "@" in repo or not _REVISION.fullmatch(revision):
        raise ValueError("model repo/revision must be canonical public HF identifiers")
    if values["identity"] != f"{repo}@{revision}":
        raise ValueError("model identity must exactly equal repo@revision")
    snapshot = Path(values["path"]).expanduser()
    # Check the logical snapshot path. Individual HF files commonly resolve to
    # sibling blob storage, whose parent name is deliberately not the revision.
    if snapshot.name != revision:
        raise ValueError("model snapshot path must end in its declared revision")
    if not snapshot.is_dir():
        raise ValueError("model snapshot path must be an existing directory")
    return dict(spec), snapshot


def _is_relevant(relative: Path) -> bool:
    name = relative.name
    lowered = name.lower()
    return bool(
        relative == Path("config.json")
        or relative == Path("generation_config.json")
        or name in _INDEX_NAMES
        or _WEIGHT.fullmatch(name)
        or name in _TOKENIZER_NAMES
        or lowered.endswith("_config.json")
        or "tokenizer" in lowered
        or "tokenization" in lowered
        or "chat_template" in lowered
        or relative.suffix.lower() == ".jinja"
    )


def _inventory(snapshot: Path) -> dict[str, Path]:
    files: dict[str, Path] = {}
    for candidate in snapshot.rglob("*"):
        if not candidate.is_file():
            continue
        relative = candidate.relative_to(snapshot)
        if _is_relevant(relative):
            logical = relative.as_posix()
            if logical in files:
                raise ValueError(f"duplicate model artifact path: {logical}")
            files[logical] = candidate
    if "config.json" not in files:
        raise ValueError("model snapshot is missing config.json")
    weights = {name for name in files if _WEIGHT.fullmatch(Path(name).name)}
    if not weights:
        raise ValueError("model snapshot contains no supported weight files")
    _validate_weight_index(files, weights)
    return dict(sorted(files.items()))


def _validate_weight_index(files: Mapping[str, Path], weights: set[str]) -> None:
    indexes = [name for name in files if Path(name).name in _INDEX_NAMES]
    if len(indexes) > 1:
        raise ValueError("model snapshot contains multiple weight indexes")
    if len(weights) > 1 and not indexes:
        raise ValueError("sharded model weights require an index")
    if not indexes:
        return
    try:
        payload = json.loads(files[indexes[0]].read_text(encoding="utf-8"))
        weight_map = payload["weight_map"]
    except (OSError, UnicodeError, json.JSONDecodeError, KeyError, TypeError) as exc:
        raise ValueError("model weight index is invalid") from exc
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError("model weight index must contain a non-empty weight_map")
    indexed = {str(value) for value in weight_map.values()}
    if indexed != weights:
        raise ValueError("model weight index and snapshot shards differ")


def _sha256(path: Path) -> tuple[str, int]:
    stat = path.stat()
    key = (
        str(path.absolute()),
        int(stat.st_dev),
        int(stat.st_ino),
        int(stat.st_size),
        int(stat.st_mtime_ns),
        int(stat.st_ctime_ns),
    )
    digest = _HASH_CACHE.get(key)
    if digest is None:
        hasher = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                hasher.update(chunk)
        digest = hasher.hexdigest()
        _HASH_CACHE[key] = digest
    return digest, int(stat.st_size)


def _configured_model_type(config_path: Path) -> str:
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("model config.json is invalid") from exc
    model_type = config.get("model_type") if isinstance(config, dict) else None
    if not isinstance(model_type, str) or not model_type:
        raise ValueError("model config.json requires model_type")
    return model_type


def _artifact_manifest(spec: Mapping[str, Any], snapshot: Path) -> dict[str, Any]:
    files = _inventory(snapshot)
    if _configured_model_type(files["config.json"]) != spec["model_type"]:
        raise ValueError("model config model_type differs from the model spec")
    entries = [
        {"path": logical, "sha256": digest, "bytes": size}
        for logical, path in files.items()
        for digest, size in [_sha256(path)]
    ]
    total_bytes = sum(entry["bytes"] for entry in entries)
    binding = {
        "schema_version": SCHEMA_VERSION,
        "identity": spec["identity"],
        "model_type": spec["model_type"],
        "files": entries,
        "total_bytes": total_bytes,
    }
    binding["manifest_sha256"] = hashlib.sha256(
        json.dumps(binding, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return binding


def freeze_model_spec(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copy of ``spec`` cryptographically bound to its local snapshot."""

    frozen, snapshot = _validated_spec(spec)
    frozen.pop(ARTIFACT_MANIFEST_KEY, None)
    frozen[ARTIFACT_MANIFEST_KEY] = _artifact_manifest(frozen, snapshot)
    return frozen


def verify_model_spec(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Stream-verify a frozen spec and return a plain validated copy."""

    validated, snapshot = _validated_spec(spec)
    expected = validated.get(ARTIFACT_MANIFEST_KEY)
    if not isinstance(expected, dict):
        raise ValueError("model spec requires a frozen artifact_manifest")
    observed = _artifact_manifest(validated, snapshot)
    if expected != observed:
        raise ValueError("model snapshot artifacts differ from the frozen manifest")
    return validated


def freeze_manifest(input_path: str | Path, output_path: str | Path) -> Path:
    """Freeze all four model specs into a new, integrity-required manifest."""

    source = Path(input_path).expanduser()
    destination = Path(output_path).expanduser()
    if source.absolute() == destination.absolute():
        raise ValueError("frozen manifest output must differ from its input")
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite frozen manifest: {destination}")
    try:
        manifest = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("input model manifest is not valid JSON") from exc
    models = manifest.get("models") if isinstance(manifest, dict) else None
    if not isinstance(models, dict) or len(models) != 4:
        raise ValueError("input manifest must contain exactly four model specs")
    frozen_models: dict[str, dict[str, Any]] = {}
    for alias, spec in models.items():
        if not isinstance(alias, str) or not alias or not isinstance(spec, Mapping):
            raise ValueError("manifest models must map non-empty aliases to model specs")
        frozen_models[alias] = freeze_model_spec(spec)
    result = dict(manifest)
    result["models"] = frozen_models
    result["require_model_integrity"] = True
    encoded = json.dumps(result, indent=2, sort_keys=True) + "\n"
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with destination.open("x", encoding="utf-8") as handle:
            handle.write(encoded)
    except FileExistsError:
        raise FileExistsError(f"refusing to overwrite frozen manifest: {destination}") from None
    return destination


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Freeze four local model snapshots into a new integrity manifest."
    )
    parser.add_argument("input", type=Path, help="existing four-model JSON manifest")
    parser.add_argument("output", type=Path, help="new JSON path; must not exist")
    arguments = parser.parse_args(argv)
    freeze_manifest(arguments.input, arguments.output)
    return 0


__all__ = [
    "ARTIFACT_MANIFEST_KEY",
    "SCHEMA_VERSION",
    "freeze_manifest",
    "freeze_model_spec",
    "main",
    "verify_model_spec",
]


if __name__ == "__main__":  # pragma: no cover - exercised through the public CLI
    sys.exit(main())
