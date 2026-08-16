"""Compatibility fingerprints for real-model KV-cache transfer.

The functions in this module consume already-loaded Hugging Face config and
Tokenizer objects. They never call Hugging Face download APIs.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from .artifacts import sha256_file

_PINNED_REVISION_RE = re.compile(r"^[0-9a-f]{40}$", re.IGNORECASE)
DEFAULT_TOKEN_ID_PROBES: Mapping[str, str] = {
    "plain": "KV transfer compatibility probe.",
    "chat": "System: be concise.\nUser: remember alpha=17.",
}
CORE_RAW_TOKENIZER_ARTIFACTS = ("tokenizer.json", "vocab.json", "merges.txt")


@dataclass(frozen=True, slots=True)
class ArtifactDigest:
    """SHA-256 identity for one local snapshot artifact."""

    relative_path: str
    sha256: str
    size_bytes: int

    def to_dict(self) -> dict[str, str | int]:
        return {
            "relative_path": self.relative_path,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
        }


@dataclass(frozen=True, slots=True)
class CacheShape:
    """Expected per-layer cache tensor shape for keys and values."""

    key: tuple[int, ...]
    value: tuple[int, ...]
    sequence_axis: int = -2
    layout: str = "batch_heads_sequence_head_dim"

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": list(self.key),
            "value": list(self.value),
            "sequence_axis": self.sequence_axis,
            "layout": self.layout,
        }


@dataclass(frozen=True, slots=True)
class TransformerFingerprint:
    """Model fields that must match before a cache can be reused."""

    architectures: tuple[str, ...]
    model_type: str
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rope: Mapping[str, Any]
    sliding_window_active: bool
    cache_shape: CacheShape

    def to_dict(self) -> dict[str, Any]:
        return {
            "architectures": list(self.architectures),
            "model_type": self.model_type,
            "hidden_size": self.hidden_size,
            "num_hidden_layers": self.num_hidden_layers,
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "head_dim": self.head_dim,
            "rope": _jsonable(self.rope),
            "sliding_window_active": self.sliding_window_active,
            "cache_shape": self.cache_shape.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class TokenizerFingerprint:
    """Tokenizer fields that must be exact for a transfer attempt."""

    vocab_sha256: str
    special_tokens_sha256: str
    chat_template_sha256: str
    token_ids_by_probe: Mapping[str, tuple[int, ...]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "vocab_sha256": self.vocab_sha256,
            "special_tokens_sha256": self.special_tokens_sha256,
            "chat_template_sha256": self.chat_template_sha256,
            "token_ids_by_probe": {
                key: list(value) for key, value in sorted(self.token_ids_by_probe.items())
            },
        }


@dataclass(frozen=True, slots=True)
class ModelCompatibility:
    """Full local fingerprint for one side of a cache transfer."""

    model_id: str
    revision: str
    snapshot_path: str
    transformer: TransformerFingerprint
    tokenizer: TokenizerFingerprint
    artifacts: tuple[ArtifactDigest, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "revision": self.revision,
            "snapshot_path": self.snapshot_path,
            "transformer": self.transformer.to_dict(),
            "tokenizer": self.tokenizer.to_dict(),
            "artifacts": [artifact.to_dict() for artifact in self.artifacts],
        }


@dataclass(frozen=True, slots=True)
class CompatibilityManifest:
    """A versioned source/target compatibility manifest."""

    adapter_version: str
    source: ModelCompatibility
    target: ModelCompatibility

    def to_dict(self) -> dict[str, Any]:
        return {
            "adapter_version": self.adapter_version,
            "source": self.source.to_dict(),
            "target": self.target.to_dict(),
        }


def build_compatibility_manifest(
    *,
    source_model_id: str,
    source_revision: str,
    source_config: object,
    source_tokenizer: object,
    source_snapshot_path: str | Path,
    target_model_id: str,
    target_revision: str,
    target_config: object,
    target_tokenizer: object,
    target_snapshot_path: str | Path,
    token_id_probes: Mapping[str, str] | None = None,
    adapter_version: str = "real-kv-transfer-poc/v1",
    batch_size: int = 1,
    sequence_length: int = 1,
) -> CompatibilityManifest:
    """Build a local manifest without loading or downloading any model files."""

    probes = DEFAULT_TOKEN_ID_PROBES if token_id_probes is None else token_id_probes
    return CompatibilityManifest(
        adapter_version=adapter_version,
        source=build_model_compatibility(
            model_id=source_model_id,
            revision=source_revision,
            hf_config=source_config,
            tokenizer=source_tokenizer,
            snapshot_path=source_snapshot_path,
            token_id_probes=probes,
            batch_size=batch_size,
            sequence_length=sequence_length,
        ),
        target=build_model_compatibility(
            model_id=target_model_id,
            revision=target_revision,
            hf_config=target_config,
            tokenizer=target_tokenizer,
            snapshot_path=target_snapshot_path,
            token_id_probes=probes,
            batch_size=batch_size,
            sequence_length=sequence_length,
        ),
    )


def build_model_compatibility(
    *,
    model_id: str,
    revision: str,
    hf_config: object,
    tokenizer: object,
    snapshot_path: str | Path,
    token_id_probes: Mapping[str, str] | None = None,
    batch_size: int = 1,
    sequence_length: int = 1,
) -> ModelCompatibility:
    """Fingerprint one already-loaded model config and tokenizer."""

    if not model_id:
        raise ValueError("model_id must be non-empty")
    if not _PINNED_REVISION_RE.fullmatch(revision):
        raise ValueError("revision must be a pinned 40-character commit SHA")
    snapshot = Path(snapshot_path)
    probes = DEFAULT_TOKEN_ID_PROBES if token_id_probes is None else token_id_probes
    return ModelCompatibility(
        model_id=model_id,
        revision=revision,
        snapshot_path=str(snapshot),
        transformer=_transformer_fingerprint(
            hf_config,
            batch_size=batch_size,
            sequence_length=sequence_length,
        ),
        tokenizer=_tokenizer_fingerprint(tokenizer, probes),
        artifacts=snapshot_artifact_hashes(snapshot),
    )


def compare_compatibility(manifest: CompatibilityManifest) -> tuple[str, ...]:
    """Return exact incompatibility reasons. Empty means transfer is allowed."""

    reasons: list[str] = []
    source = manifest.source
    target = manifest.target
    if source.tokenizer.vocab_sha256 != target.tokenizer.vocab_sha256:
        reasons.append("tokenizer vocabulary differs")
    if source.tokenizer.special_tokens_sha256 != target.tokenizer.special_tokens_sha256:
        reasons.append("tokenizer special tokens differ")
    if source.tokenizer.chat_template_sha256 != target.tokenizer.chat_template_sha256:
        reasons.append("tokenizer chat template differs")
    if source.tokenizer.token_ids_by_probe != target.tokenizer.token_ids_by_probe:
        reasons.append("token IDs for compatibility probes differ")

    source_transformer = source.transformer
    target_transformer = target.transformer
    # Hidden width, query-head count, and layer count may differ across model
    # sizes. They do not appear in the transferred cache tensor. The mapper
    # explicitly resolves the layer relationship and only requires matched KV
    # heads and per-head dimensions. The 1.7B -> 4B diagnostic pair differs in
    # depth (28 vs. 36) and query-head count, so those are recorded rather than
    # treated as universal compatibility requirements.
    compared_fields = (
        "architectures",
        "model_type",
        "num_key_value_heads",
        "head_dim",
        "rope",
        "cache_shape",
    )
    for field_name in compared_fields:
        if getattr(source_transformer, field_name) != getattr(target_transformer, field_name):
            reasons.append(f"transformer {field_name} differs")
    if source_transformer.sliding_window_active or target_transformer.sliding_window_active:
        reasons.append("sliding-window attention is not supported")
    return tuple(reasons)


def apply_compatibility_policy(
    manifest: CompatibilityManifest,
    *,
    allow_chat_template_mismatch_for_raw_tokens: bool = False,
) -> tuple[tuple[str, ...], tuple[Mapping[str, Any], ...]]:
    """Apply explicit, evidence-carrying waivers to strict compatibility reasons.

    A chat template affects how structured messages are rendered, but the real
    transfer pipeline evaluates already-rendered raw token sequences.  Sibling
    checkpoints may therefore opt into a narrowly scoped waiver only when the
    raw tokenizer implementation artifacts, vocabulary, special tokens, and
    probe encodings remain byte-identical.  Every other compatibility reason
    remains fatal.
    """

    reasons = list(compare_compatibility(manifest))
    waivers: list[Mapping[str, Any]] = []
    reason = "tokenizer chat template differs"
    if not allow_chat_template_mismatch_for_raw_tokens or reason not in reasons:
        return tuple(reasons), tuple(waivers)

    source_artifacts = {
        artifact.relative_path: artifact.sha256 for artifact in manifest.source.artifacts
    }
    target_artifacts = {
        artifact.relative_path: artifact.sha256 for artifact in manifest.target.artifacts
    }
    artifact_hashes = {
        name: {
            "source": source_artifacts.get(name),
            "target": target_artifacts.get(name),
        }
        for name in CORE_RAW_TOKENIZER_ARTIFACTS
    }
    byte_identical_artifacts = all(
        hashes["source"] is not None and hashes["source"] == hashes["target"]
        for hashes in artifact_hashes.values()
    )
    # Recent Qwen sibling releases serialize the same BPE merge table in two
    # tokenizer.json schema variants: pairs versus space-delimited strings,
    # with an explicit versus implicit false ``ignore_merges`` flag.  Preserve
    # the strict byte check by default, but accept that narrowly normalized
    # representation when the separately pinned vocab and merges artifacts are
    # byte-identical.  All other tokenizer.json differences remain fatal.
    external_bpe_artifacts_match = all(
        artifact_hashes[name]["source"] is not None
        and artifact_hashes[name]["source"] == artifact_hashes[name]["target"]
        for name in ("vocab.json", "merges.txt")
    )
    semantic_tokenizer_json_match = _equivalent_tokenizer_json(
        Path(manifest.source.snapshot_path) / "tokenizer.json",
        Path(manifest.target.snapshot_path) / "tokenizer.json",
    )
    core_artifacts_match = byte_identical_artifacts or (
        external_bpe_artifacts_match and semantic_tokenizer_json_match
    )
    tokenizer = manifest.source.tokenizer
    target_tokenizer = manifest.target.tokenizer
    raw_identity_matches = (
        tokenizer.vocab_sha256 == target_tokenizer.vocab_sha256
        and tokenizer.special_tokens_sha256 == target_tokenizer.special_tokens_sha256
        and tokenizer.token_ids_by_probe == target_tokenizer.token_ids_by_probe
    )
    if not core_artifacts_match or not raw_identity_matches:
        return tuple(reasons), tuple(waivers)

    reasons.remove(reason)
    waivers.append(
        {
            "reason": reason,
            "scope": "already-rendered raw token sequences only",
            "core_raw_tokenizer_artifacts": artifact_hashes,
            "source_chat_template_sha256": tokenizer.chat_template_sha256,
            "target_chat_template_sha256": target_tokenizer.chat_template_sha256,
        }
    )
    return tuple(reasons), tuple(waivers)


def _equivalent_tokenizer_json(source_path: Path, target_path: Path) -> bool:
    """Compare tokenizer JSON after only known lossless BPE normalization."""

    try:
        source = _canonical_tokenizer_json(source_path)
        target = _canonical_tokenizer_json(target_path)
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return False
    return source == target


def _canonical_tokenizer_json(path: Path) -> Mapping[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("model"), dict):
        raise ValueError("tokenizer.json must contain a model mapping")
    model = payload["model"]
    model.setdefault("ignore_merges", False)
    merges = model.get("merges")
    if not isinstance(merges, list):
        raise ValueError("tokenizer.json model.merges must be a list")
    normalized_merges: list[list[str]] = []
    for merge in merges:
        if isinstance(merge, str):
            parts = merge.split(" ")
        elif isinstance(merge, list):
            parts = merge
        else:
            raise TypeError("unsupported tokenizer merge representation")
        if len(parts) != 2 or not all(isinstance(part, str) for part in parts):
            raise ValueError("tokenizer merge must contain exactly two strings")
        normalized_merges.append(parts)
    model["merges"] = normalized_merges
    return payload


def assert_compatible(manifest: CompatibilityManifest) -> None:
    """Raise if the source and target manifests cannot safely share cache state."""

    reasons = compare_compatibility(manifest)
    if reasons:
        raise ValueError("KV transfer is incompatible: " + "; ".join(reasons))


def snapshot_artifact_hashes(snapshot_path: str | Path) -> tuple[ArtifactDigest, ...]:
    """Hash every local file under a Hugging Face snapshot path."""

    root = Path(snapshot_path)
    if not root.exists():
        raise FileNotFoundError(root)
    if root.is_file():
        return (
            ArtifactDigest(
                relative_path=root.name,
                sha256=sha256_file(root),
                size_bytes=root.stat().st_size,
            ),
        )
    files = sorted(path for path in root.rglob("*") if path.is_file())
    if not files:
        raise ValueError(f"snapshot path contains no files: {root}")
    return tuple(
        ArtifactDigest(
            relative_path=path.relative_to(root).as_posix(),
            sha256=sha256_file(path),
            size_bytes=path.stat().st_size,
        )
        for path in files
    )


def manifest_sha256(manifest: CompatibilityManifest) -> str:
    """Return a stable SHA-256 digest for a compatibility manifest."""

    return hashlib.sha256(_stable_json_bytes(manifest.to_dict())).hexdigest()


def _transformer_fingerprint(
    config: object,
    *,
    batch_size: int,
    sequence_length: int,
) -> TransformerFingerprint:
    hidden_size = _positive_int(_config_value(config, "hidden_size"), "hidden_size")
    num_attention_heads = _positive_int(
        _config_value(config, "num_attention_heads"), "num_attention_heads"
    )
    num_hidden_layers = _positive_int(
        _config_value(config, "num_hidden_layers"), "num_hidden_layers"
    )
    num_key_value_heads = _optional_positive_int(
        _config_value(config, "num_key_value_heads"), "num_key_value_heads"
    )
    if num_key_value_heads is None:
        num_key_value_heads = num_attention_heads
    raw_head_dim = _config_value(config, "head_dim")
    if raw_head_dim is not None:
        # Qwen3 records the attention projection width explicitly. In particular,
        # Qwen3-0.6B has hidden_size=1024, 16 query heads, and head_dim=128, so the
        # query projection is wider than the residual stream. Only infer the
        # legacy hidden_size / num_attention_heads relationship when a checkpoint
        # does not expose head_dim.
        head_dim = _positive_int(raw_head_dim, "head_dim")
    else:
        if hidden_size % num_attention_heads != 0:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        head_dim = hidden_size // num_attention_heads
    if batch_size <= 0 or sequence_length <= 0:
        raise ValueError("batch_size and sequence_length must be positive")
    layer_shape = (batch_size, num_key_value_heads, sequence_length, head_dim)
    return TransformerFingerprint(
        architectures=_string_tuple(_config_value(config, "architectures"), "architectures"),
        model_type=_required_string(_config_value(config, "model_type"), "model_type"),
        hidden_size=hidden_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        rope=_rope_config(config),
        sliding_window_active=_sliding_window_active(config),
        cache_shape=CacheShape(key=layer_shape, value=layer_shape),
    )


def _tokenizer_fingerprint(
    tokenizer: object,
    token_id_probes: Mapping[str, str],
) -> TokenizerFingerprint:
    vocab = _tokenizer_vocab(tokenizer)
    special_tokens = _jsonable(_tokenizer_attr(tokenizer, "special_tokens_map") or {})
    chat_template = _tokenizer_attr(tokenizer, "chat_template") or ""
    return TokenizerFingerprint(
        vocab_sha256=_json_sha256(vocab),
        special_tokens_sha256=_json_sha256(special_tokens),
        chat_template_sha256=_json_sha256(str(chat_template)),
        token_ids_by_probe={
            name: _encode_token_ids(tokenizer, text)
            for name, text in sorted(token_id_probes.items())
        },
    )


def _tokenizer_vocab(tokenizer: object) -> Mapping[str, int]:
    get_vocab = cast(object, getattr(tokenizer, "get_vocab", None))
    if callable(get_vocab):
        raw = cast(Callable[[], object], get_vocab)()
    else:
        raw = _tokenizer_attr(tokenizer, "vocab")
    if not isinstance(raw, Mapping):
        raise ValueError("tokenizer must expose get_vocab() or vocab")
    raw_mapping = cast(Mapping[object, object], raw)
    output: dict[str, int] = {}
    for key, value in raw_mapping.items():
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("tokenizer vocab IDs must be integers")
        output[str(key)] = value
    return output


def _encode_token_ids(tokenizer: object, text: str) -> tuple[int, ...]:
    encode = cast(object, getattr(tokenizer, "encode", None))
    if callable(encode):
        encode_callable = encode
        try:
            raw = encode_callable(text, add_special_tokens=False)
        except TypeError:
            raw = encode_callable(text)
    else:
        if not callable(tokenizer):
            raise ValueError("tokenizer must expose encode() or be callable")
        raw_payload = tokenizer(text, add_special_tokens=False)
        if not isinstance(raw_payload, Mapping):
            raise ValueError("tokenizer call must return a mapping with input_ids")
        payload = cast(Mapping[str, object], raw_payload)
        raw = payload.get("input_ids")
    if not isinstance(raw, Sequence) or isinstance(raw, str | bytes):
        raise ValueError("tokenizer returned non-sequence token IDs")
    raw_ids = cast(Sequence[object], raw)
    ids: list[int] = []
    for index, value in enumerate(raw_ids):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"tokenizer returned non-integer token ID at {index}")
        ids.append(value)
    return tuple(ids)


def _config_value(config: object, name: str) -> Any:
    if isinstance(config, Mapping):
        mapping = cast(Mapping[str, object], config)
        return mapping.get(name)
    to_dict = getattr(config, "to_dict", None)
    if callable(to_dict):
        payload = to_dict()
        if isinstance(payload, Mapping) and name in payload:
            mapping = cast(Mapping[str, object], payload)
            return mapping[name]
    return getattr(config, name, None)


def _tokenizer_attr(tokenizer: object, name: str) -> Any:
    if isinstance(tokenizer, Mapping):
        mapping = cast(Mapping[str, object], tokenizer)
        return mapping.get(name)
    return getattr(tokenizer, name, None)


def _rope_config(config: object) -> Mapping[str, Any]:
    return {
        "rope_theta": _jsonable(_config_value(config, "rope_theta")),
        "rope_scaling": _jsonable(_config_value(config, "rope_scaling")),
        "rope_type": _jsonable(_config_value(config, "rope_type")),
        "max_position_embeddings": _jsonable(_config_value(config, "max_position_embeddings")),
    }


def _sliding_window_active(config: object) -> bool:
    use_sliding_window = _config_value(config, "use_sliding_window")
    sliding_window = _config_value(config, "sliding_window")
    if isinstance(use_sliding_window, bool) and use_sliding_window:
        return True
    if isinstance(sliding_window, bool):
        return sliding_window
    if isinstance(sliding_window, int | float):
        return sliding_window > 0
    return sliding_window is not None


def _string_tuple(raw: Any, name: str) -> tuple[str, ...]:
    if raw is None:
        return ()
    if isinstance(raw, str):
        return (raw,)
    if not isinstance(raw, Sequence) or isinstance(raw, bytes):
        raise ValueError(f"{name} must be a string or sequence of strings")
    raw_values = cast(Sequence[object], raw)
    values: list[str] = []
    for index, value in enumerate(raw_values):
        if not isinstance(value, str) or not value:
            raise ValueError(f"{name}[{index}] must be a non-empty string")
        values.append(value)
    return tuple(values)


def _required_string(raw: Any, name: str) -> str:
    if not isinstance(raw, str) or not raw:
        raise ValueError(f"{name} must be a non-empty string")
    return raw


def _positive_int(raw: Any, name: str) -> int:
    value = _optional_positive_int(raw, name)
    if value is None:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _optional_positive_int(raw: Any, name: str) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int) or raw <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return raw


def _json_sha256(value: Any) -> str:
    return hashlib.sha256(_stable_json_bytes(value)).hexdigest()


def _stable_json_bytes(value: Any) -> bytes:
    return json.dumps(
        _jsonable(value),
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        mapping = cast(Mapping[object, object], value)
        return {
            str(key): _jsonable(item)
            for key, item in sorted(mapping.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray):
        sequence = cast(Sequence[object], value)
        return [_jsonable(item) for item in sequence]
    if isinstance(value, Path):
        return str(value)
    return value
