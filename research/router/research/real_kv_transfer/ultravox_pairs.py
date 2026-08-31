"""Pinned model-pair registry and fail-closed checks for Ultravox 8B -> 1B.

This module performs no network or GPU work.  Pair A (v0.5) remains the default.
Pair B (v0.3) is deliberately inaccessible unless the operator records all three
campaign gates in the environment.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

PAIR_ENV = "ULTRAVOX_PAIR"
PAIR_B_ENABLE_ENV = "ULTRAVOX_ENABLE_OPTIONAL_PAIR_B"
PAIR_A_COMPLETE_ENV = "ULTRAVOX_PAIR_A_COMPLETE"
PAIR_B_REMAINING_MINUTES_ENV = "ULTRAVOX_PAIR_B_REMAINING_MINUTES"
PAIR_B_MINIMUM_MINUTES = 180
LOCAL_PIN_MANIFEST = "kv-transfer-pin.json"
CAPTURE_FORMAT = "ultravox-content-cache-v2"


@dataclass(frozen=True, slots=True)
class KVGeometry:
    layers: int
    attention_heads: int
    kv_heads: int
    hidden_size: int
    head_dim: int
    base_vocab_size: int = 128256
    audio_token_id: int = 128256


@dataclass(frozen=True, slots=True)
class ModelPin:
    role: str
    model_id: str
    revision: str
    backbone_model_id: str
    backbone_revision: str
    tokenizer_model_id: str
    tokenizer_revision: str
    geometry: KVGeometry
    external_backbone: bool = True

    @property
    def pin(self) -> str:
        return f"{self.model_id}@{self.revision}"


@dataclass(frozen=True, slots=True)
class PairSpec:
    key: str
    label: str
    source: ModelPin
    target: ModelPin
    optional: bool = False


GEOMETRY_8B = KVGeometry(32, 32, 8, 4096, 128)
GEOMETRY_1B = KVGeometry(16, 32, 8, 2048, 64)

PAIR_V05 = PairSpec(
    key="v05",
    label="official Ultravox v0.5 Llama 3.1 8B -> v0.5 Llama 3.2 1B",
    source=ModelPin(
        "source",
        "fixie-ai/ultravox-v0_5-llama-3_1-8b",
        "94aa77f70ca548e669ea61f737e159b2fddbb7f7",
        "NousResearch/Meta-Llama-3.1-8B-Instruct",
        "d10aef7999a2b5ba950ab3974312feeedbfe0b77",
        "fixie-ai/ultravox-v0_5-llama-3_1-8b",
        "94aa77f70ca548e669ea61f737e159b2fddbb7f7",
        GEOMETRY_8B,
    ),
    target=ModelPin(
        "target",
        "fixie-ai/ultravox-v0_5-llama-3_2-1b",
        "b95bec8ab291eeb04b5cd600dd473377f6b79026",
        "unsloth/Llama-3.2-1B-Instruct",
        "5a8abab4a5d6f164389b1079fb721cfab8d7126c",
        "fixie-ai/ultravox-v0_5-llama-3_2-1b",
        "b95bec8ab291eeb04b5cd600dd473377f6b79026",
        GEOMETRY_1B,
    ),
)

PAIR_V03 = PairSpec(
    key="v03",
    label="official Ultravox v0.3 Llama 3.1 8B -> v0.3 Llama 3.2 1B",
    source=ModelPin(
        "source",
        "fixie-ai/ultravox-v0_3",
        "7c5f93965ed2174c853e253c415ddecedef87cc6",
        "meta-llama/Meta-Llama-3.1-8B-Instruct",
        "0e9e39f249a16976918f6564b8830bc894c89659",
        "fixie-ai/ultravox-v0_3",
        "7c5f93965ed2174c853e253c415ddecedef87cc6",
        GEOMETRY_8B,
        external_backbone=False,
    ),
    target=ModelPin(
        "target",
        "fixie-ai/ultravox-v0_3-llama-3_2-1b",
        "48a127493886df1e54c17d612650ae383a6357f6",
        "meta-llama/Llama-3.2-1B-Instruct",
        "9213176726f574b556790deb65791e0c5aa438b6",
        "fixie-ai/ultravox-v0_3-llama-3_2-1b",
        "48a127493886df1e54c17d612650ae383a6357f6",
        GEOMETRY_1B,
    ),
    optional=True,
)

PAIRS: Mapping[str, PairSpec] = {PAIR_V05.key: PAIR_V05, PAIR_V03.key: PAIR_V03}


def select_pair(
    key: str | None = None, *, environ: Mapping[str, str] | None = None
) -> PairSpec:
    """Select a registered pair and enforce Pair B's opt-in, ordering, and time gates."""

    env = os.environ if environ is None else environ
    selected = key or env.get(PAIR_ENV, PAIR_V05.key)
    if selected not in PAIRS:
        raise ValueError(f"unknown Ultravox pair {selected!r}; expected one of {tuple(PAIRS)}")
    pair = PAIRS[selected]
    if not pair.optional:
        return pair
    if env.get(PAIR_B_ENABLE_ENV) != "1":
        raise RuntimeError(f"optional pair B requires {PAIR_B_ENABLE_ENV}=1")
    if env.get(PAIR_A_COMPLETE_ENV) != "1":
        raise RuntimeError(f"optional pair B requires completed pair A: {PAIR_A_COMPLETE_ENV}=1")
    raw_minutes = env.get(PAIR_B_REMAINING_MINUTES_ENV)
    try:
        remaining = int(raw_minutes or "")
    except ValueError as error:
        raise RuntimeError(
            f"optional pair B requires integer {PAIR_B_REMAINING_MINUTES_ENV}"
        ) from error
    if remaining < PAIR_B_MINIMUM_MINUTES:
        raise RuntimeError(
            f"optional pair B requires at least {PAIR_B_MINIMUM_MINUTES} remaining minutes; got {remaining}"
        )
    return pair


def role_pin(pair: PairSpec, role: str) -> ModelPin:
    if role == "source":
        return pair.source
    if role == "target":
        return pair.target
    raise ValueError(f"role must be 'source' or 'target', got {role!r}")


def default_model_path(pair: PairSpec, role: str, campaign: Path | None = None) -> Path:
    root = campaign or Path.home() / "ultravox_campaign"
    if pair.key == PAIR_V05.key:
        return root / ("patched-8b" if role == "source" else "patched-1b")
    return root / "v03" / ("pinned-8b" if role == "source" else "patched-1b")


def default_capture_root(pair: PairSpec, role: str, campaign: Path | None = None) -> Path:
    root = campaign or Path.home() / "ultravox_campaign"
    name = "target-8b-openbookqa-dev" if role == "source" else "target-1b-openbookqa-dev"
    return root / name if pair.key == PAIR_V05.key else root / "v03" / name


def default_capture_summary(pair: PairSpec, role: str, campaign: Path | None = None) -> Path:
    root = campaign or Path.home() / "ultravox_campaign"
    name = "target-8b-cache-capture.json" if role == "source" else "target-1b-cache-capture.json"
    return root / name if pair.key == PAIR_V05.key else root / "v03" / name


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def expected_pin_payload(pin: ModelPin) -> dict[str, Any]:
    return {
        "format_version": "ultravox-local-pin-v1",
        "role": pin.role,
        "model_id": pin.model_id,
        "revision": pin.revision,
        "backbone_model_id": pin.backbone_model_id,
        "backbone_revision": pin.backbone_revision,
        "tokenizer_model_id": pin.tokenizer_model_id,
        "tokenizer_revision": pin.tokenizer_revision,
    }


def write_local_pin_manifest(
    model_path: Path,
    pin: ModelPin,
    *,
    wrapper_snapshot: Path,
    backbone_snapshot: Path | None = None,
) -> Path:
    """Write and immediately validate provenance for a prepared local wrapper."""

    model_path = model_path.expanduser().resolve()
    wrapper_snapshot = wrapper_snapshot.expanduser().resolve()
    payload = {
        **expected_pin_payload(pin),
        "wrapper_snapshot": str(wrapper_snapshot),
    }
    if backbone_snapshot is not None:
        payload["backbone_snapshot"] = str(backbone_snapshot.expanduser().resolve())
    path = model_path / LOCAL_PIN_MANIFEST
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    validate_local_model_pin(model_path, pin, manifest_path=path)
    return path


def validate_local_model_pin(
    model_path: Path,
    pin: ModelPin,
    *,
    manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Prove that a local or patched directory came from the registered snapshots.

    An immutable Hub cache snapshot may be used directly when its final path component
    is the wrapper commit.  A patched/copy directory must carry a manifest naming real
    immutable wrapper and backbone snapshots.  The tokenizer bytes must match the
    wrapper snapshot.  No remote branch names or unpinned nested model IDs are accepted.
    """

    model_path = model_path.expanduser().resolve()
    if not model_path.is_dir():
        raise FileNotFoundError(f"model path does not exist: {model_path}")
    direct_snapshot = model_path.name == pin.revision
    path = (manifest_path or model_path / LOCAL_PIN_MANIFEST).expanduser()
    if direct_snapshot and not path.exists() and not pin.external_backbone:
        for filename in ("config.json", "tokenizer.json"):
            if not (model_path / filename).is_file():
                raise FileNotFoundError(f"pinned snapshot is missing {filename}: {model_path}")
        return {**expected_pin_payload(pin), "wrapper_snapshot": str(model_path)}
    if not path.is_file():
        raise FileNotFoundError(
            f"pinned model manifest is required for {model_path}: expected {path}"
        )
    payload = json.loads(path.read_text())
    expected = expected_pin_payload(pin)
    for key, value in expected.items():
        if payload.get(key) != value:
            raise ValueError(
                f"{path}: {key}={payload.get(key)!r}, expected registered value {value!r}"
            )
    wrapper_snapshot = Path(str(payload.get("wrapper_snapshot", ""))).expanduser().resolve()
    if not wrapper_snapshot.is_dir() or wrapper_snapshot.name != pin.revision:
        raise ValueError(f"{path}: wrapper_snapshot is not pinned at {pin.revision}")
    tokenizer = model_path / "tokenizer.json"
    wrapper_tokenizer = wrapper_snapshot / "tokenizer.json"
    if not tokenizer.is_file() or not wrapper_tokenizer.is_file():
        raise FileNotFoundError("tokenizer.json must exist in model and wrapper snapshot")
    if _sha256(tokenizer) != _sha256(wrapper_tokenizer):
        raise ValueError("local tokenizer.json differs from the pinned wrapper snapshot")
    if pin.external_backbone:
        backbone_snapshot = Path(str(payload.get("backbone_snapshot", ""))).expanduser().resolve()
        if not backbone_snapshot.is_dir() or backbone_snapshot.name != pin.backbone_revision:
            raise ValueError(f"{path}: backbone_snapshot is not pinned at {pin.backbone_revision}")
        config = json.loads((model_path / "config.json").read_text())
        configured = Path(str(config.get("text_model_id", ""))).expanduser().resolve()
        if configured != backbone_snapshot:
            raise ValueError("patched config text_model_id does not equal pinned backbone_snapshot")
    return payload


def tokenizer_fingerprint(tokenizer: Any) -> str:
    vocab = sorted((str(token), int(index)) for token, index in tokenizer.get_vocab().items())
    payload = {
        "vocab": vocab,
        "bos_token_id": tokenizer.bos_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "pad_token_id": tokenizer.pad_token_id,
        "audio_token_id": tokenizer.convert_tokens_to_ids("<|audio|>"),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def validate_runtime_geometry(model: Any, tokenizer: Any, pin: ModelPin) -> str:
    """Validate loaded Llama/tokenizer geometry and return a stable tokenizer digest."""

    config = model.language_model.config
    expected = pin.geometry
    observed = {
        "layers": int(config.num_hidden_layers),
        "attention_heads": int(config.num_attention_heads),
        "kv_heads": int(config.num_key_value_heads),
        "hidden_size": int(config.hidden_size),
    }
    observed["head_dim"] = int(
        getattr(config, "head_dim", observed["hidden_size"] // observed["attention_heads"])
    )
    wanted = {
        "layers": expected.layers,
        "attention_heads": expected.attention_heads,
        "kv_heads": expected.kv_heads,
        "hidden_size": expected.hidden_size,
        "head_dim": expected.head_dim,
    }
    if observed != wanted:
        raise ValueError(f"{pin.pin}: runtime geometry {observed}, expected {wanted}")
    if int(getattr(config, "vocab_size", -1)) < expected.base_vocab_size:
        raise ValueError(f"{pin.pin}: language-model vocabulary is smaller than expected")
    audio_token = int(tokenizer.convert_tokens_to_ids("<|audio|>"))
    if audio_token != expected.audio_token_id:
        raise ValueError(
            f"{pin.pin}: <|audio|> token is {audio_token}, expected {expected.audio_token_id}"
        )
    if int(getattr(model.config, "audio_token_index", -1)) != expected.audio_token_id:
        raise ValueError(f"{pin.pin}: wrapper audio_token_index is not pinned")
    return tokenizer_fingerprint(tokenizer)


def capture_metadata(pair: PairSpec, pin: ModelPin, fingerprint: str) -> dict[str, str]:
    geometry = pin.geometry
    return {
        "format_version": CAPTURE_FORMAT,
        "pair": pair.key,
        "role": pin.role,
        "model_id": pin.model_id,
        "model_revision": pin.revision,
        "backbone_model_id": pin.backbone_model_id,
        "backbone_revision": pin.backbone_revision,
        "tokenizer_model_id": pin.tokenizer_model_id,
        "tokenizer_revision": pin.tokenizer_revision,
        "tokenizer_fingerprint": fingerprint,
        "layers": str(geometry.layers),
        "kv_heads": str(geometry.kv_heads),
        "head_dim": str(geometry.head_dim),
        "key_space": "content_pre_rope",
    }


def validate_capture_metadata(
    metadata: Mapping[str, str], pair: PairSpec, role: str
) -> str | None:
    pin = role_pin(pair, role)
    expected = capture_metadata(pair, pin, metadata.get("tokenizer_fingerprint", ""))
    if metadata.get("format_version") != CAPTURE_FORMAT:
        # Historical v0.5 captures predate v2 but did pin the wrapper in metadata.
        if pair.key == PAIR_V05.key and (
            metadata.get("target_model") == pin.model_id
            and metadata.get("target_revision") == pin.revision
            and metadata.get("key_space") == "content_pre_rope"
        ):
            return None
        raise ValueError(f"{role} capture is not {CAPTURE_FORMAT}")
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(
                f"{role} capture {key}={metadata.get(key)!r}, expected {value!r}"
            )
    return metadata["tokenizer_fingerprint"]


def validate_cache_tensor_geometry(keys: Any, values: Any, pin: ModelPin) -> None:
    expected = pin.geometry
    shape = tuple(int(value) for value in keys.shape)
    if keys.shape != values.shape or len(shape) != 5:
        raise ValueError(f"{pin.role} cache has malformed key/value geometry")
    if (shape[0], shape[2], shape[4]) != (
        expected.layers,
        expected.kv_heads,
        expected.head_dim,
    ):
        raise ValueError(
            f"{pin.role} cache geometry {shape} does not match registered "
            f"layers/heads/head_dim {(expected.layers, expected.kv_heads, expected.head_dim)}"
        )
