"""Pinned model/checkpoint contracts for the tested prefill implementations."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ModelProfile:
    name: str
    served_model: str
    source_model: str
    source_revision: str
    target_model: str
    target_revision: str
    mapper_sha256: str
    target_type: str
    layers: int
    kv_heads: int
    query_heads: int
    head_dim: int
    vocab_size: int
    rope_theta: int
    max_position_embeddings: int
    max_model_len: int
    max_context_tokens: int
    prompt_profile: str

    @property
    def identity(self) -> dict[str, Any]:
        return {
            "source_model": self.source_model,
            "source_revision": self.source_revision,
            "target_model": self.target_model,
            "target_revision": self.target_revision,
            "mapper_sha256": self.mapper_sha256,
            "prompt_profile": self.prompt_profile,
            "dtype": "bfloat16",
            "layers": self.layers,
            "kv_heads": self.kv_heads,
            "head_dim": self.head_dim,
        }


DEFAULT_PROFILE = "qwen3-8b-to-32b"
LLAMA_MODEL = "NousResearch/Meta-Llama-3.1-8B-Instruct"
LLAMA_REVISION = "d10aef7999a2b5ba950ab3974312feeedbfe0b77"

PROFILES = {
    DEFAULT_PROFILE: ModelProfile(
        name=DEFAULT_PROFILE,
        served_model="qwen3-32b",
        source_model="Qwen/Qwen3-8B",
        source_revision="b968826d9c46dd6066d109eabc6255188de91218",
        target_model="Qwen/Qwen3-32B",
        target_revision="9216db5781bf21249d130ec9da846c4624c16137",
        mapper_sha256="f57dc3d14946fa30189ff340c080fd22fc450d874479af4e6e04417a56f57e8c",
        target_type="qwen3",
        layers=64,
        query_heads=64,
        kv_heads=8,
        head_dim=128,
        vocab_size=151936,
        rope_theta=1000000,
        max_position_embeddings=40960,
        max_model_len=16384,
        max_context_tokens=16384,
        prompt_profile="v4_context_query",
    ),
    "llama8b-to-qwen14b": ModelProfile(
        name="llama8b-to-qwen14b",
        served_model="qwen3-14b",
        source_model=LLAMA_MODEL,
        source_revision=LLAMA_REVISION,
        target_model="Qwen/Qwen3-14B",
        target_revision="40c069824f4251a91eefaf281ebe4c544efd3e18",
        mapper_sha256="e1d56d4d36e15c9e5b1d7c11dbda4606bc6610747048e00274b04cfad132e0c5",
        target_type="qwen3",
        layers=40,
        query_heads=40,
        kv_heads=8,
        head_dim=128,
        vocab_size=151936,
        rope_theta=1000000,
        max_position_embeddings=40960,
        max_model_len=9216,
        max_context_tokens=8192,
        prompt_profile="cross_family_box_records_stable_history_v1",
    ),
    "llama8b-to-qwen72b": ModelProfile(
        name="llama8b-to-qwen72b",
        served_model="qwen2.5-72b",
        source_model=LLAMA_MODEL,
        source_revision=LLAMA_REVISION,
        target_model="Qwen/Qwen2.5-72B-Instruct",
        target_revision="1793d8dc84ca3da170f80213bdb82b082f9a65c0",
        mapper_sha256="6862f4c1a5b83dfe325a73ba066155d4b8ba02c0af4d4667dcfe47124f03cad2",
        target_type="qwen2",
        layers=80,
        query_heads=64,
        kv_heads=8,
        head_dim=128,
        vocab_size=152064,
        rope_theta=1000000,
        max_position_embeddings=32768,
        max_model_len=9216,
        max_context_tokens=8192,
        prompt_profile="cross_family_box_records_stable_history_v1",
    ),
}


def get_profile(name: str = DEFAULT_PROFILE) -> ModelProfile:
    try:
        return PROFILES[name]
    except (KeyError, TypeError) as error:
        raise ValueError(f"unsupported prefill profile: {name!r}") from error


def profile_for_identity(identity: dict[str, Any]) -> ModelProfile:
    for profile in PROFILES.values():
        if identity == profile.identity:
            return profile
    raise ValueError("unsupported model/checkpoint identity")


def validate_snapshot_path(path: str | Path, model: str, revision: str) -> Path:
    """Allow explicit local mounts only with the pinned HF snapshot hierarchy."""
    snapshot = Path(path).expanduser().absolute()
    if (
        snapshot.name != revision
        or snapshot.parent.name != "snapshots"
        or snapshot.parent.parent.name != "models--" + model.replace("/", "--")
        or not (snapshot / "config.json").is_file()
    ):
        raise ValueError("model path must identify the pinned Hugging Face snapshot")
    return snapshot
