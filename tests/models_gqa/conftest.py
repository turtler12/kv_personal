"""Shared fixtures for the GqaAdapter tests: tmp KVT roots, tiny fixture checkpoints, specs for local checkpoints."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
import torch

from kvt.config.schema import ModelSpec
from kvt.models.base import Placement
from tests.fakes.fake_adapter import QWEN3_SAMPLING
from tests.fixtures.tiny_models import TinyModel, build

GOLDEN = Path(__file__).resolve().parents[1] / "golden" / "A-gqa"
CPU = Placement(devices=("cpu",))
MISTRAL_REMAP = {"model.language_model.": "model.", "lm_head.": "lm_head."}
VLM_SKIP = ("vision_tower", "multi_modal_projector")


@pytest.fixture(scope="session", autouse=True)
def kvt_roots(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """KVT_HOT / KVT_DURABLE on tmp dirs (the adapter resolves weight caches through kvt.paths)."""
    base = tmp_path_factory.mktemp("kvt_roots_gqa")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("KVT_HOT", str(base / "hot"))
        mp.setenv("KVT_DURABLE", str(base / "durable"))
        yield base


@pytest.fixture(scope="session")
def tiny_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("tiny_gqa")


@pytest.fixture(scope="session")
def tiny(tiny_root: Path):  # noqa: ANN201 - a builder
    cache: dict[str, TinyModel] = {}

    def get(name: str) -> TinyModel:
        if name not in cache:
            cache[name] = build(name, tiny_root)
        return cache[name]

    return get


def local_spec(path: Path, *, name: str, geometry: dict[str, int], chat: str = "qwen3", rope: str = "half",
               thinking: str = "toggle", seq_prefix: tuple[str, ...] = (), weights: str = "bf16",
               remap: dict[str, str] | None = None, skip: tuple[str, ...] = ()) -> ModelSpec:
    """A ModelSpec for a LOCAL checkpoint directory (revision unchecked)."""
    rev = "0" * 40
    return ModelSpec(name=name, hf_id=str(path), revision=rev, adapter="gqa", adapter_options={},
                     tokenizer_id=str(path), tokenizer_revision=rev, chat=chat, chat_options={}, thinking=thinking,
                     seq_prefix=seq_prefix, weights=weights, fp8_bwd_dtype=None, rope={"k": rope, "v": "none"},
                     geometry=geometry, context_max=256, hf_cache="disk", sampling=QWEN3_SAMPLING, weight_gb=0.01,
                     prefill_chunk=None, skip_modules=skip, weight_key_remap=remap or {})


def ministral3_spec(path: Path, *, weights: str = "bf16") -> ModelSpec:
    return local_spec(path, name="golden-ministral3", geometry={"layers": 3, "kv_heads": 2, "head_dim": 16},
                      chat="mistral3", thinking="never", seq_prefix=("<s>",), weights=weights, remap=MISTRAL_REMAP,
                      skip=VLM_SKIP)


def rel(got: torch.Tensor, ref: torch.Tensor) -> float:
    got, ref = got.detach().float().cpu(), ref.detach().float().cpu()
    return float((got - ref).abs().max() / ref.abs().max().clamp_min(1e-12))
