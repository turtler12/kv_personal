from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from router.research.real_kv_transfer import longbench_v2_runner as runner_module
from router.research.real_kv_transfer import ruler_recall_runner as ruler_runner
from router.research.real_kv_transfer.longbench_v2 import VARIANTS
from router.research.real_kv_transfer.mapper import (
    LinearHeadMap,
    TargetLayerMap,
    TransferMapArtifact,
)


torch = pytest.importorskip("torch")


class _Tokenizer:
    @staticmethod
    def encode(text: str, *, add_special_tokens: bool) -> list[int]:
        tokens = [2 + ord(character) % 16 for character in text]
        return ([1] if add_special_tokens else []) + tokens


class _Model(torch.nn.Module):
    def __init__(self, *, layers: int, cache_offset: float = 0.0) -> None:
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))
        self.cache_offset = cache_offset
        self.config = SimpleNamespace(
            num_hidden_layers=layers,
            num_key_value_heads=1,
            head_dim=1,
            rope_theta=1_000_000.0,
            max_position_embeddings=1024,
            sliding_window=None,
        )
        self.cache_depths: list[int] = []

    def forward(
        self,
        *,
        input_ids: Any,
        past_key_values: Any | None = None,
        **_kwargs: Any,
    ) -> Any:
        prefix_length = (
            int(past_key_values[0][0].shape[2])
            if past_key_values is not None
            else 0
        )
        if past_key_values is not None:
            self.cache_depths.append(len(past_key_values))
        length = prefix_length + int(input_ids.shape[1])
        base = (
            torch.arange(length, device=input_ids.device, dtype=torch.float32)
            .view(1, 1, -1, 1)
            .add(self.cache_offset)
        )
        cache = tuple(
            (base.add(float(layer)).clone(), base.add(float(layer)).clone())
            for layer in range(self.config.num_hidden_layers)
        )
        logits = torch.zeros((1, input_ids.shape[1], 32), device=input_ids.device)
        logits[..., _Tokenizer.encode("A", add_special_tokens=False)[0]] = 5.0
        return SimpleNamespace(logits=logits, past_key_values=cache)


class _IdentityRope:
    @staticmethod
    def strip_keys(keys: Any, *_args: Any, **_kwargs: Any) -> Any:
        return keys

    @staticmethod
    def apply_keys(keys: Any, *_args: Any, **_kwargs: Any) -> Any:
        return keys


def _artifact() -> TransferMapArtifact:
    layer_maps = []
    for target_layer in range(36):
        selected = (round(target_layer * 63 / 35),)

        def head_map(kind: str) -> LinearHeadMap:
            return LinearHeadMap(
                weights=torch.zeros((1, 1)),
                x_mean=torch.zeros(1),
                y_mean=torch.zeros(1),
                source_layers=selected,
                target_layer=target_layer,
                target_head=0,
                kind=cast(Any, kind),
            )

        layer_maps.append(
            TargetLayerMap(
                target_layer=target_layer,
                source_layers=selected,
                key_maps=(head_map("key"),),
                value_maps=(head_map("value"),),
            )
        )
    return TransferMapArtifact(
        source_model_id="source",
        source_revision="a" * 40,
        target_model_id="target",
        target_revision="b" * 40,
        layer_maps=tuple(layer_maps),
        source_kv_heads=1,
        head_dim=1,
    )


def _kwargs(tmp_path: Path) -> dict[str, Any]:
    tokenizer = _Tokenizer()
    return {
        "cases": [{"id": "case", "prefix": "remember", "probe": " answer"}],
        "results_path": tmp_path / "results.jsonl",
        "source_model": _Model(layers=64, cache_offset=100.0),
        "target_model": _Model(layers=36),
        "source_tokenizer": tokenizer,
        "target_tokenizer": tokenizer,
        "mapper": _artifact(),
        "source_rope": _IdentityRope(),
        "target_rope": _IdentityRope(),
        "source_model_id": "source",
        "source_revision": "a" * 40,
        "target_model_id": "target",
        "target_revision": "b" * 40,
        "mapper_path": "/mapper.safetensors",
        "mapper_sha256": "c" * 64,
        "residual": SimpleNamespace(layers=36, heads=1, head_dim=1, input_dim=2),
        "residual_checkpoint_path": "/checkpoint.pt",
        "residual_checkpoint_sha256": "d" * 64,
        "residual_checkpoint_step": 12,
        "residual_scale": 0.5,
        "residual_base_mode": "ridge",
        "residual_feature_mode": "mapper_source_base",
    }


def test_longbench_run_cases_supports_mapper_backed_64_to_36_source_features(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner_module, "validate_cases", lambda _cases: None)
    monkeypatch.setattr(ruler_runner, "create_dynamic_cache", lambda cache: cache)
    observed: dict[str, Any] = {}

    def apply_residual(base: Any, residual: Any, **kwargs: Any) -> Any:
        observed["residual"] = residual
        observed["source_layers"] = len(kwargs["source_cache"])
        observed["feature_mode"] = kwargs["feature_mode"]
        observed["artifact"] = kwargs["artifact"]
        return base

    monkeypatch.setattr(runner_module, "_apply_residual_to_base", apply_residual)
    kwargs = _kwargs(tmp_path)

    results = runner_module.run_cases(**kwargs)

    assert {row["variant"] for row in results} == set(VARIANTS)
    assert observed == {
        "residual": kwargs["residual"],
        "source_layers": 64,
        "feature_mode": "mapper_source_base",
        "artifact": kwargs["mapper"],
    }
    assert set(kwargs["target_model"].cache_depths) == {36}


def test_longbench_run_cases_rejects_different_frozen_token_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class DifferentTokenizer(_Tokenizer):
        @staticmethod
        def encode(text: str, *, add_special_tokens: bool) -> list[int]:
            return [
                token + 1
                for token in _Tokenizer.encode(
                    text, add_special_tokens=add_special_tokens
                )
            ]

    monkeypatch.setattr(runner_module, "validate_cases", lambda _cases: None)
    kwargs = _kwargs(tmp_path)
    kwargs["target_tokenizer"] = DifferentTokenizer()

    with pytest.raises(ValueError, match="raw token IDs differ"):
        runner_module.run_cases(**kwargs)
