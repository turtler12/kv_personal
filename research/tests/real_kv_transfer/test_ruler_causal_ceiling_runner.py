# pyright: reportMissingImports=false, reportUnknownMemberType=false, reportPrivateUsage=false

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from router.research.real_kv_transfer import ruler_causal_ceiling_runner as runner
from router.research.real_kv_transfer.mapper import (
    CacheLayer,
    LinearHeadMap,
    TargetLayerMap,
    TransferMapArtifact,
)
from router.research.real_kv_transfer.ruler_recall import RESULT_SCHEMA, import_ruler_rows

torch = pytest.importorskip("torch")

SOURCE_REVISION = "a" * 40
TARGET_REVISION = "b" * 40
MAPPER_SHA256 = "c" * 64


class _Tokenizer:
    eos_token_id = 4

    @staticmethod
    def encode(text: str, *, add_special_tokens: bool) -> list[int]:
        tokens = [10 + ord(character) % 40 for character in text]
        return ([1] if add_special_tokens else []) + tokens

    @staticmethod
    def decode(token_ids: list[int], *, skip_special_tokens: bool) -> str:
        del skip_special_tokens
        return "The answer is 1234567" if token_ids == [3, 4] else "wrong"


class _FakeModel(torch.nn.Module):
    def __init__(self, layers: int, *, cache_offset: float) -> None:
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))
        self.config = SimpleNamespace(
            num_hidden_layers=layers,
            num_key_value_heads=1,
            head_dim=1,
            rope_theta=1_000_000.0,
            max_position_embeddings=4096,
            sliding_window=None,
        )
        self.generation_config = SimpleNamespace(eos_token_id=4)
        self.cache_offset = cache_offset
        self.calls: list[dict[str, Any]] = []

    def forward(
        self,
        *,
        input_ids: Any,
        use_cache: bool,
        output_hidden_states: bool = False,
        **_kwargs: Any,
    ) -> Any:
        assert use_cache
        length = int(input_ids.shape[1])
        base = torch.arange(length, dtype=torch.float32).view(1, 1, length, 1)
        cache = tuple(
            (
                base.add(self.cache_offset + layer).clone(),
                base.add(self.cache_offset + layer).clone(),
            )
            for layer in range(self.config.num_hidden_layers)
        )
        hidden = (
            tuple(
                torch.full((1, length, 2), float(layer), dtype=torch.float32)
                for layer in range(self.config.num_hidden_layers + 1)
            )
            if output_hidden_states
            else None
        )
        self.calls.append(
            {
                "length": length,
                "output_hidden_states": output_hidden_states,
            }
        )
        return SimpleNamespace(
            logits=torch.zeros((1, length, 8)),
            past_key_values=cache,
            hidden_states=hidden,
        )


def _cases() -> list[dict[str, Any]]:
    return import_ruler_rows(
        [
            {
                "input": "Memorize this number 1234567.\nWhat is the number?",
                "outputs": ["1234567"],
                "answer_prefix": " ",
                "length": 64,
                "token_position_answer": 4,
            }
        ],
        task="niah_single_2",
        context_length=64,
        source="unit",
    )


def _artifact(source_layers: int = 4, target_layers: int = 3) -> TransferMapArtifact:
    layer_maps = []
    for target_layer in range(target_layers):
        source_layer = min(source_layers - 1, target_layer)

        def head_map(kind: str) -> LinearHeadMap:
            return LinearHeadMap(
                weights=torch.ones((1, 1)),
                x_mean=torch.zeros(1),
                y_mean=torch.zeros(1),
                source_layers=(source_layer,),
                target_layer=target_layer,
                target_head=0,
                kind=cast(Any, kind),
            )

        layer_maps.append(
            TargetLayerMap(
                target_layer=target_layer,
                source_layers=(source_layer,),
                key_maps=(head_map("key"),),
                value_maps=(head_map("value"),),
            )
        )
    return TransferMapArtifact(
        source_model_id="source",
        source_revision=SOURCE_REVISION,
        target_model_id="target",
        target_revision=TARGET_REVISION,
        layer_maps=tuple(layer_maps),
        source_kv_heads=1,
        head_dim=1,
    )


def _fake_result_row(**kwargs: Any) -> dict[str, Any]:
    return {
        "schema_version": RESULT_SCHEMA,
        "case_id": kwargs["case_id"],
        "variant": kwargs["variant"],
        "response": "The answer is 1234567",
        "generation_truncated": False,
        "prefix_token_sha256": kwargs["prefix_hash"],
        "probe_token_sha256": kwargs["probe_hash"],
        "needle_normalized_positions": kwargs["positions"],
        "first_token_kl": 0.0,
        "kl32": 0.0,
        "first_token_top1_agreement": 1.0,
        "continuation_token_agreement": 1.0,
        **kwargs["provenance"],
    }


def test_run_cases_composes_exact_hidden_with_mapped_lower_cache_and_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _FakeModel(4, cache_offset=100.0)
    target = _FakeModel(3, cache_offset=0.0)
    suffix_calls: list[dict[str, Any]] = []
    map_calls: list[dict[str, Any]] = []

    def fake_map(source_cache: Any, _mapper: Any, **kwargs: Any) -> tuple[CacheLayer, ...]:
        map_calls.append(
            {
                "layers": len(source_cache),
                "positions": kwargs["positions"].tolist(),
            }
        )
        first = source_cache[0]
        first_key = first.keys if isinstance(first, CacheLayer) else first[0]
        length = int(first_key.shape[2])
        return tuple(
            CacheLayer(
                keys=torch.full((1, 1, length, 1), 200.0 + layer),
                values=torch.full((1, 1, length, 1), 300.0 + layer),
            )
            for layer in range(3)
        )

    def fake_suffix(
        _model: Any,
        *,
        boundary_hidden: Any,
        lower_cache: Any,
        boundary: int,
        **kwargs: Any,
    ) -> Any:
        suffix_calls.append(
            {
                "boundary": boundary,
                "hidden": torch.unique(boundary_hidden).tolist(),
                "lower_layers": len(lower_cache),
                "cache_position": kwargs["cache_position"].tolist(),
                "position_ids": kwargs["position_ids"].tolist(),
            }
        )
        length = int(boundary_hidden.shape[1])
        complete = list(lower_cache)
        complete.extend(
            (
                torch.full((1, 1, length, 1), 400.0 + layer),
                torch.full((1, 1, length, 1), 500.0 + layer),
            )
            for layer in range(boundary, 3)
        )
        return SimpleNamespace(cache=tuple(complete))

    def fake_state(_model: Any, ids: Any, cache: Any | None = None) -> tuple[Any, Any]:
        if cache is None:
            length = int(ids.shape[1])
            cache = tuple(
                (torch.zeros((1, 1, length, 1)), torch.zeros((1, 1, length, 1)))
                for _ in range(3)
            )
        return torch.zeros((1, 8)), tuple(cache)

    monkeypatch.setattr(runner, "map_source_cache_to_target_cache", fake_map)
    monkeypatch.setattr(runner, "execute_target_suffix_layers", fake_suffix)
    monkeypatch.setattr(
        runner,
        "_consume_probe",
        lambda model, ids, cache: fake_state(model, ids, cache),
    )
    monkeypatch.setattr(runner, "_prefill", lambda model, ids: fake_state(model, ids))
    monkeypatch.setattr(runner, "_greedy_generate", lambda *_args, **_kwargs: [3, 4])
    monkeypatch.setattr(runner, "_result_row", _fake_result_row)
    monkeypatch.setattr(
        runner,
        "_source_cache_rope_for_device",
        lambda **_kwargs: object(),
    )

    kwargs = {
        "cases": _cases(),
        "results_path": tmp_path / "results.jsonl",
        "source_model": source,
        "target_model": target,
        "source_tokenizer": _Tokenizer(),
        "target_tokenizer": _Tokenizer(),
        "mapper": _artifact(),
        "source_rope": object(),
        "target_rope": object(),
        "boundaries": (1, 2),
        "source_model_id": "source",
        "source_revision": SOURCE_REVISION,
        "target_model_id": "target",
        "target_revision": TARGET_REVISION,
        "mapper_path": "/immutable/mapper.safetensors",
        "mapper_sha256": MAPPER_SHA256,
        "max_new_tokens": 2,
        "include_native32": True,
    }
    rows = runner.run_cases(**kwargs)

    assert [row["variant"] for row in rows] == [
        "native8",
        "ridge",
        "no_context",
        "shuffled_cache",
        "native32",
        "operational_causal_ceiling_b01",
        "operational_causal_ceiling_b02",
    ]
    expected_positions = list(
        range(
            len(
                _Tokenizer.encode(
                    _cases()[0]["prefix"], add_special_tokens=True
                )
            )
        )
    )
    assert map_calls == [{"layers": 4, "positions": expected_positions}]
    assert suffix_calls == [
        {
            "boundary": 1,
            "hidden": [1.0],
            "lower_layers": 1,
            "cache_position": expected_positions,
            "position_ids": [expected_positions],
        },
        {
            "boundary": 2,
            "hidden": [2.0],
            "lower_layers": 2,
            "cache_position": expected_positions,
            "position_ids": [expected_positions],
        },
    ]
    ceilings = [row for row in rows if row["boundary"] is not None]
    assert all(row["exact_native_boundary_hidden"] for row in ceilings)
    assert all(row["deployable_candidate"] is False for row in rows)
    assert len(runner.read_jsonl(tmp_path / "results.jsonl")) == 7
    assert target.calls[0]["output_hidden_states"] is True
    assert source.calls[0]["output_hidden_states"] is False

    call_counts = (len(source.calls), len(target.calls), len(suffix_calls), len(map_calls))
    resumed = runner.run_cases(**kwargs)
    assert resumed == rows
    assert (len(source.calls), len(target.calls), len(suffix_calls), len(map_calls)) == call_counts

    with pytest.raises(ValueError, match="cannot resume.*max_new_tokens"):
        runner.run_cases(**{**kwargs, "max_new_tokens": 3})


def test_score_results_uses_canonical_atom_scoring_and_prefers_largest_tied_boundary() -> None:
    cases = _cases()
    variants = runner._variants((1, 2), include_native32=False)
    rows = []
    for variant in variants:
        rows.append(
            {
                "schema_version": RESULT_SCHEMA,
                "case_id": cases[0]["id"],
                "variant": variant,
                "boundary": (
                    1
                    if variant == runner.ceiling_variant(1)
                    else 2 if variant == runner.ceiling_variant(2) else None
                ),
                "response": "The answer is 1234567",
            }
        )

    report = runner.score_results(
        cases, rows, boundaries=(1, 2), include_native32=False
    )

    assert report["selected_boundary"] == 2
    assert report["deployable_candidate"] is False
    assert report["per_example"][0]["exact_set_match"] is True
    assert report["per_example"][0]["official_ruler_containment_score"] == 100.0


def test_boundary_and_pin_validation(tmp_path: Path) -> None:
    assert runner.parse_boundaries("0, 12,35") == (0, 12, 35)
    with pytest.raises(ValueError, match="duplicates"):
        runner.parse_boundaries("1,1")
    with pytest.raises(ValueError, match=r"\[0, 2\]"):
        runner._validate_boundaries((3,), 3)
    with pytest.raises(ValueError, match="immutable"):
        runner._validate_pin("source", "Qwen/Qwen3-32B", "main")

    mapper = tmp_path / "mapper.safetensors"
    mapper.write_bytes(b"pinned mapper")
    digest = hashlib.sha256(mapper.read_bytes()).hexdigest()
    assert runner._validate_mapper_pin(mapper, digest) == digest
    with pytest.raises(ValueError, match="mismatch"):
        runner._validate_mapper_pin(mapper, "0" * 64)


def test_run_from_checkpoints_wires_split_devices_and_exact_pins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mapper_path = tmp_path / "mapper.safetensors"
    mapper_path.write_bytes(b"mapper")
    mapper_digest = hashlib.sha256(b"mapper").hexdigest()
    cases_path = tmp_path / "cases.jsonl"
    cases_path.write_text(
        "".join(json.dumps(case) + "\n" for case in _cases()), encoding="utf-8"
    )
    source = _FakeModel(64, cache_offset=100.0)
    target = _FakeModel(36, cache_offset=0.0)
    tokenizer = _Tokenizer()
    config = SimpleNamespace(
        source=SimpleNamespace(model_id="Qwen/Qwen3-32B", revision=SOURCE_REVISION),
        target=SimpleNamespace(model_id="Qwen/Qwen3-8B", revision=TARGET_REVISION),
        runtime=SimpleNamespace(
            device="cuda",
            dtype="bfloat16",
            attention_implementation="sdpa",
            local_files_only=True,
            seed=7,
        ),
    )
    load_calls: list[dict[str, Any]] = []

    def fake_load(pin: Any, **kwargs: Any) -> Any:
        load_calls.append({"pin": pin, "device_map": kwargs["device_map"]})
        model = source if pin.model_id.endswith("32B") else target
        return SimpleNamespace(model=model, tokenizer=tokenizer)

    captured: dict[str, Any] = {}

    def fake_run_cases(**kwargs: Any) -> list[dict[str, Any]]:
        captured.update(kwargs)
        return []

    from router.research.real_kv_transfer import config as config_module

    monkeypatch.setattr(config_module, "load_config", lambda _path: config)
    monkeypatch.setattr(runner, "load_pinned_checkpoint", fake_load)
    monkeypatch.setattr(runner, "load_mapper_artifact", lambda *_args, **_kwargs: _artifact(64, 36))
    monkeypatch.setattr(runner, "QwenRotaryAdapter", lambda model: ("rope", model))
    monkeypatch.setattr(runner, "run_cases", fake_run_cases)

    rows = runner.run_from_checkpoints(
        config_path=Path("config.yaml"),
        mapper_path=mapper_path,
        mapper_sha256=mapper_digest,
        cases_path=cases_path,
        results_path=tmp_path / "results.jsonl",
        boundaries=(12, 24, 35),
        max_new_tokens=17,
        source_device="cuda:0",
        target_device="cuda:1",
        include_native32=True,
    )

    assert rows == []
    assert [call["device_map"] for call in load_calls] == [{"": "cuda:0"}, {"": "cuda:1"}]
    assert load_calls[0]["pin"].revision == SOURCE_REVISION
    assert load_calls[1]["pin"].revision == TARGET_REVISION
    assert captured["boundaries"] == (12, 24, 35)
    assert captured["max_new_tokens"] == 17
    assert captured["include_native32"] is True
    assert captured["mapper_sha256"] == mapper_digest

    with pytest.raises(ValueError, match="mapper SHA-256 mismatch"):
        runner.run_from_checkpoints(
            config_path=Path("config.yaml"),
            mapper_path=mapper_path,
            mapper_sha256="0" * 64,
            cases_path=cases_path,
            results_path=tmp_path / "bad.jsonl",
            boundaries=(12,),
        )
