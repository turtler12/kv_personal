# pyright: reportMissingImports=false, reportUnknownMemberType=false, reportPrivateUsage=false

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from router.research.real_kv_transfer import config as config_module
from router.research.real_kv_transfer import ruler_recall_runner as runner_module
from router.research.real_kv_transfer.mapper import (
    CacheLayer,
    LinearHeadMap,
    TargetLayerMap,
    TransferMapArtifact,
)
from router.research.real_kv_transfer.modeling import QwenRotaryAdapter
from router.research.real_kv_transfer.ruler_recall import (
    REQUIRED_VARIANTS,
    evaluate,
    import_ruler_rows,
    read_jsonl,
    validate_results,
)
from router.research.real_kv_transfer.ruler_recall_runner import (
    canonical_token_ids,
    needle_normalized_positions,
    run_cases,
)

torch = pytest.importorskip("torch")


class _Tokenizer:
    eos_token_id = 4

    @staticmethod
    def encode(text: str, *, add_special_tokens: bool) -> list[int]:
        encoded = [10 + ord(character) % 50 for character in text]
        return ([1] if add_special_tokens else []) + encoded

    @staticmethod
    def decode(token_ids: list[int], *, skip_special_tokens: bool) -> str:
        del skip_special_tokens
        return (
            "The answer is 1234567"
            if token_ids == [3, 4]
            else ":".join(str(t) for t in token_ids)
        )

    @staticmethod
    def convert_tokens_to_ids(token: str) -> int:
        return {"<think>": 98, "</think>": 99}.get(token, -1)

    @staticmethod
    def convert_ids_to_tokens(token_id: int) -> str:
        return {98: "<think>", 99: "</think>"}.get(token_id, "<unk>")


class _FakeModel(torch.nn.Module):
    def __init__(
        self,
        *,
        cache_offset: float = 0.0,
        layers: int = 1,
        kv_heads: int = 1,
        head_dim: int = 1,
    ) -> None:
        super().__init__()
        self.cache_offset = cache_offset
        self.anchor = torch.nn.Parameter(torch.zeros(()))
        self.config = SimpleNamespace(
            num_hidden_layers=layers,
            num_key_value_heads=kv_heads,
            head_dim=head_dim,
            rope_theta=1_000_000.0,
            max_position_embeddings=1024,
            sliding_window=None,
        )
        self.generation_config = SimpleNamespace(eos_token_id=4)
        self.calls: list[dict[str, Any]] = []

    def forward(
        self,
        *,
        input_ids: Any,
        past_key_values: Any | None = None,
        cache_position: Any | None = None,
        position_ids: Any | None = None,
        **_kwargs: Any,
    ) -> Any:
        del position_ids
        prefix_length = 0
        if past_key_values is not None:
            prefix_length = int(past_key_values[0][0].shape[2])
        total_length = prefix_length + int(input_ids.shape[1])
        base = (
            torch.arange(total_length, device=input_ids.device, dtype=torch.float32)
            .view(1, 1, -1, 1)
            .add(self.cache_offset)
            .expand(1, self.config.num_key_value_heads, -1, self.config.head_dim)
        )
        cache = tuple(
            (base.add(float(layer)).clone(), base.add(float(layer)).clone())
            for layer in range(self.config.num_hidden_layers)
        )
        logits = torch.zeros((1, input_ids.shape[1], 8), device=input_ids.device)
        next_token = 4 if int(input_ids[0, -1]) == 3 else 3
        logits[..., next_token] = 10.0
        # Make shuffled cache measurably different without changing the greedy winner.
        if (
            past_key_values is not None
            and int(past_key_values[0][0][0, 0, 0, 0].item()) != 0
        ):
            logits[..., 5] = 1.0
        self.calls.append(
            {
                "input_length": int(input_ids.shape[1]),
                "prefix_length": prefix_length,
                "cache_layers": len(past_key_values)
                if past_key_values is not None
                else None,
                "cache_position": cache_position.detach().cpu().tolist()
                if cache_position is not None
                else None,
            }
        )
        return SimpleNamespace(logits=logits, past_key_values=cache)


def _cases() -> list[dict[str, Any]]:
    row = {
        "input": "Memorize this number 1234567.\nWhat is the number?",
        "outputs": ["1234567"],
        "answer_prefix": " ",
        "length": 64,
        "token_position_answer": 4,
    }
    return import_ruler_rows(
        [row], task="niah_single_2", context_length=64, source="unit"
    )


def _kwargs(tmp_path: Path) -> dict[str, Any]:
    tokenizer = _Tokenizer()
    return {
        "cases": _cases(),
        "results_path": tmp_path / "results.jsonl",
        "source_model": _FakeModel(cache_offset=100.0),
        "target_model": _FakeModel(),
        "source_tokenizer": tokenizer,
        "target_tokenizer": tokenizer,
        "mapper": cast(TransferMapArtifact, object()),
        "source_rope": object(),
        "target_rope": object(),
        "source_model_id": "source",
        "source_revision": "a" * 40,
        "target_model_id": "target",
        "target_revision": "b" * 40,
        "mapper_path": "/mapper.safetensors",
        "mapper_sha256": "c" * 64,
        "max_new_tokens": 3,
        "torch_version": str(torch.__version__),
        "transformers_version": "test",
    }


class _IdentityRope:
    @staticmethod
    def strip_keys(keys: Any, *_args: Any, **_kwargs: Any) -> Any:
        return keys

    @staticmethod
    def apply_keys(keys: Any, *_args: Any, **_kwargs: Any) -> Any:
        return keys


def _cross_depth_artifact(
    *, source_layers: int = 64, target_layers: int = 36, heads: int = 1, head_dim: int = 1
) -> TransferMapArtifact:
    layer_maps = []
    for target_layer in range(target_layers):
        source_layer = round(target_layer * (source_layers - 1) / (target_layers - 1))
        selected = (source_layer,)

        def head_map(kind: str, head: int) -> LinearHeadMap:
            return LinearHeadMap(
                weights=torch.zeros((heads * head_dim, head_dim)),
                x_mean=torch.zeros(heads * head_dim),
                y_mean=torch.zeros(head_dim),
                source_layers=selected,
                target_layer=target_layer,
                target_head=head,
                kind=cast(Any, kind),
            )

        layer_maps.append(
            TargetLayerMap(
                target_layer=target_layer,
                source_layers=selected,
                key_maps=tuple(head_map("key", head) for head in range(heads)),
                value_maps=tuple(head_map("value", head) for head in range(heads)),
            )
        )
    return TransferMapArtifact(
        source_model_id="source",
        source_revision="a" * 40,
        target_model_id="target",
        target_revision="b" * 40,
        layer_maps=tuple(layer_maps),
        source_kv_heads=heads,
        head_dim=head_dim,
    )


def test_canonical_boundary_and_needle_positions() -> None:
    tokenizer = _Tokenizer()
    case = _cases()[0]
    prefix, probe = canonical_token_ids(tokenizer, case)

    assert prefix[0] == 1
    assert probe[0] != 1
    assert 0.0 < needle_normalized_positions(tokenizer, case)[0] < 1.0

    class _BoundaryMergingTokenizer(_Tokenizer):
        @staticmethod
        def encode(text: str, *, add_special_tokens: bool) -> list[int]:
            encoded = _Tokenizer.encode(text, add_special_tokens=add_special_tokens)
            return encoded + (
                [63] if "\nWhat" in text and text.startswith("Memorize") else []
            )

    with pytest.raises(ValueError, match="do not reconstruct"):
        canonical_token_ids(_BoundaryMergingTokenizer(), case)

    class _OffsetAwareBoundaryTokenizer(_BoundaryMergingTokenizer):
        @staticmethod
        def __call__(
            text: str, *, add_special_tokens: bool, return_offsets_mapping: bool
        ) -> dict[str, Any]:
            assert add_special_tokens is True
            assert return_offsets_mapping is True
            boundary = len(str(case["prefix"]))
            return {
                "input_ids": [1, 2, 3],
                "offset_mapping": [(0, 0), (0, boundary - 1), (boundary - 1, len(text))],
            }

    merged_prefix, merged_probe = canonical_token_ids(
        _OffsetAwareBoundaryTokenizer(), case
    )
    assert merged_prefix == [1, 2]
    assert merged_probe == [3]


def test_run_cases_five_required_variants_metrics_resume_and_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner_module, "create_dynamic_cache", lambda cache: cache)

    mapper_calls = 0

    def identity_map(cache: Any, *_args: Any, **_kwargs: Any) -> tuple[CacheLayer, ...]:
        nonlocal mapper_calls
        mapper_calls += 1
        return tuple(
            layer
            if isinstance(layer, CacheLayer)
            else CacheLayer(keys=layer[0], values=layer[1])
            for layer in cache
        )

    monkeypatch.setattr(runner_module, "map_source_cache_to_target_cache", identity_map)
    transfer_calls: list[Any] = []
    original_cache_to_device = runner_module._cache_to_device

    def observed_cache_to_device(cache: Any, device: Any) -> Any:
        transfer_calls.append(device)
        return original_cache_to_device(cache, device)

    monkeypatch.setattr(runner_module, "_cache_to_device", observed_cache_to_device)
    shuffled_cache_first_values: list[float] = []
    original_shuffle = runner_module._shuffle_cache

    def observed_shuffle(cache: Any, **kwargs: Any) -> Any:
        shuffled_cache_first_values.append(float(cache[0][0][0, 0, 0, 0].item()))
        return original_shuffle(cache, **kwargs)

    monkeypatch.setattr(runner_module, "_shuffle_cache", observed_shuffle)
    kwargs = _kwargs(tmp_path)

    results = run_cases(**kwargs)

    assert len(results) == 5
    assert {row["variant"] for row in results} == set(REQUIRED_VARIANTS)
    assert all(row["continuation_token_ids"] == [3, 4] for row in results)
    assert all(row["generation_truncated"] is False for row in results)
    assert all(row["first_token_kl"] >= 0 for row in results)
    assert all(row["kl32"] is not None for row in results)
    assert all(row["first_token_top1_agreement"] == 1.0 for row in results)
    assert all(row["continuation_token_agreement"] == 1.0 for row in results)
    validate_results(results, kwargs["cases"])
    report = evaluate(kwargs["cases"], results)
    assert len(report["per_example"]) == 5
    assert mapper_calls == 1
    assert transfer_calls == [torch.device("cpu")]
    assert shuffled_cache_first_values == [0.0]
    positioned_calls = [
        call
        for call in kwargs["target_model"].calls
        if call["cache_position"] is not None
    ]
    assert positioned_calls
    assert all(
        call["cache_position"][0] == call["prefix_length"] for call in positioned_calls
    )

    source_calls = len(kwargs["source_model"].calls)
    target_calls = len(kwargs["target_model"].calls)
    resumed = run_cases(**kwargs)
    assert resumed == results
    assert len(kwargs["source_model"].calls) == source_calls
    assert len(kwargs["target_model"].calls) == target_calls

    changed = dict(kwargs)
    changed["mapper_sha256"] = "d" * 64
    with pytest.raises(ValueError, match="mapper_sha256"):
        run_cases(**changed)


def test_shuffled_cache_breaks_key_value_binding_not_joint_order() -> None:
    key = torch.arange(16, dtype=torch.float32).reshape(1, 1, 16, 1)
    value = (100 + torch.arange(16, dtype=torch.float32)).reshape(1, 1, 16, 1)

    first = runner_module._shuffle_cache(((key, value),), seed=20260819, device=torch.device("cpu"))
    second = runner_module._shuffle_cache(((key, value),), seed=20260819, device=torch.device("cpu"))

    shuffled_key, shuffled_value = first[0]
    assert torch.equal(shuffled_key, key)
    assert not torch.equal(shuffled_value, value)
    assert torch.equal(torch.sort(shuffled_value.flatten()).values, torch.sort(value.flatten()).values)
    assert torch.equal(second[0][1], shuffled_value)


def test_run_cases_adds_optimized_mapped_with_checkpoint_modes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner_module, "create_dynamic_cache", lambda cache: cache)
    calls: dict[str, Any] = {}

    def fake_map(cache: Any, *_args: Any, **_kwargs: Any) -> tuple[CacheLayer, ...]:
        return tuple(
            layer if isinstance(layer, CacheLayer) else CacheLayer(keys=layer[0], values=layer[1])
            for layer in cache
        )

    def fake_base_cache(source_cache: Any, _mapper: Any, **kwargs: Any) -> tuple[CacheLayer, ...]:
        calls["base_mode"] = kwargs["base_mode"]
        return fake_map(source_cache)

    def fake_apply(cache: Any, residual: Any, **kwargs: Any) -> Any:
        calls["residual"] = residual
        calls["feature_mode"] = kwargs["feature_mode"]
        calls["source_cache"] = kwargs["source_cache"]
        calls["target_cache"] = kwargs["target_cache"]
        return cache

    monkeypatch.setattr(runner_module, "map_source_cache_to_target_cache", fake_map)
    monkeypatch.setattr(runner_module, "_base_cache", fake_base_cache)
    monkeypatch.setattr(runner_module, "_apply_residual_to_base", fake_apply)
    residual = object()
    kwargs = _kwargs(tmp_path) | {
        "residual": residual,
        "residual_checkpoint_path": "/checkpoint.pt",
        "residual_checkpoint_sha256": "d" * 64,
        "residual_checkpoint_step": 12,
        "residual_scale": 0.5,
        "residual_base_mode": "direct",
        "residual_feature_mode": "source_base",
    }

    results = run_cases(**kwargs)

    assert {row["variant"] for row in results} == set(REQUIRED_VARIANTS) | {"optimized_mapped"}
    optimized = next(row for row in results if row["variant"] == "optimized_mapped")
    assert optimized["residual_checkpoint_step"] == 12
    assert optimized["residual_checkpoint_sha256"] == "d" * 64
    assert optimized["residual_scale"] == 0.5
    assert optimized["residual_base_mode"] == "direct"
    assert optimized["residual_feature_mode"] == "source_base"
    assert calls["base_mode"] == "direct"
    assert calls["feature_mode"] == "source_base"
    assert calls["residual"] is residual

    changed = dict(kwargs)
    changed["residual_feature_mode"] = "base"
    with pytest.raises(ValueError, match="residual_feature_mode"):
        run_cases(**changed)


def test_run_cases_supports_valid_mapper_backed_64_to_36_source_features(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner_module, "create_dynamic_cache", lambda cache: cache)
    observed: dict[str, Any] = {}

    def apply_residual(base: Any, residual: Any, **kwargs: Any) -> Any:
        observed["residual"] = residual
        observed["source_layers"] = len(kwargs["source_cache"])
        observed["feature_mode"] = kwargs["feature_mode"]
        observed["artifact"] = kwargs["artifact"]
        return base

    monkeypatch.setattr(runner_module, "_apply_residual_to_base", apply_residual)
    residual = SimpleNamespace(layers=36, heads=1, head_dim=1, input_dim=2)
    tokenizer = _Tokenizer()
    kwargs = _kwargs(tmp_path) | {
        "source_model": _FakeModel(cache_offset=100.0, layers=64),
        "target_model": _FakeModel(layers=36),
        "source_tokenizer": tokenizer,
        "target_tokenizer": tokenizer,
        "mapper": _cross_depth_artifact(),
        "source_rope": _IdentityRope(),
        "target_rope": _IdentityRope(),
        "residual": residual,
        "residual_checkpoint_path": "/checkpoint.pt",
        "residual_checkpoint_sha256": "d" * 64,
        "residual_checkpoint_step": 12,
        "residual_scale": 0.5,
        "residual_base_mode": "ridge",
        "residual_feature_mode": "mapper_source_base",
    }

    results = run_cases(**kwargs)

    assert {row["variant"] for row in results} == set(REQUIRED_VARIANTS) | {
        "optimized_mapped"
    }
    assert observed == {
        "residual": residual,
        "source_layers": 64,
        "feature_mode": "mapper_source_base",
        "artifact": kwargs["mapper"],
    }
    injected_cache_layers = {
        call["cache_layers"]
        for call in kwargs["target_model"].calls
        if call["cache_position"] is not None
    }
    assert injected_cache_layers == {36}


@pytest.mark.parametrize(
    ("source", "target"),
    [
        (_FakeModel(layers=64, kv_heads=1), _FakeModel(layers=36, kv_heads=2)),
        (_FakeModel(layers=64, head_dim=1), _FakeModel(layers=36, head_dim=2)),
    ],
)
def test_cross_depth_rejects_incompatible_source_target_kv_geometry(
    source: _FakeModel, target: _FakeModel
) -> None:
    residual = SimpleNamespace(layers=36, heads=1, head_dim=1, input_dim=1)

    with pytest.raises(ValueError, match="KV heads and head_dim"):
        runner_module._require_evaluation_compatibility(
            source,
            target,
            mapper=_cross_depth_artifact(),
            residual=residual,
            source_model_id="source",
            source_revision="a" * 40,
            target_model_id="target",
            target_revision="b" * 40,
            residual_base_mode="ridge",
            residual_feature_mode="base",
        )


def test_cross_depth_accepts_mapper_only_controls_and_rejects_incomplete_mapper() -> None:
    source = _FakeModel(layers=64)
    target = _FakeModel(layers=36)
    residual = SimpleNamespace(layers=36, heads=1, head_dim=1, input_dim=1)
    common = {
        "source_model_id": "source",
        "source_revision": "a" * 40,
        "target_model_id": "target",
        "target_revision": "b" * 40,
        "residual_base_mode": "ridge",
        "residual_feature_mode": "base",
    }

    source_shape, target_shape = runner_module._require_evaluation_compatibility(
        source,
        target,
        mapper=_cross_depth_artifact(),
        residual=None,
        **common,
    )
    assert (source_shape.layers, target_shape.layers) == (64, 36)
    with pytest.raises(ValueError, match="every target layer"):
        runner_module._require_evaluation_compatibility(
            source,
            target,
            mapper=_cross_depth_artifact(target_layers=35),
            residual=residual,
            **common,
        )


@pytest.mark.parametrize(
    ("mapper", "error"),
    [
        (_cross_depth_artifact(heads=2), "mapper source KV heads"),
        (_cross_depth_artifact(head_dim=2), "mapper head_dim"),
    ],
)
def test_cross_depth_rejects_mapper_kv_geometry(
    mapper: TransferMapArtifact, error: str
) -> None:
    with pytest.raises(ValueError, match=error):
        runner_module._require_evaluation_compatibility(
            _FakeModel(layers=64),
            _FakeModel(layers=36),
            mapper=mapper,
            residual=SimpleNamespace(layers=36, heads=1, head_dim=1, input_dim=1),
            source_model_id="source",
            source_revision="a" * 40,
            target_model_id="target",
            target_revision="b" * 40,
            residual_base_mode="ridge",
            residual_feature_mode="base",
        )


def test_cross_depth_rejects_residual_target_geometry() -> None:
    with pytest.raises(ValueError, match="residual layers"):
        runner_module._require_evaluation_compatibility(
            _FakeModel(layers=64),
            _FakeModel(layers=36),
            mapper=_cross_depth_artifact(),
            residual=SimpleNamespace(layers=64, heads=1, head_dim=1, input_dim=1),
            source_model_id="source",
            source_revision="a" * 40,
            target_model_id="target",
            target_revision="b" * 40,
            residual_base_mode="ridge",
            residual_feature_mode="base",
        )


def test_run_cases_rejects_source_target_token_id_mismatch(tmp_path: Path) -> None:
    class DifferentTokenizer(_Tokenizer):
        @staticmethod
        def encode(text: str, *, add_special_tokens: bool) -> list[int]:
            return [token + 1 for token in _Tokenizer.encode(text, add_special_tokens=add_special_tokens)]

    kwargs = _kwargs(tmp_path)
    kwargs["target_tokenizer"] = DifferentTokenizer()

    with pytest.raises(ValueError, match="raw token IDs differ"):
        run_cases(**kwargs)


def test_cli_writes_report_with_stubbed_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cases_path = tmp_path / "cases.jsonl"
    cases_path.write_text(
        "".join(json.dumps(case) + "\n" for case in _cases()), encoding="utf-8"
    )
    kwargs = _kwargs(tmp_path)
    monkeypatch.setattr(runner_module, "create_dynamic_cache", lambda cache: cache)
    monkeypatch.setattr(
        runner_module,
        "map_source_cache_to_target_cache",
        lambda cache, *_args, **_kwargs: tuple(
            layer
            if isinstance(layer, CacheLayer)
            else CacheLayer(keys=layer[0], values=layer[1])
            for layer in cache
        ),
    )

    def fake_run_from_pipeline(**received: Any) -> list[dict[str, Any]]:
        assert received["max_new_tokens"] == 3
        assert received["shuffle_seed"] == 7
        return run_cases(**kwargs)

    monkeypatch.setattr(runner_module, "run_from_pipeline", fake_run_from_pipeline)
    report_path = tmp_path / "report.json"
    assert (
        runner_module.main(
            [
                "--config",
                str(tmp_path / "config.yaml"),
                "--run-dir",
                str(tmp_path / "run"),
                "--cases",
                str(cases_path),
                "--results",
                str(kwargs["results_path"]),
                "--report",
                str(report_path),
                "--max-new-tokens",
                "3",
                "--shuffle-seed",
                "7",
            ]
        )
        == 0
    )
    summary = json.loads(capsys.readouterr().out)
    assert summary["complete"] is True
    assert report_path.is_file()
    assert read_jsonl(kwargs["results_path"])

    monkeypatch.setattr(
        runner_module,
        "run_self_check",
        lambda: {
            "complete": True,
            "self_check": True,
            "synthetic": True,
            "benchmark_claim_eligible": False,
        },
    )
    assert runner_module.main(["--self-check"]) == 0
    self_check_output = json.loads(capsys.readouterr().out)
    assert self_check_output["self_check"] is True
    assert self_check_output["benchmark_claim_eligible"] is False


def test_run_from_pipeline_requires_fit_and_wires_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cases_path = tmp_path / "cases.jsonl"
    cases_path.write_text(
        "".join(json.dumps(case) + "\n" for case in _cases()), encoding="utf-8"
    )
    mapper_path = tmp_path / "mapper.safetensors"
    mapper_path.write_bytes(b"mapper")
    source_loaded = SimpleNamespace(model=_FakeModel(), tokenizer=_Tokenizer())
    target_loaded = SimpleNamespace(model=_FakeModel(), tokenizer=_Tokenizer())
    source_pin = SimpleNamespace(model_id="source", revision="a" * 40)
    target_pin = SimpleNamespace(model_id="target", revision="b" * 40)
    runtime = SimpleNamespace(
        seed=7,
        dtype="float32",
        device="cpu",
        local_files_only=True,
        attention_implementation="sdpa",
    )
    config = SimpleNamespace(source=source_pin, target=target_pin, runtime=runtime)
    required_stages: list[str] = []

    class _Pipeline:
        def __init__(self, received_config: Any, run_dir: Path) -> None:
            assert received_config is config
            self.run_dir = run_dir

        def _require_passed(self, stage: str) -> None:
            required_stages.append(stage)

        @staticmethod
        def selected_mapper_path() -> Path:
            return mapper_path

        @staticmethod
        def load_model(pin: Any) -> Any:
            return source_loaded if pin is source_pin else target_loaded

    captured: dict[str, Any] = {}

    def fake_run_cases(**kwargs: Any) -> list[dict[str, Any]]:
        captured.update(kwargs)
        return []

    monkeypatch.setattr(config_module, "load_config", lambda _path: config)
    monkeypatch.setattr(runner_module, "RealKvTransferPipeline", _Pipeline)
    monkeypatch.setattr(
        runner_module, "load_mapper_artifact", lambda *_args, **_kwargs: object()
    )
    monkeypatch.setattr(runner_module, "file_sha256", lambda _path: "c" * 64)
    monkeypatch.setattr(runner_module, "run_cases", fake_run_cases)

    assert (
        runner_module.run_from_pipeline(
            config_path=tmp_path / "config.yaml",
            run_dir=tmp_path / "run",
            cases_path=cases_path,
            results_path=tmp_path / "results.jsonl",
        )
        == []
    )
    assert required_stages == ["fit"]
    assert captured["cases"][0]["id"] == _cases()[0]["id"]
    assert captured["mapper_sha256"] == "c" * 64
    assert captured["max_new_tokens"] == 128


def test_run_from_pipeline_uses_checkpoint_declared_residual_modes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cases_path = tmp_path / "cases.jsonl"
    cases_path.write_text(
        "".join(json.dumps(case) + "\n" for case in _cases()), encoding="utf-8"
    )
    mapper_path = tmp_path / "mapper.safetensors"
    mapper_path.write_bytes(b"mapper")
    checkpoint_path = tmp_path / "residual.pt"
    checkpoint_path.write_bytes(b"checkpoint")
    source_loaded = SimpleNamespace(model=_FakeModel(), tokenizer=_Tokenizer())
    target_loaded = SimpleNamespace(model=_FakeModel(), tokenizer=_Tokenizer())
    source_pin = SimpleNamespace(model_id="source", revision="a" * 40)
    target_pin = SimpleNamespace(model_id="target", revision="b" * 40)
    runtime = SimpleNamespace(
        seed=7,
        dtype="float32",
        device="cpu",
        local_files_only=True,
        attention_implementation="sdpa",
    )
    config = SimpleNamespace(source=source_pin, target=target_pin, runtime=runtime)

    class _Pipeline:
        def __init__(self, received_config: Any, run_dir: Path) -> None:
            self.run_dir = run_dir
            assert received_config is config

        @staticmethod
        def _require_passed(_stage: str) -> None:
            return None

        @staticmethod
        def selected_mapper_path() -> Path:
            return mapper_path

        @staticmethod
        def load_model(pin: Any) -> Any:
            return source_loaded if pin is source_pin else target_loaded

    captured_load: dict[str, Any] = {}
    captured_cases: dict[str, Any] = {}
    residual = SimpleNamespace(scale=0.25)

    def fake_load_residual(path: Path, **kwargs: Any) -> tuple[Any, dict[str, Any]]:
        captured_load.update(kwargs | {"path": path})
        return residual, {
            "step": 42,
            "base_mode": "direct",
            "feature_mode": "source_minus_base",
        }

    def fake_run_cases(**kwargs: Any) -> list[dict[str, Any]]:
        captured_cases.update(kwargs)
        return []

    monkeypatch.setattr(config_module, "load_config", lambda _path: config)
    monkeypatch.setattr(runner_module, "RealKvTransferPipeline", _Pipeline)
    monkeypatch.setattr(runner_module, "load_mapper_artifact", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(runner_module, "file_sha256", lambda _path: "c" * 64)
    monkeypatch.setattr(runner_module, "load_residual_for_inference", fake_load_residual)
    monkeypatch.setattr(runner_module, "run_cases", fake_run_cases)

    assert runner_module.run_from_pipeline(
        config_path=tmp_path / "config.yaml",
        run_dir=tmp_path / "run",
        cases_path=cases_path,
        results_path=tmp_path / "results.jsonl",
        residual_checkpoint=checkpoint_path,
        residual_scale=0.25,
    ) == []

    assert captured_load["path"] == checkpoint_path
    assert "base_mode" not in captured_load
    assert "feature_mode" not in captured_load
    assert captured_load["residual_scale"] == 0.25
    assert captured_cases["residual"] is residual
    assert captured_cases["residual_checkpoint_step"] == 42
    assert captured_cases["residual_base_mode"] == "direct"
    assert captured_cases["residual_feature_mode"] == "source_minus_base"


def test_tiny_real_qwen_dynamic_cache_end_to_end(tmp_path: Path) -> None:
    transformers = pytest.importorskip("transformers")
    config = transformers.Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=1024,
        rope_theta=1_000_000.0,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    torch.manual_seed(7)
    source = transformers.Qwen3ForCausalLM(config).eval()
    target = transformers.Qwen3ForCausalLM(config).eval()
    target.load_state_dict(source.state_dict())

    def head_map(head: int, kind: str) -> LinearHeadMap:
        weights = torch.zeros((16, 8))
        weights[head * 8 : (head + 1) * 8] = torch.eye(8)
        return LinearHeadMap(
            weights=weights,
            x_mean=torch.zeros(16),
            y_mean=torch.zeros(8),
            source_layers=(0,),
            target_layer=0,
            target_head=head,
            kind=cast(Any, kind),
            ridge_lambda=0.0,
        )

    mapper = TransferMapArtifact(
        source_model_id="tiny-qwen-source",
        source_revision="a" * 40,
        target_model_id="tiny-qwen-target",
        target_revision="b" * 40,
        layer_maps=(
            TargetLayerMap(
                target_layer=0,
                source_layers=(0,),
                key_maps=tuple(head_map(head, "key") for head in range(2)),
                value_maps=tuple(head_map(head, "value") for head in range(2)),
            ),
        ),
        source_kv_heads=2,
        head_dim=8,
    )
    cases = _cases()
    results = run_cases(
        cases=cases,
        results_path=tmp_path / "tiny-qwen-results.jsonl",
        source_model=source,
        target_model=target,
        source_tokenizer=_Tokenizer(),
        target_tokenizer=_Tokenizer(),
        mapper=mapper,
        source_rope=QwenRotaryAdapter(source),
        target_rope=QwenRotaryAdapter(target),
        source_model_id="tiny-qwen-source",
        source_revision="a" * 40,
        target_model_id="tiny-qwen-target",
        target_revision="b" * 40,
        mapper_path="in-memory-identity",
        mapper_sha256=mapper.digest(),
        runtime_dtype="float32",
        attention_implementation="sdpa",
        torch_version=str(torch.__version__),
        transformers_version=str(transformers.__version__),
        max_new_tokens=2,
    )

    assert len(results) == 5
    validate_results(results, cases)
    assert all(row["kl32"] is not None and row["kl32"] >= 0 for row in results)
    assert next(row for row in results if row["variant"] == "target_native")[
        "first_token_kl"
    ] == pytest.approx(0.0, abs=1e-7)
