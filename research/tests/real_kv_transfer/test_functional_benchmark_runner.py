# pyright: reportMissingImports=false, reportUnknownMemberType=false, reportPrivateUsage=false

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from router.research.real_kv_transfer import functional_benchmark_runner as runner_module
from router.research.real_kv_transfer.functional_benchmark import evaluate, read_jsonl
from router.research.real_kv_transfer.functional_benchmark_runner import (
    canonical_token_ids,
    extract_final_response,
    run_cases,
)
from router.research.real_kv_transfer.mapper import (
    CacheLayer,
    LinearHeadMap,
    TargetLayerMap,
    TransferMapArtifact,
)
from router.research.real_kv_transfer.modeling import QwenRotaryAdapter

torch = pytest.importorskip("torch")

CASES_PATH = (
    Path(__file__).resolve().parents[3]
    / "benchmarks"
    / "kv_transfer_functional_v1"
    / "cases.jsonl"
)


class _Tokenizer:
    eos_token_id = 4

    @staticmethod
    def encode(text: str, *, add_special_tokens: bool) -> list[int]:
        encoded = [10 + ord(character) % 20 for character in text]
        return ([1] if add_special_tokens else []) + encoded

    @staticmethod
    def decode(token_ids: list[int], *, skip_special_tokens: bool) -> str:
        del skip_special_tokens
        return "ANSWER" if token_ids == [3, 4] else ":".join(str(token) for token in token_ids)

    @staticmethod
    def convert_tokens_to_ids(token: str) -> int:
        return {"<think>": 98, "</think>": 99}.get(token, -1)

    @staticmethod
    def convert_ids_to_tokens(token_id: int) -> str:
        return {98: "<think>", 99: "</think>"}.get(token_id, "<unk>")


class _FakeModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))
        self.config = SimpleNamespace(
            num_hidden_layers=1,
            num_key_value_heads=1,
            head_dim=1,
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
        key = torch.zeros((1, 1, total_length, 1), device=input_ids.device)
        value = torch.zeros_like(key)
        logits = torch.zeros((1, input_ids.shape[1], 5), device=input_ids.device)
        next_token = 4 if int(input_ids[0, -1]) == 3 else 3
        logits[..., next_token] = 10.0
        self.calls.append(
            {
                "input_length": int(input_ids.shape[1]),
                "prefix_length": prefix_length,
                "cache_position": (
                    cache_position.detach().cpu().tolist() if cache_position is not None else None
                ),
            }
        )
        return SimpleNamespace(logits=logits, past_key_values=((key, value),))


def test_canonical_boundary_and_thinking_answer_extraction() -> None:
    tokenizer = _Tokenizer()
    case = {"id": "x", "prefix": "remember", "probe": "answer"}

    prefix, probe = canonical_token_ids(tokenizer, case)

    assert prefix[0] == 1
    assert probe[0] != 1
    assert extract_final_response(tokenizer, [12, 99, 3, 4]) == "ANSWER"
    assert extract_final_response(tokenizer, [98, 12, 13]) == ""


def test_answer_extraction_supports_tokenizer_without_thinking_tokens() -> None:
    class LlamaLikeTokenizer:
        def convert_tokens_to_ids(self, _token: str) -> None:
            return None

        def convert_ids_to_tokens(self, token: int) -> str:
            assert token is not None
            return str(token)

        def decode(self, tokens: list[int], *, skip_special_tokens: bool) -> str:
            assert skip_special_tokens
            return " ".join(str(token) for token in tokens)

    assert extract_final_response(LlamaLikeTokenizer(), [1, 2, 3]) == "1 2 3"


def test_real_runner_boundary_four_arms_and_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    source = _FakeModel()
    target = _FakeModel()
    tokenizer = _Tokenizer()
    cases = read_jsonl(CASES_PATH)

    monkeypatch.setattr(
        "router.research.real_kv_transfer.functional_benchmark_runner.create_dynamic_cache",
        lambda cache: cache,
    )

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

    monkeypatch.setattr(
        "router.research.real_kv_transfer.functional_benchmark_runner."
        "map_source_cache_to_target_cache",
        identity_map,
    )
    results_path = tmp_path / "results.jsonl"
    kwargs = {
        "cases": cases,
        "results_path": results_path,
        "source_model": source,
        "target_model": target,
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
    }

    results = run_cases(**kwargs)

    assert len(results) == 160
    assert {row["variant"] for row in results} == {
        "target_native",
        "direct",
        "mapped",
        "no_context",
    }
    assert all(row["response"] == "ANSWER" for row in results)
    assert all(row["continuation_token_ids"] == [3, 4] for row in results)
    assert all(row["generation_truncated"] is False for row in results)
    probe_decodes = [
        call
        for call in target.calls
        if call["cache_position"] is not None and call["input_length"] > 1
    ]
    generation_steps = [
        call
        for call in target.calls
        if call["cache_position"] is not None and call["input_length"] == 1
    ]
    assert len(probe_decodes) == 120
    assert len(generation_steps) == 160
    assert all(call["cache_position"][0] == call["prefix_length"] for call in probe_decodes)
    assert all(call["cache_position"][0] == call["prefix_length"] for call in generation_steps)
    assert mapper_calls == 40
    assert len(read_jsonl(results_path)) == 160
    report = evaluate(cases, results)
    assert report["result_count"] == 160
    assert all(not missing for missing in report["missing_required_results"].values())

    source_call_count = len(source.calls)
    target_call_count = len(target.calls)
    resumed = run_cases(**kwargs)

    assert len(resumed) == 160
    assert len(source.calls) == source_call_count
    assert len(target.calls) == target_call_count

    changed_mapper = dict(kwargs)
    changed_mapper["mapper_sha256"] = "d" * 64
    with pytest.raises(ValueError, match="mapper_sha256"):
        run_cases(**changed_mapper)

    report_path = tmp_path / "report.json"
    cli_kwargs: dict[str, Any] = {}

    def fake_run_from_pipeline(**received: Any) -> list[dict[str, Any]]:
        cli_kwargs.update(received)
        return results

    monkeypatch.setattr(runner_module, "run_from_pipeline", fake_run_from_pipeline)
    assert (
        runner_module.main(
            [
                "--config",
                "config.yaml",
                "--run-dir",
                str(tmp_path / "run"),
                "--cases",
                str(CASES_PATH),
                "--results",
                str(results_path),
                "--report",
                str(report_path),
                "--source-device",
                "cuda:0",
                "--target-device",
                "cuda:1",
            ]
        )
        == 0
    )
    public_output = json.loads(capsys.readouterr().out)
    assert public_output["complete"] is True
    assert public_output["result_count"] == 160
    assert cli_kwargs["source_device"] == "cuda:0"
    assert cli_kwargs["target_device"] == "cuda:1"
    assert json.loads(report_path.read_text())["result_count"] == 160


def test_real_runner_adds_ridge_nn_arm_with_checkpoint_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _FakeModel()
    target = _FakeModel()
    tokenizer = _Tokenizer()
    cases = read_jsonl(CASES_PATH)
    monkeypatch.setattr(
        "router.research.real_kv_transfer.functional_benchmark_runner.create_dynamic_cache",
        lambda cache: cache,
    )
    monkeypatch.setattr(
        "router.research.real_kv_transfer.functional_benchmark_runner."
        "map_source_cache_to_target_cache",
        lambda cache, *_args, **_kwargs: tuple(
            layer
            if isinstance(layer, CacheLayer)
            else CacheLayer(keys=layer[0], values=layer[1])
            for layer in cache
        ),
    )
    residual_calls = 0

    def identity_residual(cache: Any, *_args: Any, **_kwargs: Any) -> Any:
        nonlocal residual_calls
        residual_calls += 1
        return cache

    monkeypatch.setattr(
        "router.research.real_kv_transfer.functional_benchmark_runner.apply_residual",
        identity_residual,
    )
    results_path = tmp_path / "ridge-nn-results.jsonl"
    results = run_cases(
        cases=cases,
        results_path=results_path,
        source_model=source,
        target_model=target,
        source_tokenizer=tokenizer,
        target_tokenizer=tokenizer,
        mapper=cast(TransferMapArtifact, object()),
        source_rope=object(),
        target_rope=object(),
        source_model_id="source",
        source_revision="a" * 40,
        target_model_id="target",
        target_revision="b" * 40,
        mapper_path="/mapper.safetensors",
        mapper_sha256="c" * 64,
        max_new_tokens=3,
        residual=cast(Any, object()),
        residual_checkpoint_path="/checkpoint.pt",
        residual_checkpoint_sha256="d" * 64,
        residual_checkpoint_step=80,
        residual_scale=0.25,
    )

    assert len(results) == 200
    assert {row["variant"] for row in results} == {
        "target_native",
        "direct",
        "mapped",
        "ridge_nn",
        "no_context",
    }
    assert residual_calls == 40
    ridge_nn = [row for row in results if row["variant"] == "ridge_nn"]
    assert len(ridge_nn) == 40
    assert all(row["residual_checkpoint_step"] == 80 for row in ridge_nn)
    assert all(row["residual_checkpoint_sha256"] == "d" * 64 for row in ridge_nn)
    assert all(row["residual_scale"] == 0.25 for row in ridge_nn)
    report = evaluate(cases, results)
    assert report["result_count"] == 200
    assert report["native_cache_fidelity"]["ridge_nn"]["paired_cases"] == 40


def test_real_qwen3_dynamic_cache_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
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

    layer_map = TargetLayerMap(
        target_layer=0,
        source_layers=(0,),
        key_maps=tuple(head_map(head, "key") for head in range(2)),
        value_maps=tuple(head_map(head, "value") for head in range(2)),
    )
    mapper = TransferMapArtifact(
        source_model_id="tiny-qwen-source",
        source_revision="a" * 40,
        target_model_id="tiny-qwen-target",
        target_revision="b" * 40,
        layer_maps=(layer_map,),
        source_kv_heads=2,
        head_dim=8,
    )
    cases = read_jsonl(CASES_PATH)
    results_path = tmp_path / "real-transformers-results.jsonl"
    report_path = tmp_path / "real-transformers-report.json"

    def run_real_qwen_from_cli(**kwargs: Any) -> list[dict[str, Any]]:
        assert kwargs["cases_path"] == CASES_PATH
        assert kwargs["results_path"] == results_path
        assert kwargs["max_new_tokens"] == 1
        return run_cases(
            cases=cases,
            results_path=kwargs["results_path"],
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
            max_new_tokens=kwargs["max_new_tokens"],
        )

    monkeypatch.setattr(runner_module, "run_from_pipeline", run_real_qwen_from_cli)
    assert (
        runner_module.main(
            [
                "--config",
                str(tmp_path / "tiny-config.yaml"),
                "--run-dir",
                str(tmp_path / "run"),
                "--cases",
                str(CASES_PATH),
                "--results",
                str(results_path),
                "--report",
                str(report_path),
                "--max-new-tokens",
                "1",
            ]
        )
        == 0
    )
    public_output = json.loads(capsys.readouterr().out)
    rows = read_jsonl(results_path)
    report = json.loads(report_path.read_text())

    assert public_output["complete"] is True
    assert public_output["case_count"] == 40
    assert public_output["result_count"] == 160
    assert len(rows) == 160
    assert report["result_count"] == 160
    assert all(not missing for missing in report["missing_required_results"].values())
    for variant in ("direct", "mapped"):
        fidelity = report["native_cache_fidelity"][variant]
        assert fidelity["native_first_token_agreement"]["rate"] == 1.0
        assert fidelity["native_continuation_token_agreement_mean"] == 1.0
