from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


PATH = Path(__file__).parents[1] / "research" / "paper_replication" / "kvlingo.py"
SPEC = importlib.util.spec_from_file_location("paper_kvlingo", PATH)
assert SPEC and SPEC.loader
kvlingo = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = kvlingo
SPEC.loader.exec_module(kvlingo)


torch = pytest.importorskip("torch")


def test_frozen_jsonl_splits_and_hashes(tmp_path: Path) -> None:
    path = tmp_path / "data.jsonl"
    rows = [
        {
            "id": "train",
            "prefix": "ab",
            "continuation": "c",
            "split": "train",
            "provenance": {"packed": False},
        },
        {"id": "dev", "prefix": "ab", "continuation": "c", "split": "dev"},
        {"id": "eval", "prefix": "ab", "continuation": "c", "split": "eval"},
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    splits, hashes = kvlingo.load_jsonl(path)
    assert [row.id for row in splits["train"]] == ["train"]
    assert hashes["dataset"] == kvlingo.sha256_file(path)
    assert hashes["dev"] == kvlingo.split_sha256(splits["dev"])
    expected_train_bytes = (
        kvlingo.canonical_json(
            {"id": "train", "prefix": "ab", "continuation": "c", "split": "train"}
        )
        + "\n"
    ).encode()
    import hashlib

    assert hashes["train"] == hashlib.sha256(expected_train_bytes).hexdigest()
    kvlingo.load_jsonl(
        path,
        expected_dataset_sha256=hashes["dataset"],
        expected_split_sha256={name: hashes[name] for name in kvlingo.SPLITS},
    )
    with pytest.raises(ValueError, match="dataset SHA-256 mismatch"):
        kvlingo.load_jsonl(path, expected_dataset_sha256="0" * 64)


def test_stage1_fp64_pseudoinverse_recovers_separate_no_bias_kv_maps() -> None:
    torch.manual_seed(3)
    source_width, target_width = 3, 2
    translator = kvlingo.HeadMixingTranslator(1, source_width, target_width)
    assert translator.key_maps[0].bias is None
    assert translator.value_maps[0].bias is None
    true_k = torch.tensor([[1.0, 2.0, -1.0], [0.5, -0.2, 0.3]])
    true_v = torch.tensor([[-0.3, 0.7, 1.2], [2.0, -1.0, 0.1]])
    source_k = torch.randn(1, 20, source_width)
    source_v = torch.randn(1, 20, source_width) * 2 + 1
    target_k = source_k @ true_k.T
    target_v = source_v @ true_v.T
    moments = kvlingo.SecondMoments(1, source_width, target_width)
    moments.add([(source_k, source_v)], [(target_k, target_v)])
    assert moments.xx[0].dtype == torch.float64
    kvlingo.solve_stage1(translator, moments, 1e-8)
    assert torch.allclose(translator.key_maps[0].weight, true_k, atol=1e-5)
    assert torch.allclose(translator.value_maps[0].weight, true_v, atol=1e-5)


def test_relative_eigenvalue_cutoff_zeroes_unidentifiable_direction() -> None:
    matrix = torch.diag(torch.tensor([1.0, 1e-10], dtype=torch.float64))
    inverse = kvlingo.symmetric_pinv(matrix, rtol=1e-8)
    assert torch.equal(
        inverse, torch.diag(torch.tensor([1.0, 0.0], dtype=torch.float64))
    )


def _tiny_qwen(seed: int, *, hidden: int, heads: int, kv_heads: int):
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(seed)
    config = transformers.Qwen3Config(
        vocab_size=41,
        hidden_size=hidden,
        intermediate_size=hidden * 2,
        num_hidden_layers=2,
        num_attention_heads=heads,
        num_key_value_heads=kv_heads,
        head_dim=8,
        max_position_embeddings=128,
        eos_token_id=40,
        pad_token_id=40,
        attention_dropout=0.0,
    )
    config._attn_implementation = "sdpa"
    return transformers.Qwen3ForCausalLM(config).eval().requires_grad_(False)


def test_tiny_qwen_pre_norm_reinjection_and_distillation_gradient() -> None:
    source = _tiny_qwen(1, hidden=32, heads=4, kv_heads=2)
    target = _tiny_qwen(2, hidden=48, heads=6, kv_heads=3)
    translator = kvlingo.HeadMixingTranslator(2, 16, 24)
    prefix = torch.tensor([1, 2, 3, 4, 5], dtype=torch.long)
    continuation = torch.tensor([6, 7, 8], dtype=torch.long)

    output = kvlingo.example_logits(
        source,
        target,
        translator,
        prefix,
        continuation,
        need_native_reinjection=True,
        need_full_native=True,
    )
    assert output["teacher"].shape == (1, 3, 41)
    assert output["student"].shape == (1, 3, 41)
    assert torch.allclose(
        output["teacher"], output["native_reinjected"], atol=2e-5, rtol=2e-5
    )
    assert torch.allclose(
        output["teacher"], output["full_native"], atol=2e-5, rtol=2e-5
    )
    assert target.config._attn_implementation == "sdpa"
    loss = kvlingo._full_vocab_kl(output["teacher"], output["student"])
    assert torch.isfinite(loss) and loss > 0
    loss.backward()
    assert all(parameter.grad is not None for parameter in translator.parameters())
    assert all(parameter.grad is None for parameter in source.parameters())
    assert all(parameter.grad is None for parameter in target.parameters())

    with torch.no_grad():
        source_pre, _ = kvlingo._prefix_capture(source, prefix[:-1])
        mapped = translator(source_pre)
        pairs = kvlingo.target_cache_pairs(
            target, mapped, cache_length=prefix.numel() - 1
        )
        _logits, advanced = kvlingo.boundary_logits_with_cache(
            target,
            prefix[-1:],
            kvlingo.dynamic_cache(pairs, target.config),
            cache_length=prefix.numel() - 1,
        )
    assert kvlingo.cache_sequence_length(advanced) == prefix.numel()
    native_control = kvlingo.native_split_sanity(target, prefix, continuation)
    assert native_control["reconstructed_cache_exact"] == 1.0
    assert native_control["reconstructed_suffix_logits_exact"] == 1.0
    assert native_control["native_cache_advanced"] == 1.0
    assert native_control["reconstructed_cache_advanced"] == 1.0
    assert native_control["expected_final_cache_tokens"] == (
        prefix.numel() - 1 + continuation.numel()
    )


def test_prefix_cap_preserves_final_generation_boundary() -> None:
    class Tokenizer:
        def encode(self, text, *, add_special_tokens):
            assert not add_special_tokens
            return [int(value) for value in text.split()]

    row = kvlingo.Example("x", "1 2 3 4 5", "6 7", "train")
    prefix, continuation, original = kvlingo.encode_example(
        Tokenizer(), row, prefix_cap=3, continuation_cap=1
    )
    assert prefix.tolist() == [3, 4, 5]
    assert continuation.tolist() == [6]
    assert original == {"prefix": 5, "continuation": 2}


def _native_control_metrics(**overrides: float) -> dict[str, float]:
    metrics = {
        "kl": 0.25,
        "max_abs_logit_delta": 1.0,
        "top1_agreement": 0.5,
        "first_token_top1_agreement": 0.0,
        "split_nll": 1.0,
        "split_ppl": 2.0,
        "full_nll": 1.0,
        "full_ppl": 2.0,
        "reconstructed_cache_exact": 1.0,
        "reconstructed_key_max_abs_delta": 0.0,
        "reconstructed_value_max_abs_delta": 0.0,
        "reconstructed_suffix_kl": 0.0,
        "reconstructed_suffix_max_abs_logit_delta": 0.0,
        "reconstructed_suffix_logits_exact": 1.0,
        "reconstructed_suffix_top1_agreement": 1.0,
        "expected_final_cache_tokens": 6.0,
        "native_final_cache_tokens": 6.0,
        "reconstructed_final_cache_tokens": 6.0,
        "native_cache_advanced": 1.0,
        "reconstructed_cache_advanced": 1.0,
    }
    metrics.update(overrides)
    return metrics


def _native_preflight_args(tmp_path: Path) -> SimpleNamespace:
    return SimpleNamespace(
        output=str(tmp_path),
        native_sanity_kl_threshold=1e-2,
        native_sanity_examples=1,
        native_sanity_min_prefix=128,
        native_sanity_calibration="test calibration",
        smoke=True,
    )


def _tokenizer():
    class Tokenizer:
        def encode(self, text, *, add_special_tokens):
            assert not add_special_tokens
            return [int(value) for value in text.split()]

    return Tokenizer()


def test_native_preflight_treats_full_split_argmax_difference_as_diagnostic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        kvlingo, "native_split_sanity", lambda *_args: _native_control_metrics()
    )
    row = kvlingo.Example("dev", "1 2 3 4", "5 6", "dev")
    result = kvlingo.run_native_preflight(
        _native_preflight_args(tmp_path),
        object(),
        _tokenizer(),
        [row],
        kvlingo.SMOKE_PROTOCOL,
        {"seed": 42},
    )
    assert result["passed"] is True
    assert result["records"][0]["metrics"]["first_token_top1_agreement"] == 0.0
    assert result["records"][0]["metrics"]["kl"] > 1e-2


@pytest.mark.parametrize(
    "failed_field",
    [
        "reconstructed_cache_exact",
        "reconstructed_suffix_logits_exact",
        "native_cache_advanced",
        "reconstructed_cache_advanced",
    ],
)
def test_failed_native_preflight_persists_strict_control_diagnostics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failed_field: str
) -> None:
    monkeypatch.setattr(
        kvlingo,
        "native_split_sanity",
        lambda *_args: _native_control_metrics(**{failed_field: 0.0}),
    )

    row = kvlingo.Example("dev", "1 2 3 4", "5 6", "dev")
    with pytest.raises(RuntimeError, match="preflight failed"):
        kvlingo.run_native_preflight(
            _native_preflight_args(tmp_path),
            object(),
            _tokenizer(),
            [row],
            kvlingo.SMOKE_PROTOCOL,
            {"seed": 42},
        )
    diagnostic = json.loads((tmp_path / "native-preflight.json").read_text())
    assert diagnostic["passed"] is False
    assert diagnostic["records"][0]["metrics"][failed_field] == 0.0
    assert diagnostic["records"][0]["passed"] is False


def test_checkpoint_contains_resumable_training_state(tmp_path: Path) -> None:
    translator = kvlingo.HeadMixingTranslator(2, 4, 6)
    optimizer = torch.optim.AdamW(translator.parameters(), lr=1e-4, weight_decay=0)
    scheduler = kvlingo.cosine_schedule(optimizer, updates=10, warmup_fraction=0.1)
    payload = kvlingo.checkpoint_payload(
        translator,
        stage="stage2",
        metadata={"hashes": {"dataset": "fixed"}},
        optimizer=optimizer,
        scheduler=scheduler,
        update=3,
        cursor=7,
        order=[2, 0, 1],
    )
    path = tmp_path / "state.pt"
    kvlingo.atomic_save(path, payload)
    restored, raw = kvlingo.load_translator(path, torch.device("cpu"))
    assert raw["training"] == {"update": 3, "cursor": 7, "order": [2, 0, 1]}
    assert {"optimizer", "scheduler", "rng"} <= raw.keys()
    assert restored.layers == 2
    assert not list(tmp_path.glob("*.tmp"))


def test_checkpoint_identity_is_fail_closed_and_run_prefers_latest_stage(
    tmp_path: Path,
) -> None:
    metadata = {
        "source_model": "/source",
        "target_model": "/target",
        "hashes": {"dataset": "frozen"},
        "protocol": {"updates": 5000},
        "attention_backend": "sdpa",
        "seed": 42,
        "scope": "scope",
    }
    kvlingo._validate_checkpoint_data({"metadata": dict(metadata)}, metadata)
    incomplete = dict(metadata)
    incomplete.pop("seed")
    with pytest.raises(ValueError, match="missing required identity field: seed"):
        kvlingo._validate_checkpoint_data({"metadata": incomplete}, metadata)

    assert kvlingo.run_resume_checkpoint(tmp_path) is None
    stage1 = tmp_path / "stage1.pt"
    stage1.touch()
    assert kvlingo.run_resume_checkpoint(tmp_path) == stage1
    stage2 = tmp_path / "stage2-last.pt"
    stage2.touch()
    assert kvlingo.run_resume_checkpoint(tmp_path) == stage2

    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        kvlingo.fit_stage1(
            SimpleNamespace(output=str(tmp_path)),
            None,
            None,
            None,
            [],
            {},
            kvlingo.SMOKE_PROTOCOL,
        )


def test_smoke_is_explicitly_distinct_from_paper_defaults() -> None:
    parser = kvlingo.build_parser()
    common = [
        "--source-model",
        "source",
        "--target-model",
        "target",
        "--dataset",
        "data",
        "--output",
        "out",
    ]
    paper = kvlingo.protocol_from_args(parser.parse_args(["run", *common]))
    smoke_args = parser.parse_args(["run", *common, "--smoke"])
    smoke_args.native_sanity_kl_threshold = 1e-3
    smoke_args.native_sanity_calibration = "strict float32 control"
    smoke = kvlingo.protocol_from_args(smoke_args)
    assert paper == kvlingo.PAPER_PROTOCOL
    assert smoke == kvlingo.SMOKE_PROTOCOL
    metadata = kvlingo._metadata(
        smoke_args,
        {"dataset": "d", "train": "t", "dev": "v", "eval": "e"},
        smoke,
    )
    assert metadata["deviations"]
    assert "not a full paper replication" in metadata["deviations"][0]
    assert metadata["seed"] == 42
    assert metadata["attention_backend"] == "sdpa"
    assert any("learning-rate sweep" in item for item in metadata["deviations"])
