from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from router.research.real_kv_transfer.qwen3_speculative_greedy_benchmark import (
    DecodeState,
    GenerationResult,
)
from router.research.real_kv_transfer.ultravox_speculative_greedy_benchmark import (
    DEFAULT_DRAFT_MODEL,
    DEFAULT_VERIFIER_MODEL,
    RunRecord,
    SetupMeasurement,
    _validate_decoder_geometry,
    assert_exact_token_identity,
    make_run_record,
    parse_args,
    resolve_draft_initialization,
    summarize_records,
    token_identity_metrics,
    validate_development_index,
)


class Tokenizer:
    def decode(self, token_ids, *, skip_special_tokens: bool) -> str:
        assert skip_special_tokens is True
        return " ".join(str(token) for token in token_ids)


def generation(tokens: tuple[int, ...], *, tps: float, ttft_ms: float = 2.0) -> GenerationResult:
    return GenerationResult(
        token_ids=tokens,
        ttft_ms=ttft_ms,
        total_latency_ms=20.0,
        committed_tokens_per_second=tps,
        draft_proposed=8,
        draft_accepted=6,
        draft_acceptance_rate=0.75,
        approximate_proposed=0,
        approximate_accepted=0,
        approximate_acceptance_rate=None,
        phase_timings_ms={"target_verification": 12.0},
    )


def setup() -> SetupMeasurement:
    return SetupMeasurement(
        verifier_state=DecodeState(cache=object(), next_token=10, length=32),
        draft_state=DecodeState(cache=object(), next_token=10, length=32),
        input_ids=(1, 2, 3),
        wall_ms=100.0,
        phases_ms={"verifier_audio_prefill": 80.0, "cache_mapping": 15.0},
        source_cache_bytes=4096,
        mapped_cache_bytes=1024,
    )


def record(arm: str, repetition: int, *, tps: float, ttft_ms: float) -> RunRecord:
    result = generation((10, 11, 12), tps=tps, ttft_ms=ttft_ms - 100.0)
    return make_run_record(
        repetition=repetition,
        arm=arm,
        initialization="mapped" if arm == "manual_speculative_greedy" else None,
        setup=setup(),
        generation=result,
        tokenizer=Tokenizer(),
        native_tokens=(10, 11, 12),
    )


def test_cli_defaults_to_public_pinned_models_and_split_gpus(tmp_path: Path) -> None:
    args = parse_args(
        ["--audio-file", str(tmp_path / "sample.wav"), "--output", str(tmp_path / "out.json")]
    )

    assert args.draft_model == DEFAULT_DRAFT_MODEL
    assert args.verifier_model == DEFAULT_VERIFIER_MODEL
    assert args.draft_device == "cuda:0"
    assert args.verifier_device == "cuda:1"
    assert args.max_new_tokens == 128
    assert args.proposal_length == 4
    assert args.warmups == 3
    assert args.repetitions == 12
    assert args.stop_on_eos is False
    assert args.allow_token_drift_audit is False


def test_cli_and_direct_guard_protect_untouched_final_indices(tmp_path: Path) -> None:
    common = [
        "--dataset-parquet",
        str(tmp_path / "data.parquet"),
        "--output",
        str(tmp_path / "out.json"),
    ]
    for index in (384, 420, 454):
        with pytest.raises(SystemExit):
            parse_args([*common, "--dataset-index", str(index)])
        with pytest.raises(ValueError, match="reserved for final"):
            validate_development_index(index)

    assert parse_args([*common, "--dataset-index", "383"]).dataset_index == 383
    assert parse_args([*common, "--dataset-index", "455"]).dataset_index == 455
    unlocked = parse_args([*common, "--dataset-index", "384", "--allow-final-split"])
    assert unlocked.allow_final_split is True


def test_draft_initialization_auto_prefers_mapper() -> None:
    assert resolve_draft_initialization("auto", None) == "native"
    assert resolve_draft_initialization("auto", Path("mapper.safetensors")) == "mapped"
    with pytest.raises(ValueError, match="requires a mapper"):
        resolve_draft_initialization("mapped", None)


def test_cli_requires_two_explicit_cuda_devices(tmp_path: Path) -> None:
    common = [
        "--audio-file",
        str(tmp_path / "sample.wav"),
        "--output",
        str(tmp_path / "out.json"),
    ]
    with pytest.raises(SystemExit):
        parse_args([*common, "--draft-device", "cpu"])
    with pytest.raises(SystemExit):
        parse_args([*common, "--verifier-device", "cuda"])
    with pytest.raises(SystemExit):
        parse_args([*common, "--verifier-device", "cuda:0"])


def test_decoder_geometry_accepts_64_dim_draft_and_128_dim_verifier() -> None:
    def loaded(*, layers: int, hidden_size: int, attention_heads: int = 32):
        config = SimpleNamespace(
            num_hidden_layers=layers,
            num_key_value_heads=8,
            num_attention_heads=attention_heads,
            hidden_size=hidden_size,
        )
        return SimpleNamespace(
            model=SimpleNamespace(language_model=SimpleNamespace(config=config))
        )

    draft = loaded(layers=16, hidden_size=2048)
    verifier = loaded(layers=32, hidden_size=4096)

    _validate_decoder_geometry(draft, layers=16, expected_head_dim=64, label="draft")
    _validate_decoder_geometry(
        verifier, layers=32, expected_head_dim=128, label="verifier"
    )
    with pytest.raises(ValueError, match=r"head_dim=64 \(expected 128\)"):
        _validate_decoder_geometry(
            draft, layers=16, expected_head_dim=128, label="draft"
        )


def test_exact_identity_guard_checks_every_token_and_length() -> None:
    assert_exact_token_identity([1, 2, 3], (1, 2, 3))
    with pytest.raises(AssertionError, match="diverged"):
        assert_exact_token_identity([1, 2, 3], [1, 9, 3])
    with pytest.raises(AssertionError, match="diverged"):
        assert_exact_token_identity([1, 2, 3], [1, 2])


def test_token_identity_metrics_report_drift_without_calling_it_exact() -> None:
    agreement, common_prefix = token_identity_metrics(
        [33, 128009, 128006, 78191, 128007, 271, 89208, 41911],
        [33, 128009, 128006, 78191, 128007, 271, 89208, 23367],
    )
    assert agreement == pytest.approx(7 / 8)
    assert common_prefix == 7


def test_cli_requires_explicit_opt_in_for_token_drift_audit(tmp_path: Path) -> None:
    args = parse_args(
        [
            "--audio-file",
            str(tmp_path / "sample.wav"),
            "--output",
            str(tmp_path / "out.json"),
            "--allow-token-drift-audit",
        ]
    )
    assert args.allow_token_drift_audit is True


def test_run_record_ttft_includes_audio_and_mapping_setup() -> None:
    result = generation((10, 11, 12), tps=150.0, ttft_ms=7.0)

    measured = make_run_record(
        repetition=0,
        arm="manual_speculative_greedy",
        initialization="mapped",
        setup=setup(),
        generation=result,
        tokenizer=Tokenizer(),
        native_tokens=(10, 11, 12),
    )

    assert measured.exact_native_match is True
    assert measured.ttft_ms == pytest.approx(107.0)
    assert measured.decode_ms == pytest.approx(20.0)
    assert measured.end_to_end_latency_ms == pytest.approx(120.0)
    assert measured.decode_tokens_per_second == pytest.approx(150.0)
    assert measured.setup_phases_ms["verifier_audio_prefill"] == 80.0
    assert measured.setup_phases_ms["cache_mapping"] == 15.0


def test_summary_reports_medians_speedup_and_exactness() -> None:
    records = [
        record("native_8b_greedy", 0, tps=40.0, ttft_ms=80.0),
        record("manual_speculative_greedy", 0, tps=80.0, ttft_ms=120.0),
        record("native_8b_greedy", 1, tps=60.0, ttft_ms=100.0),
        record("manual_speculative_greedy", 1, tps=120.0, ttft_ms=140.0),
    ]

    summary = summarize_records(records)

    assert summary["native_8b_greedy"]["median_decode_tokens_per_second"] == 50.0
    assert summary["manual_speculative_greedy"]["median_decode_tokens_per_second"] == 100.0
    assert summary["manual_speculative_greedy"]["all_exact_native_match"] is True
    assert summary["comparison"]["decode_tps_speedup"] == pytest.approx(2.0)
    assert summary["comparison"]["ttft_ratio"] == pytest.approx(130.0 / 90.0)
