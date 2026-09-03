from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from router.research.real_kv_transfer.ultravox_70b_target_speculative_benchmark import (
    DRAFT_MODEL,
    SOURCE_MODEL,
    ArmRecord,
    assert_exact_native_70b,
    install_awq_transformers_compatibility,
    parse_args,
    summarize,
    validate_development_index,
    validate_pinned_file,
)


def common(tmp_path: Path) -> list[str]:
    return [
        "--audio-file", str(tmp_path / "sample.wav"),
        "--output", str(tmp_path / "result.json"),
        "--mapper", str(tmp_path / "mapper.safetensors"),
        "--mapper-sha256", "0" * 64,
    ]


def test_cli_pins_models_fixed_tokens_devices_and_schedule(tmp_path: Path) -> None:
    args = parse_args(common(tmp_path))
    assert args.target_model == SOURCE_MODEL
    assert args.draft_model == DRAFT_MODEL
    assert (args.target_device, args.draft_device) == ("cuda:0", "cuda:1")
    assert not args.allow_shared_device
    assert args.max_new_tokens == 128
    assert (args.proposal_length, args.proposal_schedule) == (4, "constant")

    adaptive = parse_args([
        *common(tmp_path), "--proposal-length", "8", "--proposal-schedule", "adaptive",
        "--minimum-proposal-length", "2", "--proposal-growth-full-streak", "3",
    ])
    assert (adaptive.proposal_length, adaptive.minimum_proposal_length) == (8, 2)
    assert adaptive.proposal_growth_full_streak == 3


def test_cli_guards_development_split_and_residual_pair(tmp_path: Path) -> None:
    base = [
        "--dataset-parquet", str(tmp_path / "data.parquet"), "--dataset-index", "384",
        "--output", str(tmp_path / "out.json"), "--mapper", str(tmp_path / "mapper"),
        "--mapper-sha256", "0" * 64,
    ]
    with pytest.raises(SystemExit):
        parse_args(base)
    assert parse_args([*base, "--allow-final-split"]).allow_final_split
    with pytest.raises(ValueError, match="reserved for final"):
        validate_development_index(454)
    with pytest.raises(SystemExit):
        parse_args([*common(tmp_path), "--residual", str(tmp_path / "residual.pt")])


@pytest.mark.parametrize("override", [
    ("--target-device", "cuda:1"),
    ("--draft-device", "cuda:0"),
    ("--minimum-proposal-length", "5"),
    ("--proposal-growth-full-streak", "0"),
])
def test_cli_rejects_invalid_resident_or_schedule_controls(
    tmp_path: Path, override: tuple[str, str]
) -> None:
    with pytest.raises(SystemExit):
        parse_args([*common(tmp_path), *override])


def test_cli_allows_only_explicit_identical_shared_device(tmp_path: Path) -> None:
    shared = parse_args([
        *common(tmp_path), "--target-device", "cuda:0", "--draft-device", "cuda:0",
        "--allow-shared-device",
    ])
    assert shared.allow_shared_device
    assert shared.target_device == shared.draft_device == "cuda:0"

    with pytest.raises(SystemExit):
        parse_args([*common(tmp_path), "--allow-shared-device"])


def test_autoawq_activation_alias_is_installed_and_preserved() -> None:
    gelu = object()
    activations = SimpleNamespace(GELUTanh=gelu)
    modeling = SimpleNamespace(caching_allocator_warmup=lambda: "ok")
    install_awq_transformers_compatibility(activations, modeling)
    assert activations.PytorchGELUTanh is gelu
    assert modeling.caching_allocator_warmup() == "ok"

    existing = object()
    activations.PytorchGELUTanh = existing
    install_awq_transformers_compatibility(activations, modeling)
    assert activations.PytorchGELUTanh is existing


def test_allocator_compatibility_ignores_only_known_absmax_key() -> None:
    activations = SimpleNamespace(GELUTanh=object())

    def known_failure() -> None:
        raise AttributeError("Parameter layer.weight.absmax not found in model")

    modeling = SimpleNamespace(caching_allocator_warmup=known_failure)
    install_awq_transformers_compatibility(activations, modeling)
    assert modeling.caching_allocator_warmup() is None

    def unknown_failure() -> None:
        raise AttributeError("different missing parameter")

    modeling = SimpleNamespace(caching_allocator_warmup=unknown_failure)
    install_awq_transformers_compatibility(activations, modeling)
    with pytest.raises(AttributeError, match="different missing"):
        modeling.caching_allocator_warmup()


def test_hash_pin_is_fail_closed(tmp_path: Path) -> None:
    artifact = tmp_path / "mapper"
    artifact.write_bytes(b"mapped-cache")
    expected = hashlib.sha256(b"mapped-cache").hexdigest()
    assert validate_pinned_file(artifact, expected, "mapper") == expected
    with pytest.raises(ValueError, match="mismatch"):
        validate_pinned_file(artifact, "0" * 64, "mapper")
    with pytest.raises(ValueError, match="64 hexadecimal"):
        validate_pinned_file(artifact, "bad", "mapper")


def test_exact_guard_checks_values_and_fixed_length() -> None:
    assert_exact_native_70b((1, 2, 3), [1, 2, 3])
    with pytest.raises(AssertionError, match="token 1"):
        assert_exact_native_70b((1, 2, 3), (1, 9, 3))
    with pytest.raises(AssertionError, match="token 2"):
        assert_exact_native_70b((1, 2, 3), (1, 2))


def make_record(arm: str, initialization: str | None, calls: int) -> ArmRecord:
    return ArmRecord(
        repetition=0, arm=arm, draft_initialization=initialization,
        token_ids=(1, 2), token_ids_sha256="digest", output="ok",
        exact_native_70b_match=True, generated_tokens=2,
        phases_ms={"target_verification": 4.0}, ttft_ms=10.0, decode_ms=20.0,
        total_latency_ms=30.0, decode_tokens_per_second=100.0,
        draft_proposed=4 if initialization else 0,
        draft_accepted=3 if initialization else 0,
        draft_acceptance_rate=0.75 if initialization else None,
        target_forward_calls=calls, authoritative_target_calls=calls,
    )


def test_summary_preserves_both_draft_initializations_and_target_calls() -> None:
    records = [
        make_record("native_70b_greedy", None, 0),
        make_record("speculative_native_8b_audio_prefill", "native_audio_prefill", 9),
        make_record("speculative_mapped_70b_to_8b", "mapped_70b_cache", 7),
    ]
    summary = summarize(records)
    assert summary["speculative_native_8b_audio_prefill"]["median_target_forward_calls"] == 9
    assert summary["speculative_mapped_70b_to_8b"]["median_draft_acceptance_rate"] == 0.75


def test_module_keeps_gpu_dependencies_lazy() -> None:
    source = Path(
        "research/router/research/real_kv_transfer/ultravox_70b_target_speculative_benchmark.py"
    ).read_text()
    prefix = source.split("def run(", 1)[0]
    assert "import torch" not in prefix
    assert "import bitsandbytes" not in prefix
    assert "from transformers" not in prefix
    assert '"target_authoritative": True' in source
    assert "assert_exact_native_70b(native_tokens, generation.token_ids)" in source
