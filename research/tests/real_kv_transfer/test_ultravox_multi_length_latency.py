from __future__ import annotations

from types import SimpleNamespace

import pytest

from router.research.real_kv_transfer import ultravox_multi_length_latency as latency


def common(tmp_path) -> list[str]:
    return [
        "--audio-file",
        str(tmp_path / "sample.wav"),
        "--mapper",
        str(tmp_path / "mapper.safetensors"),
        "--output",
        str(tmp_path / "latency.json"),
    ]


def test_cli_fixes_acceptance_matrix_and_repeated_warm_measurements(tmp_path) -> None:
    args = latency.parse_args(common(tmp_path))

    assert tuple(args.lengths) == (16, 64, 128, 256)
    assert args.warmups == 3
    assert args.repetitions == 12
    assert args.profile == "70b-to-8b"

    for invalid in (
        ["--lengths", "16", "128", "256"],
        ["--lengths", "16", "64", "128", "255"],
        ["--warmups", "0"],
        ["--repetitions", "1"],
    ):
        with pytest.raises(SystemExit):
            latency.parse_args([*common(tmp_path), *invalid])


def test_cli_fails_closed_on_burned_legacy_heldout_rows(tmp_path) -> None:
    base = [
        "--dataset-parquet",
        str(tmp_path / "data.parquet"),
        "--mapper",
        str(tmp_path / "mapper.safetensors"),
        "--output",
        str(tmp_path / "latency.json"),
    ]
    for index in (384, 420, 454):
        with pytest.raises(SystemExit):
            latency.parse_args([*base, "--dataset-index", str(index)])
    assert latency.parse_args([*base, "--dataset-index", "383"]).dataset_index == 383
    assert latency.parse_args(
        [*base, "--dataset-index", "384", "--allow-final-split"]
    ).allow_final_split


def test_profiles_pin_real_public_70b_to_8b_and_8b_to_1b_paths() -> None:
    large = latency.PROFILES["70b-to-8b"]
    compact = latency.PROFILES["8b-to-1b"]

    assert (large.source_layers, large.target_layers) == (80, 32)
    assert (large.source_head_dim, large.target_head_dim) == (128, 128)
    assert large.source_quantization == "nf4"
    assert (large.source_spec().device, large.target_spec().device) == (
        "cuda:0",
        "cuda:1",
    )

    assert (compact.source_layers, compact.target_layers) == (32, 16)
    assert (compact.source_head_dim, compact.target_head_dim) == (128, 64)
    assert compact.source_quantization is None
    assert compact.source_model == large.target_model
    assert compact.source_revision == large.target_revision
    assert latency.ULTRAVOX_8B_TO_1B_MAPPER_SHA256 == (
        "a4450f3628b31f47aaf0209717bd14c10a40f3fee5a756293cc53e0a90282cfa"
    )


def test_8b_to_1b_latency_rejects_unfrozen_mapper_before_gpu_work(tmp_path) -> None:
    mapper = tmp_path / "mapper.safetensors"
    mapper.write_bytes(b"synthetic mapper")
    with pytest.raises(ValueError, match="frozen candidate hash"):
        latency.validate_mapper_file_hash(mapper, "8b-to-1b")
    assert latency.validate_mapper_file_hash(mapper, "70b-to-8b")


@pytest.mark.parametrize("profile_name", tuple(latency.PROFILES))
def test_mapper_validation_is_profile_pinned_and_geometry_fail_closed(
    profile_name: str,
) -> None:
    profile = latency.PROFILES[profile_name]
    layers = tuple(
        SimpleNamespace(source_layers=(index % profile.source_layers,))
        for index in range(profile.target_layers)
    )
    mapper = SimpleNamespace(
        source_model_id=profile.source_model,
        source_revision=profile.source_revision,
        target_model_id=profile.target_model,
        target_revision=profile.target_revision,
        layer_maps=layers,
        source_kv_heads=8,
        head_dim=profile.source_head_dim,
    )

    assert latency.validate_mapper(mapper, profile)
    mapper.target_revision = "wrong"
    with pytest.raises(ValueError, match="pin mismatch"):
        latency.validate_mapper(mapper, profile)


def test_hardware_contract_requires_exactly_physical_h100_gpus_zero_and_one(
    monkeypatch,
) -> None:
    class FakeCuda:
        @staticmethod
        def is_available() -> bool:
            return True

        @staticmethod
        def device_count() -> int:
            return 2

        @staticmethod
        def get_device_name(index: int) -> str:
            return f"NVIDIA H100 80GB HBM3 #{index}"

    torch = SimpleNamespace(cuda=FakeCuda())
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    monkeypatch.setattr(
        latency,
        "_nvidia_csv",
        lambda _query: [
            ["0", "GPU-a", "NVIDIA H100 80GB HBM3", "81559", "81000"],
            ["1", "GPU-b", "NVIDIA H100 80GB HBM3", "81559", "81000"],
        ],
    )
    monkeypatch.setattr(latency, "_competing_processes", lambda _uuids: [])

    inventory = latency.validate_gpu_contract(torch)
    assert [row["physical_index"] for row in inventory] == [0, 1]

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(RuntimeError, match="exactly '0,1'"):
        latency.validate_gpu_contract(torch)


def make_trial(
    arm: str, tokens: int, repetition: int, total_ms: float
) -> latency.Trial:
    token_ids = tuple(range(tokens))
    return latency.Trial(
        arm=arm,
        generated_tokens=tokens,
        repetition=repetition,
        arm_order_position=0,
        phases_ms={"post_ttft_decode": total_ms - 1.0},
        ttft_ms=1.0,
        post_ttft_decode_ms=total_ms - 1.0,
        total_ms=total_ms,
        phase_sum_ms=total_ms - 1.0,
        total_minus_phase_sum_ms=1.0,
        post_ttft_tokens_per_second=100.0,
        response_tokens_per_second=90.0,
        cross_device_payload_bytes=0,
        token_ids=token_ids,
        token_ids_sha256="digest",
        output="synthetic",
        prefix_cache_tokens=10,
        boundary_token_id=42,
        gpu_memory={},
    )


def test_summary_retains_all_twelve_arm_length_cells_from_raw_trials() -> None:
    trials = [
        make_trial(arm, tokens, repetition, float(repetition + tokens))
        for tokens in latency.TOKEN_LENGTHS
        for arm in latency.ARMS
        for repetition in range(2)
    ]

    summary = latency.summarize_trials(trials)
    assert len(summary) == 12
    assert all(cell["trial_count"] == 2 for cell in summary.values())
    assert summary["native_small/16"]["median_total_ms"] == 16.5
    assert summary["transfer/256"]["first_token_stable"]


def test_arm_order_rotation_balances_first_position() -> None:
    orders = [latency._rotated_arms(index) for index in range(3)]
    assert [order[0] for order in orders] == list(latency.ARMS)
