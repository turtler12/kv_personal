from __future__ import annotations

import hashlib
import inspect
from dataclasses import dataclass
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


def synthetic_mapper(profile: latency.Profile, *, source_count: int = 1):
    layers = []
    for layer_index in range(profile.target_layers):
        source_layers = tuple(
            (layer_index + offset) % profile.source_layers
            for offset in range(source_count)
        )
        feature_dim = source_count * 8 * profile.source_head_dim

        def head_map(kind: str, head: int):
            return SimpleNamespace(
                source_layers=source_layers,
                target_layer=layer_index,
                target_head=head,
                kind=kind,
                weights=SimpleNamespace(
                    shape=(feature_dim, profile.target_head_dim)
                ),
                x_mean=SimpleNamespace(shape=(feature_dim,)),
                y_mean=SimpleNamespace(shape=(profile.target_head_dim,)),
            )

        layers.append(
            SimpleNamespace(
                target_layer=layer_index,
                source_layers=source_layers,
                key_maps=tuple(
                    head_map("key", head) for head in range(profile.target_kv_heads)
                ),
                value_maps=tuple(
                    head_map("value", head)
                    for head in range(profile.target_kv_heads)
                ),
            )
        )
    return SimpleNamespace(
        source_model_id=profile.source_model,
        source_revision=profile.source_revision,
        target_model_id=profile.target_model,
        target_revision=profile.target_revision,
        layer_maps=tuple(layers),
        source_kv_heads=8,
        head_dim=profile.source_head_dim,
        digest=lambda: "d" * 64,
    )


def residual_metadata(
    profile: latency.Profile, *, mapper_digest: str = "d" * 64
) -> dict:
    feature_mode = profile.residual_feature_modes[-1]
    input_dim = profile.target_head_dim
    if feature_mode == "mapper_source_base":
        input_dim = profile.source_head_dim * 2
    training = (
        {"pair_key": profile.residual_pair, "rank": 8}
        if profile.residual_pair is not None
        else {
            "base_mode": "ridge",
            "feature_mode": "mapper_source_base",
            "residual_kind": "gated",
            "key_rank": 4,
            "value_rank": 64,
            "source_layers": profile.source_layers,
            "target_layers": profile.target_layers,
            "kv_heads": profile.target_kv_heads,
            "head_dim": profile.target_head_dim,
            "mapper_k": 1,
            "residual_input_dim": input_dim,
        }
    )
    ranks = (8, 8, 8) if profile.residual_pair is not None else (64, 4, 64)
    return {
        "format_version": "real-kv-residual-rollout-checkpoint-v5",
        "base_mode": "ridge",
        "feature_mode": feature_mode,
        "mapper_digest": mapper_digest,
        "source_teacher_pin": f"{profile.source_model}@{profile.source_revision}",
        "target_decoder_pin": f"{profile.target_model}@{profile.target_revision}",
        "architecture": {
            "kind": profile.residual_kinds[-1],
            "layers": profile.target_layers,
            "heads": profile.target_kv_heads,
            "head_dim": profile.target_head_dim,
            "input_dim": input_dim,
            "rank": ranks[0],
            "key_rank": ranks[1],
            "value_rank": ranks[2],
        },
        "training_config": training,
    }


def test_cli_fixes_acceptance_matrix_and_repeated_warm_measurements(tmp_path) -> None:
    args = latency.parse_args(common(tmp_path))

    assert tuple(args.lengths) == (16, 64, 128, 256)
    assert args.warmups == 3
    assert args.repetitions == 12
    assert args.profile == "70b-to-8b"
    assert args.mapper_sha256 is None
    assert args.residual is None
    assert args.residual_sha256 is None

    for invalid in (
        ["--lengths", "16", "128", "256"],
        ["--lengths", "16", "64", "128", "255"],
        ["--warmups", "0"],
        ["--repetitions", "1"],
    ):
        with pytest.raises(SystemExit):
            latency.parse_args([*common(tmp_path), *invalid])


def test_cli_requires_hash_bound_residual_and_valid_lowercase_hashes(tmp_path) -> None:
    residual = tmp_path / "checkpoint.pt"
    sha = "a" * 64
    args = latency.parse_args(
        [
            *common(tmp_path),
            "--mapper-sha256",
            "b" * 64,
            "--residual",
            str(residual),
            "--residual-sha256",
            sha,
        ]
    )
    assert (args.residual, args.residual_sha256) == (residual, sha)
    for invalid in (
        ["--residual", str(residual)],
        ["--residual-sha256", sha],
        ["--mapper-sha256", "A" * 64],
        ["--residual", str(residual), "--residual-sha256", "short"],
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
    mapper = synthetic_mapper(profile)

    assert latency.validate_mapper(mapper, profile)
    mapper.target_revision = "wrong"
    with pytest.raises(ValueError, match="pin mismatch"):
        latency.validate_mapper(mapper, profile)


def test_mapper_layer_and_head_geometry_mutations_fail_closed() -> None:
    profile = latency.PROFILES["8b-to-1b"]
    mapper = synthetic_mapper(profile)
    mapper.layer_maps[0].key_maps[0].target_head = 1
    with pytest.raises(ValueError, match="layer/head geometry"):
        latency.validate_mapper(mapper, profile)
    mapper = synthetic_mapper(profile)
    mapper.layer_maps[0].value_maps[0].weights.shape = (1024, 128)
    with pytest.raises(ValueError, match="layer/head geometry"):
        latency.validate_mapper(mapper, profile)


@pytest.mark.parametrize("profile_name", tuple(latency.PROFILES))
def test_residual_metadata_accepts_each_registered_checkpoint_schema(
    profile_name: str,
) -> None:
    profile = latency.PROFILES[profile_name]
    latency.validate_residual_metadata(
        residual_metadata(profile),
        profile=profile,
        mapper=synthetic_mapper(profile),
        mapper_digest="d" * 64,
    )


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda value: value.update(format_version="legacy"), "schema"),
        (lambda value: value.update(mapper_digest="e" * 64), "mapper digest"),
        (lambda value: value.update(source_teacher_pin="wrong@pin"), "source pin"),
        (lambda value: value.update(target_decoder_pin="wrong@pin"), "target pin"),
        (
            lambda value: value["architecture"].update(layers=31),
            "layer/head geometry",
        ),
        (
            lambda value: value["architecture"].update(heads=7),
            "layer/head geometry",
        ),
        (
            lambda value: value["architecture"].update(head_dim=127),
            "layer/head geometry",
        ),
        (
            lambda value: value["architecture"].update(input_dim=999),
            "input geometry",
        ),
        (
            lambda value: value["training_config"].update(pair_key="v03"),
            "official v0.5",
        ),
        (
            lambda value: value["architecture"].update(rank=7),
            "official v0.5",
        ),
    ],
)
def test_official_v05_residual_mutations_fail_closed(mutation, message) -> None:
    profile = latency.PROFILES["8b-to-1b"]
    metadata = residual_metadata(profile)
    mutation(metadata)
    with pytest.raises(ValueError, match=message):
        latency.validate_residual_metadata(
            metadata,
            profile=profile,
            mapper=synthetic_mapper(profile),
            mapper_digest="d" * 64,
        )


def test_cross_profile_residual_and_70b_campaign_mutations_fail_closed() -> None:
    large = latency.PROFILES["70b-to-8b"]
    compact = latency.PROFILES["8b-to-1b"]
    with pytest.raises(ValueError, match="campaign"):
        latency.validate_residual_metadata(
            residual_metadata(compact),
            profile=large,
            mapper=synthetic_mapper(large),
            mapper_digest="d" * 64,
        )
    metadata = residual_metadata(large)
    metadata["training_config"]["source_layers"] = 32
    with pytest.raises(ValueError, match="training campaign geometry"):
        latency.validate_residual_metadata(
            metadata,
            profile=large,
            mapper=synthetic_mapper(large),
            mapper_digest="d" * 64,
        )


def test_residual_and_explicit_mapper_hashes_fail_closed(tmp_path) -> None:
    mapper = tmp_path / "mapper.safetensors"
    residual = tmp_path / "checkpoint.pt"
    mapper.write_bytes(b"mapper")
    residual.write_bytes(b"residual")
    mapper_sha = hashlib.sha256(b"mapper").hexdigest()
    residual_sha = hashlib.sha256(b"residual").hexdigest()
    assert latency.validate_mapper_file_hash(mapper, "70b-to-8b", mapper_sha)
    assert latency.validate_residual_file_hash(residual, residual_sha)
    with pytest.raises(ValueError, match="locked candidate hash"):
        latency.validate_mapper_file_hash(mapper, "70b-to-8b", "0" * 64)
    with pytest.raises(ValueError, match="locked candidate hash"):
        latency.validate_residual_file_hash(residual, "0" * 64)


def test_8b_to_1b_packed_mapper_uses_target_not_source_head_width(monkeypatch) -> None:
    @dataclass(frozen=True)
    class Layer:
        head_dim: int

    @dataclass(frozen=True)
    class Packed:
        layer_maps: tuple[Layer, ...]

    monkeypatch.setattr(
        latency,
        "pack_linear_mapper",
        lambda *_args, **_kwargs: Packed((Layer(128), Layer(128))),
    )
    torch = SimpleNamespace(bfloat16="bf16")
    packed = latency.pack_profile_mapper(
        object(), latency.PROFILES["8b-to-1b"], torch=torch
    )
    assert [layer.head_dim for layer in packed.layer_maps] == [64, 64]


def test_transfer_static_contract_times_residual_without_changing_arm_names() -> None:
    source = inspect.getsource(latency._transfer_trial)
    assert "_apply_residual" in source
    assert 'phases["learned_residual_correction"]' in source
    assert 'arm="transfer"' in source
    assert latency.ARMS == ("native_small", "transfer", "native_large")
    assert latency.LATENCY_RESIDUAL_PROFILE_SCHEMA == (
        "ultravox-latency-residual-profiles/v1"
    )


def test_residual_campaign_mismatch_fails_before_gpu_or_audio_access(
    tmp_path, monkeypatch
) -> None:
    mapper_path = tmp_path / "mapper.safetensors"
    residual_path = tmp_path / "checkpoint.pt"
    mapper_path.write_bytes(b"mapper")
    residual_path.write_bytes(b"residual")
    args = latency.parse_args(
        [
            "--audio-file",
            str(tmp_path / "must-not-open.wav"),
            "--mapper",
            str(mapper_path),
            "--mapper-sha256",
            hashlib.sha256(b"mapper").hexdigest(),
            "--residual",
            str(residual_path),
            "--residual-sha256",
            hashlib.sha256(b"residual").hexdigest(),
            "--output",
            str(tmp_path / "output.json"),
        ]
    )
    profile = latency.PROFILES["70b-to-8b"]
    monkeypatch.setattr(latency, "load_mapper_artifact", lambda *_args, **_kwargs: synthetic_mapper(profile))
    monkeypatch.setattr(
        latency,
        "load_validated_residual",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            ValueError("residual checkpoint training campaign geometry mismatch")
        ),
    )
    gpu_or_data_touched = False

    def forbidden(*_args, **_kwargs):
        nonlocal gpu_or_data_touched
        gpu_or_data_touched = True
        raise AssertionError("GPU or data path must not be reached")

    monkeypatch.setattr(latency, "validate_gpu_contract", forbidden)
    monkeypatch.setattr(latency, "_load_audio", forbidden)
    with pytest.raises(ValueError, match="campaign geometry mismatch"):
        latency.run(args)
    assert not gpu_or_data_touched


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
