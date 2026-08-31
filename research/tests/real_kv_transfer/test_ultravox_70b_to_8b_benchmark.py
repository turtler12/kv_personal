from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from router.research.real_kv_transfer.mapper import (
    LinearHeadMap,
    TargetLayerMap,
    TransferMapArtifact,
    pack_linear_mapper,
)
from router.research.real_kv_transfer.ultravox_70b_to_8b_benchmark import (
    SOURCE_MODEL,
    SOURCE_REVISION,
    TARGET_MODEL,
    TARGET_REVISION,
    parse_args,
    selected_cache_to_device,
    validate_mapper,
)


def common(tmp_path: Path) -> list[str]:
    return ["--audio-file", str(tmp_path / "a.wav"), "--mapper", str(tmp_path / "m.safetensors"),
            "--output", str(tmp_path / "out.json")]


def test_public_cli_pins_models_devices_precisions_and_128_tokens(tmp_path: Path) -> None:
    args = parse_args(common(tmp_path))
    assert (args.source_model, args.source_revision) == (SOURCE_MODEL, SOURCE_REVISION)
    assert (args.target_model, args.target_revision) == (TARGET_MODEL, TARGET_REVISION)
    assert (args.source_device, args.target_device) == ("cuda:0", "cuda:1")
    assert args.max_new_tokens == 128
    assert args.selected_transfer_mode == "per-tensor"
    for override in (("--source-device", "cuda:1"), ("--target-device", "cuda:0"),
                     ("--max-new-tokens", "127")):
        with pytest.raises(SystemExit):
            parse_args([*common(tmp_path), *override])


def test_batched_selected_transfer_is_explicit_opt_in(tmp_path: Path) -> None:
    args = parse_args([*common(tmp_path), "--selected-transfer-mode", "batched"])

    assert args.selected_transfer_mode == "batched"


def test_final_indices_are_blocked_unless_explicit(tmp_path: Path) -> None:
    base = ["--dataset-parquet", str(tmp_path / "d.parquet"), "--mapper", str(tmp_path / "m"),
            "--output", str(tmp_path / "o")]
    for index in (384, 420, 454):
        with pytest.raises(SystemExit):
            parse_args([*base, "--dataset-index", str(index)])
    assert parse_args([*base, "--dataset-index", "384", "--allow-final-split"]).allow_final_split
    assert parse_args([*base, "--dataset-index", "383"]).dataset_index == 383


def test_mapper_pin_geometry_and_selected_layers_are_fail_closed(tmp_path: Path) -> None:
    args = parse_args(common(tmp_path))
    layers = tuple(SimpleNamespace(source_layers=(i, i + 1)) for i in range(32))
    mapper = SimpleNamespace(source_revision=SOURCE_REVISION, target_revision=TARGET_REVISION,
                             layer_maps=layers, source_kv_heads=8, head_dim=128)
    selected = validate_mapper(mapper, args)
    assert selected == tuple(range(33))
    mapper.target_revision = "wrong"
    with pytest.raises(ValueError, match="pin mismatch"):
        validate_mapper(mapper, args)


def test_runtime_source_declares_nf4_and_safe_packed_mapper() -> None:
    source = Path("research/router/research/real_kv_transfer/ultravox_70b_to_8b_benchmark.py").read_text()
    assert 'bnb_4bit_quant_type="nf4"' in source
    assert "bnb_4bit_use_double_quant=True" in source
    assert "pack_linear_mapper" in source and "packed.map" in source
    assert "selected_cache_to_device" in source
    assert 'phases["target_boundary_decode"]' in source


def test_selected_cache_transfer_does_not_touch_unselected_layers() -> None:
    class Tensor:
        def __init__(self) -> None:
            self.moves = 0

        def to(self, **kwargs):
            assert kwargs == {"device": "cuda:1", "dtype": "bf16"}
            self.moves += 1
            return self

    tensors = [Tensor() for _ in range(6)]
    cache = tuple((tensors[i], tensors[i + 1]) for i in range(0, 6, 2))
    transferred = selected_cache_to_device(cache, (1,), device="cuda:1", dtype="bf16")
    assert transferred[0].keys is None and transferred[2].keys is None
    assert tensors[2].moves == tensors[3].moves == 1
    assert sum(t.moves for t in tensors) == 2


@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
def test_batched_selected_cache_transfer_is_bitwise_equal_on_cpu(dtype: torch.dtype) -> None:
    generator = torch.Generator().manual_seed(987)
    cache = tuple(
        (
            torch.randn((2, 3, 5, 7), generator=generator),
            torch.randn((2, 3, 5, 7), generator=generator),
        )
        for _ in range(6)
    )
    # Exercise unsorted and duplicate input while preserving the historical
    # original-cache ordering of the returned layers.
    selected = (4, 1, 4)

    reference = selected_cache_to_device(
        cache, selected, device="cpu", dtype=dtype
    )
    candidate = selected_cache_to_device(
        cache, selected, device="cpu", dtype=dtype, mode="batched"
    )

    assert len(candidate) == len(reference) == 6
    for index, (expected, actual) in enumerate(zip(reference, candidate, strict=True)):
        if index not in {1, 4}:
            assert expected.keys is expected.values is None
            assert actual.keys is actual.values is None
            continue
        assert actual.keys.dtype == actual.values.dtype == dtype
        assert torch.equal(actual.keys, expected.keys)
        assert torch.equal(actual.values, expected.values)


def test_batched_selected_cache_transfer_handles_empty_selection() -> None:
    cache = ((torch.ones(1, 1, 2, 3), torch.zeros(1, 1, 2, 3)),)

    transferred = selected_cache_to_device(
        cache, (), device="cpu", dtype=torch.float32, mode="batched"
    )

    assert len(transferred) == 1
    assert transferred[0].keys is transferred[0].values is None


def test_batched_selected_cache_transfer_fails_closed() -> None:
    cache = ((torch.ones(1, 1, 2, 3), torch.zeros(1, 1, 2, 3)),)
    with pytest.raises(ValueError, match="unknown selected cache transfer mode"):
        selected_cache_to_device(
            cache, (0,), device="cpu", dtype=torch.float32, mode="typo"  # type: ignore[arg-type]
        )

    class TensorLike:
        shape = (1, 1, 2, 3)

    with pytest.raises(TypeError, match="requires torch tensors"):
        selected_cache_to_device(
            ((TensorLike(), TensorLike()),),
            (0,),
            device="cpu",
            dtype=torch.float32,
            mode="batched",
        )


def test_batched_selected_cache_transfer_rejects_incompatible_shapes() -> None:
    cache = (
        (torch.ones(1, 1, 2, 3), torch.zeros(1, 1, 2, 3)),
        (torch.ones(1, 1, 3, 3), torch.zeros(1, 1, 3, 3)),
    )

    with pytest.raises(RuntimeError, match="stack expects each tensor to be equal size"):
        selected_cache_to_device(
            cache,
            (0, 1),
            device="cpu",
            dtype=torch.float32,
            mode="batched",
        )


def test_batched_transfer_preserves_packed_centered_mapped_cache_bits() -> None:
    generator = torch.Generator().manual_seed(321)
    cache = tuple(
        (
            torch.randn((1, 1, 5, 2), generator=generator, dtype=torch.bfloat16),
            torch.randn((1, 1, 5, 2), generator=generator, dtype=torch.bfloat16),
        )
        for _ in range(4)
    )
    selected = (0, 3)

    def head_map(kind: str) -> LinearHeadMap:
        return LinearHeadMap(
            weights=torch.randn(
                (4, 2), generator=generator, dtype=torch.bfloat16
            ),
            x_mean=torch.randn((4,), generator=generator, dtype=torch.bfloat16),
            y_mean=torch.randn((2,), generator=generator, dtype=torch.bfloat16),
            source_layers=selected,
            target_layer=0,
            target_head=0,
            kind=kind,  # type: ignore[arg-type]
        )

    artifact = TransferMapArtifact(
        source_model_id="source",
        source_revision="source-revision",
        target_model_id="target",
        target_revision="target-revision",
        layer_maps=(
            TargetLayerMap(
                target_layer=0,
                source_layers=selected,
                key_maps=(head_map("key"),),
                value_maps=(head_map("value"),),
            ),
        ),
        source_kv_heads=1,
        head_dim=2,
    )
    mapper = pack_linear_mapper(artifact, device="cpu", dtype=torch.bfloat16)
    positions = torch.arange(5)

    historical = mapper.map(
        selected_cache_to_device(
            cache, selected, device="cpu", dtype=torch.bfloat16
        ),
        positions=positions,
    )
    batched = mapper.map(
        selected_cache_to_device(
            cache,
            selected,
            device="cpu",
            dtype=torch.bfloat16,
            mode="batched",
        ),
        positions=positions,
    )

    assert len(historical) == len(batched) == 1
    assert torch.equal(historical[0].keys, batched[0].keys)
    assert torch.equal(historical[0].values, batched[0].values)
