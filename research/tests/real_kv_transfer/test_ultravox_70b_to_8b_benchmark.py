from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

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
    for override in (("--source-device", "cuda:1"), ("--target-device", "cuda:0"),
                     ("--max-new-tokens", "127")):
        with pytest.raises(SystemExit):
            parse_args([*common(tmp_path), *override])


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
