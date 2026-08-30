from __future__ import annotations

from pathlib import Path

import pytest

from router.research.real_kv_transfer import ultravox_70b_to_8b_quality as subject


def _argv(tmp_path: Path) -> list[str]:
    dataset = tmp_path / "data.parquet"
    mapper = tmp_path / "mapper.safetensors"
    dataset.write_bytes(b"data")
    mapper.write_bytes(b"mapper")
    return [
        "--dataset-parquet",
        str(dataset),
        "--mapper",
        str(mapper),
        "--output",
        str(tmp_path / "quality.json"),
    ]


def test_quality_cli_defaults_to_development_validation_split(tmp_path: Path) -> None:
    args = subject.parse_args(_argv(tmp_path))
    assert (args.start_index, args.end_index) == (320, 383)
    assert args.source_quantization == "nf4"
    assert (args.source_device, args.target_device) == ("cuda:0", "cuda:1")


def test_quality_cli_seals_final_split(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        subject.parse_args(_argv(tmp_path) + ["--start-index", "383", "--end-index", "384"])

    args = subject.parse_args(
        _argv(tmp_path)
        + ["--start-index", "384", "--end-index", "454", "--allow-final-split"]
    )
    assert args.allow_final_split is True


def test_quality_cli_rejects_invalid_ranges(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        subject.parse_args(_argv(tmp_path) + ["--start-index", "10", "--end-index", "9"])
