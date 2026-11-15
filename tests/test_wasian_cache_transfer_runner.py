from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

import experiments.wasian_cache_transfer as wasian_cache_transfer
from experiments.wasian_cache_transfer.runner import (
    ExperimentConfig,
    build_parser,
    read_slot_map_digest,
    receiver_arm_sequence,
    run_experiment,
    validate_inputs,
)


def test_package_exports_runner_api_lazily() -> None:
    assert wasian_cache_transfer.ExperimentConfig is ExperimentConfig
    assert wasian_cache_transfer.run_experiment is run_experiment


def _slotmap(path: Path, digest: str = "0123456789abcdef") -> Path:
    metadata = {
        "format": "kvt-slotmap-v1",
        "digest": digest,
        "artifact_json": json.dumps({"layers": []}),
    }
    header = json.dumps({"__metadata__": metadata}).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header)
    return path


def _config(tmp_path: Path, *, digest: str = "0123456789abcdef") -> ExperimentConfig:
    configs = tmp_path / "generic" / "configs"
    (configs / "models").mkdir(parents=True)
    (configs.parent / "kvt").mkdir()
    (configs / "models" / "qwen3.5-4b.toml").write_text("name = 'fixture'\n")
    (configs / "models" / "qwen3.8-27b.toml").write_text("name = 'target'\n")
    target = tmp_path / "target"
    target.mkdir()
    (target / "config.json").write_text("{}")
    (target / "model.safetensors").write_bytes(b"weights")
    slot_map = _slotmap(tmp_path / "map.safetensors")
    return ExperimentConfig(
        source_model="qwen3.5-4b",
        config_root=configs,
        target_model=target,
        target_revision="immutable-revision-123",
        slot_map=slot_map,
        expected_digest=digest,
    )


def test_read_slot_map_digest_reads_metadata_without_torch(tmp_path: Path) -> None:
    path = _slotmap(tmp_path / "map.safetensors", "feedfacecafebeef")
    assert read_slot_map_digest(path) == "feedfacecafebeef"


def test_validate_inputs_accepts_complete_local_fixture(tmp_path: Path) -> None:
    result = validate_inputs(_config(tmp_path))
    assert result["slot_map_digest"] == "0123456789abcdef"
    assert len(result["slot_map_sha256"]) == 64


def test_validate_inputs_accepts_pinned_local_source(tmp_path: Path) -> None:
    config = _config(tmp_path)
    source = tmp_path / "source"
    source.mkdir()
    (source / "config.json").write_text("{}")
    (source / "model.safetensors").write_bytes(b"weights")
    config = ExperimentConfig(
        **{
            **config.__dict__,
            "source_model_path": source,
            "source_revision": "source-revision-123",
        }
    )
    assert validate_inputs(config)["slot_map_digest"] == "0123456789abcdef"


def test_local_source_requires_path_and_revision_together(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config = ExperimentConfig(**{**config.__dict__, "source_model_path": tmp_path / "source"})
    with pytest.raises(ValueError, match="provided together"):
        validate_inputs(config)


def test_digest_mismatch_stops_before_generic_kvt_install(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = _config(tmp_path, digest="wrong-digest")
    installed = False

    def unexpected_install(_: Path) -> None:
        nonlocal installed
        installed = True

    monkeypatch.setattr("experiments.wasian_cache_transfer.runner._install_generic_kvt", unexpected_install)
    with pytest.raises(ValueError, match="digest"):
        run_experiment(config)
    assert not installed


@pytest.mark.parametrize("missing", ["config", "weights", "map"])
def test_missing_files_fail_in_preflight(tmp_path: Path, missing: str) -> None:
    config = _config(tmp_path)
    if missing == "config":
        (config.target_model / "config.json").unlink()
    elif missing == "weights":
        (config.target_model / "model.safetensors").unlink()
    else:
        config.slot_map.unlink()
    with pytest.raises(ValueError):
        validate_inputs(config)


def test_cli_collects_repeated_prompts_and_separate_devices(tmp_path: Path) -> None:
    args = build_parser().parse_args([
        "--config-root", str(tmp_path / "configs"),
        "--target-model", str(tmp_path / "target"),
        "--target-revision", "revision-123456789",
        "--slot-map", str(tmp_path / "map.safetensors"),
        "--expected-digest", "abc",
        "--source-device", "cuda:2",
        "--receiver-device", "cuda:5",
        "--source-model-path", str(tmp_path / "source"),
        "--source-revision", "source-revision-123",
        "--prompt", "one",
        "--prompt", "two",
        "--max-new-tokens", "3",
        "--source-native",
        "--receiver-arm-order", "alternate",
    ])
    assert args.prompts == ["one", "two"]
    assert args.source_device == "cuda:2"
    assert args.receiver_device == "cuda:5"
    assert args.source_model_path == tmp_path / "source"
    assert args.source_revision == "source-revision-123"
    assert args.max_new_tokens == 3
    assert args.source_native is True
    assert args.receiver_arm_order == "alternate"


def test_new_generation_options_preserve_defaults(tmp_path: Path) -> None:
    args = build_parser().parse_args([
        "--config-root", str(tmp_path / "configs"),
        "--target-model", str(tmp_path / "target"),
        "--target-revision", "revision-123456789",
        "--slot-map", str(tmp_path / "map.safetensors"),
        "--expected-digest", "abc",
    ])
    assert args.source_native is False
    assert args.receiver_arm_order == "native-first"
    config = ExperimentConfig(
        source_model=args.source_model,
        config_root=args.config_root,
        target_model=args.target_model,
        target_revision=args.target_revision,
        slot_map=args.slot_map,
        expected_digest=args.expected_digest,
    )
    assert config.source_native is False
    assert config.receiver_arm_order == "native-first"


@pytest.mark.parametrize(
    ("order", "prompt_index", "expected"),
    [
        ("native-first", 0, ("native", "mapped")),
        ("native-first", 1, ("native", "mapped")),
        ("mapped-first", 0, ("mapped", "native")),
        ("alternate", 0, ("native", "mapped")),
        ("alternate", 1, ("mapped", "native")),
        ("alternate", 2, ("native", "mapped")),
    ],
)
def test_receiver_arm_sequence(
    order: str, prompt_index: int, expected: tuple[str, str]
) -> None:
    assert receiver_arm_sequence(order, prompt_index) == expected


def test_receiver_arm_sequence_rejects_unknown_order() -> None:
    with pytest.raises(ValueError, match="unknown receiver arm order"):
        receiver_arm_sequence("random", 0)


def test_validate_inputs_rejects_unknown_receiver_order(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config = ExperimentConfig(**{**config.__dict__, "receiver_arm_order": "random"})
    with pytest.raises(ValueError, match="unknown receiver arm order"):
        validate_inputs(config)


def test_prompts_v1_is_balanced_and_well_formed() -> None:
    path = Path("experiments/wasian_cache_transfer/prompts_v1.json")
    prompts = json.loads(path.read_text())
    assert len(prompts) == 30
    assert len({item["id"] for item in prompts}) == 30
    assert all(set(item) == {"id", "category", "language", "prompt"} for item in prompts)
    counts: dict[str, int] = {}
    for item in prompts:
        counts[item["category"]] = counts.get(item["category"], 0) + 1
        assert item["prompt"].strip()
    assert counts == {
        "english": 5,
        "chinese": 5,
        "bilingual-cultural": 5,
        "reasoning-code": 5,
        "refusal-political-sensitivity": 4,
        "china-us-political": 6,
    }
