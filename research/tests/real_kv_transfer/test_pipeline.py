"""Tests for fail-fast ordering in the real-checkpoint pipeline."""

# pyright: reportPrivateUsage=false

from __future__ import annotations

from pathlib import Path

import pytest
import router.research.real_kv_transfer.pipeline as pipeline_module
from router.research.real_kv_transfer.artifacts import write_artifact_json
from router.research.real_kv_transfer.config import load_config
from router.research.real_kv_transfer.pipeline import (
    PipelineError,
    RealKvTransferPipeline,
    _benchmark_cache_shard_write,
    _decode_boundary,
    _environment_metadata,
    _expected_qwen3_kv_head_count,
    _expected_qwen3_layer_count,
    _expected_qwen3_positional_config,
)


def test_smoke_requires_doctor_and_stage0_before_any_download(tmp_path: Path) -> None:
    pipeline = RealKvTransferPipeline(
        load_config(Path("configs/kv-transfer/qwen3-0p6b-to-1p7b.yaml")),
        tmp_path / "run",
    )

    with pytest.raises(PipelineError, match=r"doctor.*has not run"):
        pipeline.smoke()

    write_artifact_json(
        pipeline.run_dir / "stages" / "doctor.json",
        {"stage": "doctor", "passed": True, "metrics": {}, "errors": []},
    )
    with pytest.raises(PipelineError, match=r"stage0.*has not run"):
        pipeline.smoke()


def test_supported_qwen3_checkpoints_use_their_real_decoder_depths() -> None:
    assert _expected_qwen3_layer_count("Qwen/Qwen3-0.6B") == 28
    assert _expected_qwen3_layer_count("Qwen/Qwen3-1.7B") == 28
    assert _expected_qwen3_layer_count("Qwen/Qwen3-4B") == 36
    assert _expected_qwen3_layer_count("Qwen/Qwen3-14B") == 40
    assert _expected_qwen3_layer_count("Qwen/Qwen3-4B-Instruct-2507") == 36
    assert _expected_qwen3_layer_count("Qwen/Qwen3-4B-Thinking-2507") == 36
    assert _expected_qwen3_layer_count("Qwen/Qwen3-30B-A3B-Instruct-2507") == 48
    assert _expected_qwen3_layer_count("Qwen/Qwen3-30B-A3B-Thinking-2507") == 48
    with pytest.raises(PipelineError, match="unsupported checkpoint"):
        _expected_qwen3_layer_count("Qwen/Qwen3-unknown")


def test_supported_qwen3_checkpoints_pin_real_kv_head_counts() -> None:
    assert _expected_qwen3_kv_head_count("Qwen/Qwen3-0.6B") == 8
    assert _expected_qwen3_kv_head_count("Qwen/Qwen3-14B") == 8
    assert _expected_qwen3_kv_head_count("Qwen/Qwen3-4B-Instruct-2507") == 8
    assert _expected_qwen3_kv_head_count("Qwen/Qwen3-30B-A3B-Instruct-2507") == 4
    assert _expected_qwen3_kv_head_count("Qwen/Qwen3-30B-A3B-Thinking-2507") == 4
    with pytest.raises(PipelineError, match="unsupported checkpoint"):
        _expected_qwen3_kv_head_count("Qwen/Qwen3-unknown")


def test_supported_qwen3_checkpoints_pin_real_positional_geometry() -> None:
    assert _expected_qwen3_positional_config("Qwen/Qwen3-4B") == (
        1_000_000.0,
        40_960,
    )
    assert _expected_qwen3_positional_config("Qwen/Qwen3-14B") == (
        1_000_000.0,
        40_960,
    )
    expected_2507 = (5_000_000.0, 262_144)
    assert _expected_qwen3_positional_config("Qwen/Qwen3-4B-Instruct-2507") == expected_2507
    assert _expected_qwen3_positional_config("Qwen/Qwen3-4B-Thinking-2507") == expected_2507
    expected_30b_2507 = (10_000_000.0, 262_144)
    assert _expected_qwen3_positional_config("Qwen/Qwen3-30B-A3B-Instruct-2507") == expected_30b_2507
    assert _expected_qwen3_positional_config("Qwen/Qwen3-30B-A3B-Thinking-2507") == expected_30b_2507
    with pytest.raises(PipelineError, match="unsupported checkpoint"):
        _expected_qwen3_positional_config("Qwen/Qwen3-unknown")


def test_supported_llama_minitron_pair_pins_cache_and_rope_geometry() -> None:
    models = (
        "NousResearch/Meta-Llama-3.1-8B",
        "nvidia/Llama-3.1-Minitron-4B-Width-Base",
    )
    for model_id in models:
        assert _expected_qwen3_layer_count(model_id) == 32
        assert _expected_qwen3_kv_head_count(model_id) == 8
        assert _expected_qwen3_positional_config(model_id) == (500_000.0, 131_072)


def test_supported_llama_8b_to_70b_pair_pins_cache_and_rope_geometry() -> None:
    assert _expected_qwen3_layer_count("NousResearch/Meta-Llama-3.1-8B-Instruct") == 32
    assert _expected_qwen3_layer_count("mlx-community/Llama-3.3-70B-Instruct-bf16") == 80
    for model_id in (
        "NousResearch/Meta-Llama-3.1-8B-Instruct",
        "mlx-community/Llama-3.3-70B-Instruct-bf16",
    ):
        assert _expected_qwen3_kv_head_count(model_id) == 8
        assert _expected_qwen3_positional_config(model_id) == (500_000.0, 131_072)


@pytest.mark.parametrize(
    ("config_name", "source_id", "target_id"),
    (
        (
            "llama31-minitron-4b-width-to-llama31-8b.yaml",
            "nvidia/Llama-3.1-Minitron-4B-Width-Base",
            "NousResearch/Meta-Llama-3.1-8B",
        ),
        (
            "llama31-8b-to-minitron-4b-width.yaml",
            "NousResearch/Meta-Llama-3.1-8B",
            "nvidia/Llama-3.1-Minitron-4B-Width-Base",
        ),
    ),
)
def test_llama_minitron_configs_are_pinned_and_bounded(
    config_name: str, source_id: str, target_id: str
) -> None:
    config = load_config(Path("configs/kv-transfer") / config_name)

    assert config.source.model_id == source_id
    assert config.target.model_id == target_id
    assert len(config.source.revision) == 40
    assert len(config.target.revision) == 40
    assert config.transfer.k_candidates == (1, 2, 4)
    assert config.counts.train_prompts == 64
    assert config.data is not None
    assert config.data.selection_prompts == 8
    assert config.data.calibration_sequence_length == 256
    assert config.runtime is not None
    assert config.runtime.local_files_only is True


def test_offline_config_tokenizer_loading_uses_resolved_snapshot(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    transformers = pytest.importorskip("transformers")
    config = load_config(
        Path("configs/kv-transfer/llama31-minitron-4b-width-to-llama31-8b.yaml")
    )
    pipeline = RealKvTransferPipeline(config, tmp_path / "run")
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    monkeypatch.setattr(pipeline, "_snapshot", lambda pin: snapshot)
    calls: list[tuple[str, Path, dict[str, object]]] = []

    def fake_config(path: Path, **kwargs: object) -> object:
        calls.append(("config", path, kwargs))
        return object()

    def fake_tokenizer(path: Path, **kwargs: object) -> object:
        calls.append(("tokenizer", path, kwargs))
        return object()

    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", fake_config)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", fake_tokenizer)

    pipeline._load_config_tokenizer(config.source)

    assert [call[0] for call in calls] == ["config", "tokenizer"]
    assert all(call[1] == snapshot for call in calls)
    assert all(call[2]["local_files_only"] is True for call in calls)


def test_qwen3_30b_small_control_config_is_pinned_and_bounded() -> None:
    config = load_config(
        Path("configs/kv-transfer/qwen3-30b-a3b-instruct-2507-to-thinking-2507-small.yaml")
    )

    assert config.source.model_id == "Qwen/Qwen3-30B-A3B-Instruct-2507"
    assert config.source.revision == "0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe"
    assert config.target.model_id == "Qwen/Qwen3-30B-A3B-Thinking-2507"
    assert config.target.revision == "144afc2f379b542fdd4e85a1fcd5e1f79112d95d"
    assert config.counts.train_prompts == 32
    assert config.data.selection_prompts == 4
    assert config.data.calibration_sequence_length == 256
    assert config.transfer.capture_stride == 4
    assert config.transfer.k_candidates == (1,)
    assert config.transfer.lambda_ == 1.0
    assert config.transfer.solve_dtype == "float64"
    assert config.transfer.standardize is True
    assert config.runtime.dtype == "bfloat16"
    assert config.runtime.attention_implementation == "sdpa"
    assert config.runtime.local_files_only is True


def test_environment_metadata_resolves_git_from_module_checkout(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    calls: list[tuple[tuple[str, ...], dict[str, object]]] = []

    class CompletedProcess:
        stdout = "abc123\n"

    def fake_run(command: tuple[str, ...], **kwargs: object) -> CompletedProcess:
        calls.append((command, kwargs))
        return CompletedProcess()

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(pipeline_module.subprocess, "run", fake_run)

    metadata = _environment_metadata()

    assert metadata["git_revision"] == "abc123"
    assert calls == [
        (
            ("git", "rev-parse", "HEAD"),
            {
                "check": True,
                "capture_output": True,
                "cwd": Path(pipeline_module.__file__).resolve().parent,
                "text": True,
                "timeout": 10,
            },
        )
    ]


def test_pipeline_accepts_legacy_manifest_with_implicit_float32_solve(
    tmp_path: Path,
) -> None:
    config = load_config(Path("configs/kv-transfer/qwen3-0p6b-to-1p7b.yaml"))
    legacy_config = config.to_dict()
    legacy_config["transfer"].pop("solve_dtype")
    run_dir = tmp_path / "legacy-run"
    manifest_path = run_dir / "run_manifest.json"
    write_artifact_json(manifest_path, {"config": legacy_config, "environment": {}})
    manifest_before = manifest_path.read_bytes()

    RealKvTransferPipeline(config, run_dir)

    assert manifest_path.read_bytes() == manifest_before


def test_pipeline_accepts_legacy_manifest_with_implicit_zero_wikitext_offset(
    tmp_path: Path,
) -> None:
    config = load_config(Path("configs/kv-transfer/qwen3-0p6b-to-1p7b.yaml"))
    legacy_config = config.to_dict()
    legacy_config["data"].pop("wikitext_chunk_offset")
    run_dir = tmp_path / "legacy-run"
    manifest_path = run_dir / "run_manifest.json"
    write_artifact_json(manifest_path, {"config": legacy_config, "environment": {}})
    manifest_before = manifest_path.read_bytes()

    RealKvTransferPipeline(config, run_dir)

    assert manifest_path.read_bytes() == manifest_before


def test_pipeline_rejects_legacy_manifest_with_material_wikitext_offset_change(
    tmp_path: Path,
) -> None:
    config_path = Path("configs/kv-transfer/qwen3-0p6b-to-1p7b.yaml")
    zero_offset_config = load_config(config_path)
    legacy_config = zero_offset_config.to_dict()
    legacy_config["data"].pop("wikitext_chunk_offset")
    run_dir = tmp_path / "legacy-run"
    write_artifact_json(run_dir / "run_manifest.json", {"config": legacy_config, "environment": {}})
    nonzero_path = tmp_path / "nonzero-offset.yaml"
    nonzero_path.write_text(
        config_path.read_text(encoding="utf-8").replace(
            "wikitext_prefix_length: 1024",
            "wikitext_prefix_length: 1024\n  wikitext_chunk_offset: 1",
        ),
        encoding="utf-8",
    )

    with pytest.raises(PipelineError, match="different config"):
        RealKvTransferPipeline(load_config(nonzero_path), run_dir)


def test_pipeline_rejects_legacy_manifest_when_solve_dtype_materially_changes(
    tmp_path: Path,
) -> None:
    config_path = Path("configs/kv-transfer/qwen3-0p6b-to-1p7b.yaml")
    float32_config = load_config(config_path)
    legacy_config = float32_config.to_dict()
    legacy_config["transfer"].pop("solve_dtype")
    run_dir = tmp_path / "legacy-run"
    write_artifact_json(run_dir / "run_manifest.json", {"config": legacy_config, "environment": {}})
    float64_path = tmp_path / "float64.yaml"
    float64_path.write_text(
        config_path.read_text(encoding="utf-8").replace(
            "capture_stride: 4", "capture_stride: 4\n  solve_dtype: float64"
        ),
        encoding="utf-8",
    )

    with pytest.raises(PipelineError, match="different config"):
        RealKvTransferPipeline(load_config(float64_path), run_dir)


def test_smoke_shard_benchmark_writes_a_measured_safetensor(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    cache = (
        (
            torch.zeros((1, 2, 4, 8), dtype=torch.float32),
            torch.ones((1, 2, 4, 8), dtype=torch.float32),
        ),
    )
    path = tmp_path / "smoke" / "source-prefix.safetensors"

    result = _benchmark_cache_shard_write(cache, path)

    assert path.is_file()
    assert result["path"] == str(path)
    assert result["size_bytes"] == path.stat().st_size
    assert result["elapsed_seconds"] > 0
    assert result["write_mib_per_second"] > 0


def test_decode_boundary_moves_loaded_cache_to_boundary_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")

    class DeviceSpy:
        shape = (1, 2, 3, 4)

        def __init__(self) -> None:
            self.devices: list[object] = []

        def to(self, *, device: object) -> DeviceSpy:
            self.devices.append(device)
            return self

    key = DeviceSpy()
    value = DeviceSpy()
    boundary = torch.tensor([[7]], dtype=torch.long)
    captured: dict[str, object] = {}

    def fake_create_dynamic_cache(cache: object) -> object:
        captured["cache"] = cache
        return cache

    class Model:
        def __call__(self, **kwargs: object) -> str:
            captured.update(kwargs)
            return "decoded"

    monkeypatch.setattr(
        "router.research.real_kv_transfer.pipeline.create_dynamic_cache",
        fake_create_dynamic_cache,
    )

    result = _decode_boundary(Model(), boundary, ((key, value),))

    assert result == "decoded"
    assert key.devices == [boundary.device]
    assert value.devices == [boundary.device]
    assert captured["cache"] == ((key, value),)
    assert torch.equal(captured["cache_position"], torch.tensor([3]))
