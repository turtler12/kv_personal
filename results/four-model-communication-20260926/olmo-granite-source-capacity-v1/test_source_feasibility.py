from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import pytest
import torch


HERE = Path(__file__).resolve().parent
STUDIES = HERE.parent


def load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


driver = load("source_feasibility_tested", HERE / "source_feasibility.py")
architectures = load(
    "mesh_architectures",
    STUDIES / "phi-granite-selected-layer-comparison-v1" / "admission-retry-v1"
    / "upload-v1" / "mesh_architectures.py",
)


class Rotary:
    def __call__(self, reference: torch.Tensor, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        del reference
        frequencies = torch.tensor([0.0, 0.25, 0.0, 0.25], device=positions.device)
        angles = positions.float().unsqueeze(-1) * frequencies
        return angles.cos(), angles.sin()


class FakeOlmo:
    def __init__(self) -> None:
        self.config = SimpleNamespace(
            model_type="olmo2", num_hidden_layers=2, num_attention_heads=2,
            num_key_value_heads=2, hidden_size=8, head_dim=4,
            max_position_embeddings=2048,
        )
        self.model = SimpleNamespace(rotary_emb=Rotary())
        self.dtype = torch.float32


def test_actual_olmo_cache_conversion_roundtrip_and_metrics() -> None:
    transformers = pytest.importorskip("transformers")
    model = FakeOlmo()
    cache = transformers.DynamicCache()
    generator = torch.Generator().manual_seed(4)
    original = []
    for layer in range(2):
        key = torch.randn((1, 2, 7, 4), generator=generator, dtype=torch.float32)
        value = torch.randn((1, 2, 7, 4), generator=generator, dtype=torch.float32)
        cache.update(key, value, layer)
        original.append((key, value))
    content = architectures.cache_to_content(cache, model)
    rebuilt = architectures.content_to_cache(content, model)
    rebuilt_pairs = architectures.cache_pairs(rebuilt)
    assert content.shape == (2, 7, 16)
    assert content.dtype == torch.float32
    metrics = driver.cache_roundtrip_metrics(tuple(original), rebuilt_pairs, torch)
    assert len(metrics["layers"]) == 2
    assert all(row["key_nrmse"] < 1e-6 for row in metrics["layers"])
    assert all(row["value_bit_identical"] for row in metrics["layers"])


def test_installed_olmo2_native_post_norm_cache_conversion() -> None:
    transformers = pytest.importorskip("transformers")
    config = transformers.Olmo2Config(
        vocab_size=100, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        max_position_embeddings=128,
    )
    model = transformers.Olmo2ForCausalLM(config).eval()
    with torch.no_grad():
        native = model(input_ids=torch.tensor([[1, 2, 3, 4]]), use_cache=True).past_key_values
    native_pairs = architectures.cache_pairs(native)
    assert all(key.dtype == torch.float32 and value.dtype == torch.float32
               for key, value in native_pairs)
    content = architectures.cache_to_content(native, model)
    rebuilt = architectures.content_to_cache(content, model)
    metrics = driver.cache_roundtrip_metrics(native_pairs, architectures.cache_pairs(rebuilt), torch)
    assert all(row["key_nrmse"] <= 1e-5 for row in metrics["layers"])
    assert all(row["value_bit_identical"] for row in metrics["layers"])
    roster = load(
        "roster_runtime_domain_test",
        STUDIES / "phi-granite-selected-layer-comparison-v1" / "admission-retry-v1"
        / "upload-v1" / "roster_runtime.py",
    )
    with pytest.raises(roster.RosterRuntimeError, match="not entirely FP32 on CUDA"):
        roster._validate_execution_domain(torch, model)


def test_roundtrip_metrics_reject_nonfinite_and_hostile_gate() -> None:
    key = torch.ones((1, 1, 3, 2), dtype=torch.float32)
    value = torch.zeros_like(key)
    changed = key.clone()
    changed[0, 0, 0, 0] += 0.1
    metrics = driver.cache_roundtrip_metrics(((key, value),), ((changed, value.clone()),), torch)
    row = {
        "roundtrip": metrics,
        "native_cached": {"kl_native_to_arm": 0.0, "nll_delta": 0.0, "argmax_matches": 64},
        "reconstructed_cached": {"kl_native_to_arm": 0.0, "nll_delta": 0.0, "argmax_matches": 64},
        "repeat_prefix": {"all_bit_identical": True},
        "repeat_full_logits_bit_identical": True,
    }
    gates = driver.evaluate_case_gates(row, {
        "roundtrip_key_nrmse_maximum": 1e-5,
        "roundtrip_key_maximum_absolute_error_to_reference_rms_maximum": 1e-4,
        "continuation_mean_kl_maximum": 1e-5,
        "continuation_absolute_mean_target_nll_delta_maximum": 1e-4,
        "continuation_argmax_matches": 64,
    })
    assert gates == {"roundtrip": False, "continuation": True,
                     "repeat_prefix": True, "repeat_full": True}
    bad = key.clone()
    bad[0, 0, 0, 0] = float("nan")
    with pytest.raises(driver.SourceFeasibilityError, match="finite FP32"):
        driver.cache_roundtrip_metrics(((key, value),), ((bad, value),), torch)


def test_zero_reference_requires_exact_reconstruction() -> None:
    key = torch.zeros((1, 1, 2, 2), dtype=torch.float32)
    value = torch.zeros_like(key)
    changed = key.clone()
    changed.reshape(-1)[0] = 1e-15
    metrics = driver.cache_roundtrip_metrics(((key, value),), ((changed, value),), torch)
    assert metrics["layers"][0]["zero_reference_exact"] is False
    assert metrics["layers"][0]["key_reference_rms"] == 0.0


def test_repeat_cache_detects_single_channel_mutation() -> None:
    key = torch.arange(8, dtype=torch.float32).reshape(1, 1, 4, 2)
    value = key.clone()
    changed = value.clone()
    changed.reshape(-1)[-1] += 1
    result = driver.repeat_cache_metrics(((key, value),), ((key.clone(), changed),), torch)
    assert result["all_bit_identical"] is False
    assert result["layers"] == [{"layer": 0, "key_bit_identical": True,
                                  "value_bit_identical": False}]


def test_cleanup_failure_preserves_primary_and_strict_zero_becomes_failure(tmp_path: Path) -> None:
    primary = RuntimeError("original measurement failure")
    roster = SimpleNamespace(_final_cleanup=lambda _torch, _runtime: {
        "allocated_bytes": 1, "reserved_bytes": 0, "strict_zero": False,
    })
    record, observed = driver.cleanup_preserving_primary(roster, object(), object(), tmp_path, primary)
    assert record is not None and record["strict_zero"] is False
    assert observed is primary
    second = tmp_path / "second"
    second.mkdir()
    _, strict_failure = driver.cleanup_preserving_primary(roster, object(), object(), second, None)
    assert isinstance(strict_failure, driver.SourceFeasibilityError)
    assert (second / "cleanup.json").is_file()


def test_boundary_selection_replays_frozen_2112_inventory() -> None:
    payload = json.loads((
        STUDIES / "phi-granite-selected-layer-comparison-v1" / "admission-retry-v1"
        / "upload-v1" / "cases-v1.json"
    ).read_text())
    selected = driver.select_boundary_cases(payload)
    assert [row["id"] for row in selected] == [row[0] for row in driver.EXPECTED_CASES]
    corrupted = dict(payload)
    corrupted["cases"] = list(payload["cases"])
    target = next(index for index, row in enumerate(corrupted["cases"])
                  if row["id"] == driver.EXPECTED_CASES[0][0])
    changed = dict(corrupted["cases"][target])
    changed_checks = dict(changed["render_checks"])
    changed_olmo = dict(changed_checks["olmo2"])
    changed_olmo["prefix_tokens"] = 500
    changed_checks["olmo2"] = changed_olmo
    changed["render_checks"] = changed_checks
    corrupted["cases"][target] = changed
    with pytest.raises(driver.SourceFeasibilityError, match="boundary selection changed"):
        driver.select_boundary_cases(corrupted)


def _file(path: Path, text: str = "x") -> dict[str, Any]:
    path.write_text(text)
    return driver.binding(path)


def config_fixture(tmp_path: Path) -> tuple[Path, dict[str, Any]]:
    records = {name: _file(tmp_path / f"{name}.py") for name in driver.HELPERS}
    installed = (STUDIES / "phi-granite-selected-layer-comparison-v1"
                 / "admission-retry-v1" / "upload-v1")
    records["roster_runtime"] = driver.binding(installed / "roster_runtime.py")
    records["resource_guard"] = driver.binding(installed / "resource_guard.py")
    launcher = _file(tmp_path / "launcher.py")
    data = driver.binding(installed / "cases-v1.json")
    manifest = driver.binding(installed / "roster-manifest-v1.json")
    plan = _file(tmp_path / "PLAN.md")
    source_binding = driver.binding(HERE / "source_feasibility.py")
    cases = []
    for case_id, bucket, boundary, prefix_tokens in driver.EXPECTED_CASES:
        cases.append({"case_id": case_id, "bucket": bucket, "boundary": boundary,
                      "prefix_tokens": prefix_tokens, "article_sha256": "a" * 64,
                      "target_ids_sha256": "b" * 64})
    config = {
        "schema": driver.CONFIG_SCHEMA, "worker_id": "h100", "seed": 2026100221,
        "helpers": records, "data": data, "manifest": manifest, "plan": plan,
        "code": {"driver": source_binding, "launcher": launcher},
        "cuda": {
            "device": "cuda:0", "gpu_uuid": "GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e",
            "protected_pid": 68068, "minimum_free_bytes": 50 << 30,
            "allocator_limit_bytes": 44 << 30, "process_ceiling_bytes": 43 << 30,
            "disk_reserve_bytes": 30 << 30, "minimum_host_available_bytes": 64 << 30,
            "process_rss_ceiling_bytes": 64 << 30,
        },
        "lock": {"path": "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock",
                 "device": 64769, "inode": 30718008},
        "output_root": "/home/ubuntu/model-mesh-20260926/olmo-granite-source-capacity-v1/attempt-v1",
        "timeout_seconds": 600, "cases": cases,
        "model": {
            "alias": "olmo2",
            "identity": "allenai/OLMo-2-1124-7B-Instruct@470b1fba1ae01581f270116362ee4aa1b97f4c84",
            "artifact_manifest_sha256": "450cd11eddc2eaf4285a0b89c58f5588bd348bef68ea0c53aef4c8f69e023400",
            "checkpoint_load_dtype": "float16", "execution_dtype": "float32", "attention": "eager",
        },
        "thresholds": {
            "roundtrip_key_nrmse_maximum": 1e-5,
            "roundtrip_key_maximum_absolute_error_to_reference_rms_maximum": 1e-4,
            "continuation_mean_kl_maximum": 1e-5,
            "continuation_absolute_mean_target_nll_delta_maximum": 1e-4,
            "continuation_argmax_matches": 64,
            "repeat_prefix_cache_bit_identical": True,
            "repeat_full_logits_bit_identical": True,
        },
        "projections": {"cohort_cases": 2112, "maximum_prefix_tokens": 1024,
                        "serialization_allowance": 1.10, "maximum_seconds": 21600,
                        "disk_reserve_bytes": 30 << 30},
        "flags": driver.FLAGS,
    }
    path = tmp_path / "protocol-h100-v1.json"
    path.write_text(json.dumps(config, sort_keys=True))
    return path, config


def test_config_is_fail_closed_and_worker_bound(tmp_path: Path) -> None:
    path, config = config_fixture(tmp_path)
    assert driver.validate_config(config, path, driver.sha256(path))["worker_id"] == "h100"
    hostile = dict(config, worker_id="gh200")
    path.write_text(json.dumps(hostile, sort_keys=True))
    with pytest.raises(driver.SourceFeasibilityError, match="seed or timeout"):
        driver.validate_config(hostile, path, driver.sha256(path))


def test_execution_environment_rejects_wrong_gpu_or_cublas(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, config = config_fixture(tmp_path)
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", config["cuda"]["gpu_uuid"])
    driver.validate_execution_environment(config)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-wrong")
    with pytest.raises(driver.SourceFeasibilityError, match="visible-device"):
        driver.validate_execution_environment(config)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", config["cuda"]["gpu_uuid"])
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":16:8")
    with pytest.raises(driver.SourceFeasibilityError, match="CUBLAS"):
        driver.validate_execution_environment(config)


def test_projection_uses_worst_observed_rate_and_conservative_bound() -> None:
    cases = []
    for index in range(2112):
        cases.append({"render_checks": {"olmo2": {"prefix_tokens": 100 + index % 2}}})
    measurements = [
        {"prefix_tokens": 100, "content_nbytes": 5000,
         "timing_seconds": {"capture": 1.0, "conversion": 1.0, "cpu_copy": 1.0}},
        {"prefix_tokens": 200, "content_nbytes": 10000,
         "timing_seconds": {"capture": 1.0, "conversion": 1.0, "cpu_copy": 2.0}},
    ]
    record = driver.projections(
        {"cases": cases}, measurements, 2.0, 1 << 50,
        {"projections": {"cohort_cases": 2112, "maximum_prefix_tokens": 1024,
                         "serialization_allowance": 1.1, "maximum_seconds": 21600,
                         "disk_reserve_bytes": 30 << 30}},
    )
    assert record["measured_bytes_per_token_maximum"] == 50.0
    assert record["measured_seconds_per_token_maximum"] == 0.03
    assert record["model_load_seconds"] == 2.0
    assert record["storage_gate_passed"] is True
    assert record["runtime_gate_passed"] is False
    hostile = [dict(measurements[0]), dict(measurements[1], content_nbytes=12000)]
    with pytest.raises(driver.SourceFeasibilityError, match="bytes per token differ"):
        driver.projections(
            {"cases": cases}, hostile, 2.0, 1 << 50,
            {"projections": {"cohort_cases": 2112, "maximum_prefix_tokens": 1024,
                             "serialization_allowance": 1.1, "maximum_seconds": 21600,
                             "disk_reserve_bytes": 30 << 30}},
        )
