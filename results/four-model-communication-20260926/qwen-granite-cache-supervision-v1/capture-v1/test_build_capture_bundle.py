import importlib.util
import json
from pathlib import Path
import sys

import pytest

P = Path(__file__).with_name("build_capture_bundle.py")
spec = importlib.util.spec_from_file_location("latent_capture_builder_tested", P)
assert spec and spec.loader
builder = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = builder
spec.loader.exec_module(builder)


def test_read_bound_rejects_symlink(tmp_path):
    real = tmp_path / "real.json"
    real.write_text("{}")
    link = tmp_path / "link.json"
    link.symlink_to(real)
    with pytest.raises(ValueError, match="regular"):
        builder.read_bound(link)


def test_inputs_fail_closed_before_feasibility_acceptance(monkeypatch, tmp_path):
    monkeypatch.setattr(builder, "STUDY", tmp_path)
    monkeypatch.setattr(builder, "FEASIBILITY", tmp_path / "feasibility-v1")
    with pytest.raises((FileNotFoundError, ValueError)):
        builder.inputs()


def feasibility_evidence() -> tuple[dict, dict, dict, dict, dict, dict]:
    config = {
        "path": "/config",
        "bytes": 1,
        "sha256": "d076b5458ab3405bc9a359aa62257442dcce85c325df8bf6887a64328a081c28",
    }
    result_binding = {"path": "/result", "bytes": 2, "sha256": "a" * 64}
    physical_binding = {"path": "/physical", "bytes": 3, "sha256": "b" * 64}
    acceptance = {
        "schema": "qwen-granite-cache-supervision-feasibility-independent-acceptance/v1",
        "verdict": "ACCEPT_VALID_CACHE_SUPERVISION_FEASIBILITY",
        "approved": True,
        "config_sha256": config["sha256"],
        "config": dict(config),
        "result": dict(result_binding),
        "physical_closure": dict(physical_binding),
        "probes": 2,
        "forward_backward_passes": 4,
        "optimizer_steps": 2,
        "strict_zero_cleanups": 2,
        **builder.FLAGS,
    }
    result = {
        "schema": "qwen-granite-cache-supervision-feasibility-result/v1",
        "config_sha256": config["sha256"],
        "probes": 2,
        "forward_backward_passes": 4,
        "optimizer_steps": 2,
        "endpoints_written": 0,
        "tensor_values_written": 0,
        "strict_zero_cleanups": 2,
        **builder.FLAGS,
    }
    physical = {
        "schema": "qwen-granite-cache-supervision-feasibility-objective-contract-v2-physical-closure/v1",
        "verdict": "PASS_CACHE_SUPERVISION_FEASIBILITY_OBJECTIVE_CONTRACT_V2_PHYSICAL_CLOSURE",
        "config_sha256": config["sha256"],
        "result": dict(result_binding),
        "prehash_metadata_validated": True,
        "probe_source_files_statted": 2,
        "checkpoint_files_statted": 2,
        "delegated_predecessor_validation_passed": True,
        "historical_tensor_files_rehashed": 0,
        "tensor_values_loaded": 0,
        "strict_zero_cleanup": True,
        "task_pids_absent": [101, 102],
        "original_lock_released": True,
        "external_owner_baseline_preserved": True,
        "contains_tensors": False,
        **builder.FLAGS,
    }
    return acceptance, result, physical, config, result_binding, physical_binding


@pytest.mark.parametrize(
    ("target", "key", "value"),
    (
        ("result", "config_sha256", "f" * 64),
        ("physical", "result", {"path": "/other", "bytes": 2, "sha256": "c" * 64}),
        ("result", "endpoints_written", 1),
        ("result", "tensor_values_written", 1),
    ),
)
def test_feasibility_evidence_fails_closed(target, key, value):
    values = list(feasibility_evidence())
    index = {"acceptance": 0, "result": 1, "physical": 2}[target]
    values[index][key] = value
    with pytest.raises(ValueError, match="accepted feasibility"):
        builder.validate_feasibility_evidence(*values)


def test_protocol_is_exact_64_case_gh_contract(monkeypatch):
    cases = json.loads((builder.STUDY / "cohort-v1/data-v1/cases-v1.json").read_text())
    fit = {
        "helpers": {
            n: {"path": f"/remote/{n}.py", "bytes": 1, "sha256": "a" * 64}
            for n in builder.HELPERS
        },
        "manifest": {"path": "/remote/manifest.json", "bytes": 1, "sha256": "b" * 64},
        "cuda": {
            "allocator_limit_bytes": 44 << 30,
            "device": "cuda:0",
            "disk_reserve_bytes": 30 << 30,
            "external_owner_baseline": [],
            "gpu_uuid": "GPU-6921986c-762e-7cca-b03f-abc354e13109",
            "minimum_free_bytes": 50 << 30,
            "minimum_host_available_bytes": 64 << 30,
            "process_ceiling_bytes": 43 << 30,
            "process_rss_ceiling_bytes": 64 << 30,
        },
        "lock": {
            "path": "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock",
            "device": 64769,
            "inode": 19190451,
        },
        "models": {
            "source": {
                "alias": "qwen3",
                "identity": "Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554",
                "artifact_manifest_sha256": "52d0a66a307d90bb89140cf33f967debafade77164c925e0b3bf69ddc8f9d553",
                "load_dtype": "float16",
                "execution_dtype": "float32",
            }
        },
    }
    names = builder.file_sources()
    payloads = {n: b"x" for n in names}
    config, files = builder.protocol({"fit": fit, "cases": cases, "payloads": payloads})
    assert config["worker_id"] == "gh200"
    assert (config["timeout_seconds"], config["inner_timeout_seconds"]) == (900, 780)
    assert config["capture"]["total_cases"] == config["capture"]["dev_cases"] == 64
    assert config["capture"]["training_cases"] == 0
    assert config["capture"]["recipient_forward_allowed"] is False
    assert config["tensor_budget"]["new_files"] == 64
    raw = (
        sum(
            row["render_checks"]["qwen3"]["prefix_tokens"]
            for row in cases["validation_cases"]
        )
        * 36
        * 2048
        * 4
    )
    assert config["tensor_budget"]["serialized_bytes_maximum"] == 8_482_734_081
    assert (
        config["tensor_budget"]["serialized_bytes_maximum"]
        == cases["storage_projection"]["source_serialized_bytes_maximum"]
    )
    assert config["tensor_budget"]["serialized_bytes_maximum"] >= (
        raw * 11 + 9
    ) // 10 + 64 * (2 << 20)
    assert files == payloads

    phase_spec = importlib.util.spec_from_file_location(
        "latent_capture_phase_from_builder", builder.ROOT / "capture_phase.py"
    )
    assert phase_spec and phase_spec.loader
    phase = importlib.util.module_from_spec(phase_spec)
    sys.modules[phase_spec.name] = phase
    phase_spec.loader.exec_module(phase)
    monkeypatch.setattr(
        phase, "check", lambda _value: builder.ROOT / "capture_phase.py"
    )
    phase.validate_config(config)
