from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent
ACCEPTED = HERE.parents[1] / "olmo-granite-coverage-extension-v1"


def load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


builder = load("selected_layer_eval_builder_test", HERE / "build_bundle.py")
launcher = load("selected_layer_eval_launcher_test", HERE / "launch_evaluation.py")
operator = load("selected_layer_eval_operator_test", HERE / "operate_evaluation.py")


def fake_binding(path: Path, remote_name: str | None = None) -> dict[str, Any]:
    name = remote_name or path.name
    return {"path": str(builder.REMOTE / name), "bytes": 1, "sha256": (name[0] if name else "a") * 64}


def test_protocol_matches_driver_top_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    mapping = list(range(32)) + [31] * 8
    metadata = {
        "primary_monotone_metadata": {"checkpoint": {"path": "/remote/primary.pt", "bytes": 2, "sha256": "p" * 64}},
        "normalized_depth_metadata": {"checkpoint": {"path": "/remote/depth.pt", "bytes": 2, "sha256": "d" * 64}},
        "normalized_depth_seeded_metadata": {"checkpoint": {"path": "/remote/depth-seed.pt", "bytes": 2, "sha256": "s" * 64}},
        "primary_monotone_seeded_metadata": {"checkpoint": {"path": "/remote/primary-seed.pt", "bytes": 2, "sha256": "t" * 64}},
        "initialization_result": {"mapping_sha256": builder.hashlib.sha256(builder.json.dumps(mapping, sort_keys=True, separators=(",", ":")).encode()).hexdigest()},
        "calibration_result": {"mapping": {"source_by_target": mapping}},
    }
    baseline = {
        "helpers": {name: {"path": f"/remote/{name}.py", "bytes": 1, "sha256": "a" * 64} for name in (
            "resource_guard", "roster_runtime", "mesh_architectures", "mesh_rendering",
            "continuation_scoring", "mesh_adapter", "transfer_controls", "transfer_runtime",
            "selected_layer_training", "fit_probe",
        )},
        "cuda": {"device": "cuda:0", "gpu_uuid": "GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e", "protected_pid": 68068,
                 "minimum_free_bytes": 50 << 30, "allocator_limit_bytes": 44 << 30,
                 "process_ceiling_bytes": 43 << 30, "minimum_host_available_bytes": 64 << 30,
                 "process_rss_ceiling_bytes": 64 << 30, "disk_reserve_bytes": 30 << 30},
        "lock": {"path": "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock", "device": 64769, "inode": 30718008},
        "models": {
            "source": {"identity": "allenai/OLMo-2-1124-7B-Instruct@470b1fba1ae01581f270116362ee4aa1b97f4c84", "load_dtype": "float16", "execution_dtype": "float32"},
            "target": {"identity": "ibm-granite/granite-3.3-8b-instruct@51dd4bc2ade4059a6bd87649d68aa11e4fb2529b", "artifact_manifest_sha256": "696ec44a0e05f3f599c9157a9daa70e5d08fa2a5723a5bf69e08020f9b121e0a", "load_dtype": "bfloat16", "execution_dtype": "float32"},
        },
    }
    def fake_read(path: Path) -> dict[str, Any]:
        if path.name == "protocol-h100-v1.json":
            return baseline
        return metadata.get(path.stem, metadata.get(path.parent.name, {}))
    files = {key: Path(f"/{key}.json") for key in (
        "fresh_dev_cases", "fresh_dev_acceptance", "capture_acceptance", "capture_result",
        "capture_physical_closure", "source_manifest", "training_acceptance", "training_result",
        "training_physical_closure", "initialization_acceptance", "initialization_result",
        "initialization_physical_closure", "calibration_acceptance", "calibration_result",
        "calibration_physical_closure", "baseline_training_acceptance", "baseline_training_result",
        "baseline_training_physical_closure", "normalized_depth_metadata", "primary_monotone_metadata",
        "baseline_evaluation_config", "baseline_evaluation_acceptance",
        "baseline_evaluation_result", "baseline_evaluation_physical_closure",
        "normalized_depth_seeded_metadata", "normalized_depth_seeded_control_proof",
        "primary_monotone_seeded_metadata", "primary_monotone_seeded_control_proof",
        "accepted_target_model_manifest",
        "checkpoint_stat_identities", "manifest", "plan", "prospective_inputs",
        "plan_approval",
    )}
    monkeypatch.setattr(builder, "read", fake_read)
    monkeypatch.setattr(builder, "local_binding", fake_binding)
    protocol = builder.protocol(files)
    driver = load("selected_layer_eval_driver_contract_test", HERE / "eval_phase.py")
    assert set(protocol) == driver.TOP_KEYS
    assert protocol["primary_mapping"] == mapping
    assert protocol["code"] == {"driver": fake_binding(HERE / "eval_phase.py"), "launcher": fake_binding(HERE / "launch_evaluation.py")}
    assert protocol["timeout_seconds"] == 1800
    assert protocol["inner_timeout_seconds"] == 1680


def test_builder_is_closed_until_future_acceptance_exists() -> None:
    with pytest.raises(ValueError, match="required regular metadata missing"):
        builder.inputs()
    assert not (HERE / "upload-v1").exists()


def test_launcher_and_operator_are_isolated_path_ports() -> None:
    assert launcher.REMOTE_ROOT.endswith("/olmo-granite-selected-layer-comparison-v1/evaluation-v1")
    assert launcher.TIMEOUT_SECONDS == 1800
    assert str(operator.REMOTE).endswith("/olmo-granite-selected-layer-comparison-v1/evaluation-v1")
    original_launcher = (ACCEPTED / "launch_evaluation.py").read_text()
    expected = original_launcher.replace(
        "olmo-granite-coverage-extension-v1/evaluation-v1",
        "olmo-granite-selected-layer-comparison-v1/evaluation-v1",
    ).replace(
        "olmo-granite-coverage-extension-evaluation",
        "olmo-granite-selected-layer-comparison-evaluation",
    )
    assert (HERE / "launch_evaluation.py").read_text() == expected


def test_operator_preflight_requires_exact_ten_helpers() -> None:
    source = (HERE / "operate_evaluation.py").read_text()
    for name in (
        "continuation_scoring", "mesh_architectures", "mesh_rendering", "resource_guard",
        "roster_runtime", "transfer_runtime", "mesh_adapter", "selected_layer_training",
        "transfer_controls", "fit_probe",
    ):
        assert repr(name) in source
    assert "cuda_initialized') is not False" in source
